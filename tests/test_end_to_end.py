"""
End to end: Bronze files -> main.py -> Silver parquets -> push_silver/batch_push.py -> Postgres.

The real command lines run as they do in production, on made-up data for one UPC in two cycles. Nothing outside this
machine is used: the inputs are local files, the image CDN is a small local HTTP server and the database is a
throwaway Postgres in the test's temp folder (the database tests are skipped where Postgres is not installed).

The road: lanes L1, L2, R1, chainage 10000 - 12000. Every value is fine except L1 10500 - 10600, which breaches
roughness, rutting, cracking and ravelling. In cycle 2 the positions of L2 lie on L1 from 11000 to 11400 (merged lane).
"""
import glob
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
UPC, UPC_SLASH = "N_07024_01001_GJ", "N/07024/01001/GJ"
START, END, BAD_FROM, BAD_TO = 10000, 12000, 10500, 10600
CA_BI, CA_RUT = 2500.0, 12.0                       # from the D2 file, not the defaults (2400 / 10)
IDS = {"project_id": "101", "region_id": "1", "piu_id": "2", "state_id": "3", "zone_id": "4", "contractor_id": "5",
       "ae_ie_id": "6"}
DEFECT_TABLES = ["master_roughness_parent", "master_roughness_as_per_ca", "master_roughness_child_10m",
                 "master_rutting_parent", "master_rutting_as_per_ca", "master_rutting_child_10m",
                 "master_cracking_as_per_ca", "master_cracking_10m", "master_ravelling", "master_ravelling_10m",
                 "master_pothole"]
TEN_M = ["master_roughness_child_10m", "master_rutting_child_10m", "master_cracking_10m", "master_ravelling_10m"]
DB_NAME_OF = {"master_cracking_10m": "master_cracking_child_10m"}            # silver name -> database name


# ---------------------------------------------------------------------------------------------------------------------
# input files
# ---------------------------------------------------------------------------------------------------------------------
def _put(df, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)


def _bronze(root, cycle):
    part = f"Zone=B/Phase=1/Cycle={cycle}/UPC={UPC}/year=2026/month=01/day=15"
    for n_lane, lane in enumerate(("L1", "L2", "R1")):
        st = list(range(START, END, 10))
        bad = [lane == "L1" and BAD_FROM <= s < BAD_TO for s in st]
        lat = [23.0 + (s - START) / 1e5 for s in st]
        lon = [72.0 + (0 if cycle == 2 and lane == "L2" and 11000 <= s < 11400 else n_lane) / 1e4 for s in st]
        base = {"Start_Chainage": st, "End_Chainage": [s + 10 for s in st], "Lane": lane,
                "Start_Latitude": lat, "Start_Longitude": lon,
                "End_Latitude": [x + 1e-4 for x in lat], "End_Longitude": lon}
        pick = lambda b, ok: [b if x else ok for x in bad]
        d = root / "Source=NSV_Backup" / part / "Project=P1" / f"Lane={lane}"
        iri = pick(4.0, 1.5)
        _put(pd.DataFrame({**base, "RoughnessIndex": 1.0, "LaneIri": iri, "LwpIri": iri, "RwpIri": iri,
                           "SurveyDate": "2026-01-10"}), d / f"{lane}_Roughness_IRI.parquet")
        _put(pd.DataFrame({**base, "Rutting Average": pick(15.0, 3.0), "Left Rut Depth": pick(15.0, 3.0),
                           "Right Rut Depth": pick(15.0, 3.0), "survey_date_rutting": "2026-01-10"}),
             d / f"{lane}_Rutting.parquet")
        _put(pd.DataFrame({**base, "Percent_Area": pick(20.0, 1.0), "Area_Sum": pick(7.0, 0.35),
                           "cracking_image_name": [f"crack_{lane}_{s}.jpg" for s in st],
                           "survey_date_crack": "2026-01-10"}), d / f"{lane}_Cracking.parquet")
        _put(pd.DataFrame({**base, "Raveling_Area_m2": pick(7.0, 0.35), "survey_date_raveling": "2026-01-10"}),
             d / f"{lane}_Raveling.parquet")
        _put(pd.DataFrame({"Chainage": st, "Area": 0.0}), d / f"{lane}_Patching.parquet")

    nsv = root / "Source=NSV" / part
    chain = [START, (START + END) // 2, END]
    d1 = pd.DataFrame([dict(Chainage=c, NHNumber="NH-24", SectionCode="S1", Direction=x)
                       for x in ("Increasing", "Decreasing") for c in chain])
    _put(d1, nsv / "Deliverable=Deliverable - 1" / "LRPMaster.parquet")
    iv = pd.DataFrame([dict(Start_Chainage=START, End_Chainage=END, NHNumber="NH-24", SectionCode="S1", Direction=x,
                            PavementType="Bituminous", CarriagewayType="4 Lane") for x in ("Increasing", "Decreasing")])
    _put(iv.drop(columns="CarriagewayType"), nsv / "Deliverable=Deliverable - 1" / "PavementType.parquet")
    _put(iv.drop(columns="PavementType"), nsv / "Deliverable=Deliverable - 1" / "CarriagewayType.parquet")
    _put(pd.DataFrame({"Roughness BI Limitation as per Concession Agreement": [CA_BI],
                       "Rutting Limitation as per Concession Agreement": [CA_RUT]}),
         nsv / "Deliverable=Deliverable - 2" / "Comparison_As per CA.parquet")
    _put(pd.DataFrame({"Start_Chainage": [START], "Lane": ["L1"], "Condition": ["Good"]}),
         nsv / "Deliverable=Deliverable - 3" / "Roughness.parquet")
    # potholes: a real one, one exactly at both limits, one too small, one too shallow
    _put(pd.DataFrame({"from_ch_km": [10, 10, 11, 11], "from_ch_m": [100, 200, 300, 400],
                       "lane_no": ["L-1", "L-2", "R-1", "R-1"], "area_sq_m": [0.5, 0.1, 0.05, 0.5],
                       "max_depth_mm": [150.0, 100.0, 150.0, 50.0], "average_depth_mm": [90.0, 60.0, 80.0, 30.0],
                       "severity": "High", "type_of_defect": "Pothole", "latitude": 23.0, "longitude": 72.0,
                       "image_name": ["pot_1.jpg", "pot_2.jpg", "pot_3.jpg", "pot_4.jpg"], "date": "2026-01-10"}),
         nsv / "Deliverable=Deliverable - 4" / "Pothole.parquet")
    img = root / "Zone_B" / "Phase_1" / f"Cycle_{cycle}" / UPC / "deliverable"
    for f in ("Pothole Images/pot_1.jpg", f"Cracking Images/crack_L1_{BAD_FROM}.jpg"):
        (img / f).parent.mkdir(parents=True, exist_ok=True)
        (img / f).write_bytes(b"not a real picture")


def _tracker(path):
    rows = []
    for cycle in (1, 2):
        r = [None] * 54
        r[2], r[3], r[12] = "Phase 1", f"Cycle {cycle}", UPC_SLASH
        r[21], r[22] = pd.Timestamp("2026-01-10"), pd.Timestamp("2026-01-12")
        for i in (46, 48, 50, 52):
            r[i], r[i + 1] = "CA", 100
        rows.append(r)
    with pd.ExcelWriter(path) as xl:
        pd.DataFrame(rows, columns=[f"c{i}" for i in range(54)]).to_excel(xl, sheet_name="Zone B", index=False, startrow=1)


class _Cdn(BaseHTTPRequestHandler):
    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        self.server.uploads += 1
        body = json.dumps({"data": {"url": f"http://cdn.test/{self.server.uploads}.jpg"}}).encode()
        self.send_response(201)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


def _clean_env(tmp, **extra):
    """The caller's environment without anything that could lead to a real bucket or database."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(("AWS_", "DB_", "PG", "POSTGRES", "SILVER_", "NSV_"))}
    env.update(TMPDIR=str(tmp), PYTHONDONTWRITEBYTECODE="1", AWS_EC2_METADATA_DISABLED="true",
               AWS_SHARED_CREDENTIALS_FILE=os.devnull, AWS_CONFIG_FILE=os.devnull, **extra)
    return env


# ---------------------------------------------------------------------------------------------------------------------
# step 1: main.py
# ---------------------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """main.py on a batch file with both cycles, once for the whole module."""
    tmp = tmp_path_factory.mktemp("e2e")
    data = tmp / "bronze"
    for cycle in (1, 2):
        _bronze(data, cycle)
    _tracker(tmp / "tracker.xlsx")
    pd.DataFrame([{"id": IDS["project_id"], "upc": UPC_SLASH, "alternate_upcs": "", "nsv_zone_id": IDS["zone_id"],
                   **{k: v for k, v in IDS.items() if k not in ("project_id", "zone_id")}}]
                 ).to_csv(tmp / "master.csv", index=False)
    (tmp / "batch.txt").write_text(f"# columns: UPC ZONE PHASE CYCLE\n{UPC} B 1 1\n{UPC} B 1 2\n")

    cdn = HTTPServer(("127.0.0.1", 0), _Cdn)
    cdn.uploads = 0
    threading.Thread(target=cdn.serve_forever, daemon=True).start()
    (tmp / "test.env").write_text(f"TRACKER_S3={tmp}/tracker.xlsx\nMASTER_PROJECT_S3={tmp}/master.csv\n"
                                  f"IMAGE_UPLOAD_BASE_URL=http://127.0.0.1:{cdn.server_port}\n")
    p = subprocess.run([sys.executable, str(ROOT / "main.py"), "--batch-file", "batch.txt", "--data-root", str(data),
                        "--env-file", "test.env"], cwd=tmp, capture_output=True, text=True, timeout=300,
                       env=_clean_env(tmp, LOG_FILE=str(tmp / "logs" / "batch.log")))
    cdn.shutdown()
    assert p.returncode == 0, (p.stdout + p.stderr)[-5000:]
    tables = {c: {Path(f).stem: pd.read_parquet(f) for f in
                  glob.glob(f"{tmp}/output/Zone=B/Phase=1/Cycle={c}/UPC={UPC}/dlm_kpi_new/*.parquet")} for c in (1, 2)}
    return {"tmp": tmp, "silver": tmp / "output", "tables": tables, "uploads": cdn.uploads}


def test_every_silver_table_is_written_with_its_schema(run):
    schemas = json.loads((ROOT / "config" / "final_schemas.json").read_text())
    for cycle in (1, 2):
        t = run["tables"][cycle]
        for name in DEFECT_TABLES + ["geometry_parent", "geometry_child", "master_chainage"]:
            assert name in t and len(t[name]), name
            assert list(t[name].columns) == schemas[name], name


def test_row_counts(run):
    n = {k: len(v) for k, v in run["tables"][1].items()}
    for d in ("roughness", "rutting"):
        assert n[f"master_{d}_parent"] == 4                       # LHS / RHS x 2 km
        assert n[f"master_{d}_as_per_ca"] == 3 * 20               # 3 lanes x 20 sections of 100 m
        assert n[f"master_{d}_child_10m"] == 3 * 200 * 2          # CA + IRC row per 10 m
    assert (n["master_cracking_as_per_ca"], n["master_cracking_10m"]) == (60, 1200)
    assert (n["master_ravelling"], n["master_ravelling_10m"]) == (60, 1200)
    assert (n["master_pothole"], n["geometry_parent"], n["geometry_child"]) == (4, 1, 600)


def test_irc_rows_only_in_the_10m_tables(run):
    for name in DEFECT_TABLES:
        kinds = set(run["tables"][1][name]["threshold_name"])
        assert kinds == ({"As per CA", "As per IRC"} if name in TEN_M else {"As per CA"}), name


def test_breaches_are_where_the_bad_stretch_is(run):
    t = run["tables"][1]
    for name in ("master_roughness_as_per_ca", "master_rutting_as_per_ca", "master_cracking_as_per_ca", "master_ravelling"):
        b = t[name][t[name].breach_flag == 1]
        assert list(zip(b.lane, b.start_chainage)) == [("L1", BAD_FROM)], name
    for name in TEN_M:
        b = t[name][(t[name].breach_flag == 1) & (t[name].threshold_name == "As per CA")]
        assert set(b.lane) == {"L1"} and sorted(b.start_chainage) == list(range(BAD_FROM, BAD_TO, 10)), name
    for name in ("master_roughness_parent", "master_rutting_parent"):
        b = t[name][t[name].breach_flag == 1]                     # through its child: the side average is below the limit
        assert list(zip(b.side, b.start_chainage)) == [("LHS", START)], name
        assert (b.metric_value < b.threshold_value).all() and (b.road_condition == "Bad").all(), name


def test_values_and_thresholds(run):
    t = run["tables"][1]
    r = t["master_roughness_as_per_ca"]
    assert set(r.threshold_value) == {CA_BI} and set(t["master_rutting_as_per_ca"].threshold_value) == {CA_RUT}
    assert r[r.breach_flag == 1].metric_value.iloc[0] == pytest.approx(630 * 4.0 ** 1.12)
    assert r[r.breach_flag == 0].metric_value.max() == pytest.approx(630 * 1.5 ** 1.12)
    c = t["master_cracking_as_per_ca"]
    assert c[c.breach_flag == 1].metric_value.iloc[0] == pytest.approx(20.0)
    assert set(r.nh_number.dropna()) and set(r.pavement_type) == {"Bituminous"}


def test_pothole_is_defect(run):
    p = run["tables"][1]["master_pothole"].sort_values("start_chainage")
    assert p.start_chainage.tolist() == [10100, 10200, 11300, 11400]
    assert p.is_defect.tolist() == [1, 1, 0, 0]                   # >= 0.1 sqm and >= 100 mm


def test_ids_are_unique_and_linked(run):
    seen = set()
    for cycle in (1, 2):
        t = run["tables"][cycle]
        key = f"{UPC}_P1_C{cycle}_"
        for name in DEFECT_TABLES + ["geometry_parent", "geometry_child"]:
            ids = t[name]["id"]
            assert ids.str.startswith(key).all() and ids.is_unique and not (set(ids) & seen), name
            seen |= set(ids)
        for d in ("roughness", "rutting"):
            parents = set(t[f"master_{d}_parent"].parent_id)
            assert set(t[f"master_{d}_child_10m"].parent_id) <= parents and set(t[f"master_{d}_as_per_ca"].parent_id) <= parents
        assert set(t["master_cracking_10m"].parent_id) <= set(t["master_cracking_as_per_ca"].id)
        assert set(t["master_ravelling_10m"].parent_id) <= set(t["master_ravelling"].id)
        for name in DEFECT_TABLES:
            has = t[name].display_defect_id.notna()
            assert (has == (t[name].breach_flag == 1)).all(), name


def test_project_ids(run):
    for name in DEFECT_TABLES:
        for col, want in IDS.items():
            assert set(run["tables"][1][name][col].astype(str)) == {want}, (name, col)


def test_images_are_uploaded_once_and_linked(run):
    assert run["uploads"] == 4                                    # one pothole + one crack picture per cycle
    p = run["tables"][1]["master_pothole"].set_index("image_name")
    assert p.loc["pot_1.jpg", "image_url"].startswith("http://cdn.test/") and pd.isna(p.loc["pot_2.jpg", "image_url"])


def test_dq_report_has_no_failure(run):
    for cycle in (1, 2):
        dq = pd.read_csv(run["silver"] / f"Zone=B/Phase=1/Cycle={cycle}/UPC={UPC}/dlm_logs/dq_report.csv")
        assert len(dq) and dq[dq.status == "FAIL"].empty, dq[dq.status == "FAIL"].to_string()


def test_merged_lane_is_moved_in_every_table(run):
    m_per_deg = 111320 * 0.9205                                   # one degree of longitude at 23 N
    for cycle, moved in ((1, False), (2, True)):
        t = run["tables"][cycle]
        for name in TEN_M:
            d = t[name][(t[name].threshold_name == "As per CA") & t[name].start_chainage.between(11050, 11340)]
            lon = d.pivot(index="start_chainage", columns="lane", values="start_long")
            gap = (lon["L2"] - lon["L1"]).abs() * m_per_deg
            assert ((gap - (3.5 if moved else 10.25)).abs() < 0.3).all(), (name, cycle, gap.describe())
        mc = t["master_chainage"].set_index("chainage_start").loc[11050:11340]
        assert (((mc.l2_start_long - 72.0).abs() * m_per_deg - (3.5 if moved else 10.25)).abs() < 0.3).all()
        a = pd.read_csv(run["silver"] / f"Zone=B/Phase=1/Cycle={cycle}/UPC={UPC}/dlm_logs/lane_correction.csv").set_index("lane")
        assert a.loc["L1", "status"] == "reference" and (a.loc["L2", "rows_moved"] > 0) == moved


# ---------------------------------------------------------------------------------------------------------------------
# step 2: push_silver/batch_push.py
# ---------------------------------------------------------------------------------------------------------------------
def _pg_bin():
    hit = shutil.which("initdb") or next(iter(sorted(glob.glob("/usr/lib/postgresql/*/bin/initdb"), reverse=True)), None)
    return Path(hit).parent if hit else None


def _type(name, s):
    if name in ("nsv", "measures", "project_details", "standard_flags"):
        return "jsonb"
    if name == "sources":
        return "text[]"
    if name in ("survey_start_date", "survey_end_date"):
        return "date"
    if name in ("created_at", "updated_at"):
        return "timestamp"
    if pd.api.types.is_bool_dtype(s):
        return "boolean"
    return "integer" if pd.api.types.is_integer_dtype(s) else "double precision" if pd.api.types.is_float_dtype(s) else "text"


@pytest.fixture(scope="module")
def db(run):
    """A throwaway Postgres with the 13 target tables (columns of the Silver files, primary keys, foreign keys)."""
    binp = _pg_bin()
    if binp is None or os.geteuid() == 0:
        pytest.skip("Postgres server not installed (or running as root)")
    import psycopg2
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    home = run["tmp"] / "pg"
    subprocess.run([binp / "initdb", "-D", home, "-U", "tester", "--auth=trust"], check=True, capture_output=True)
    subprocess.run([binp / "pg_ctl", "-D", home, "-w", "-l", run["tmp"] / "pg.log", "-o",
                    f"-p {port} -c listen_addresses=127.0.0.1 -c unix_socket_directories=''", "start"],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        conn = psycopg2.connect(host="127.0.0.1", port=port, user="tester", dbname="postgres")
        conn.autocommit = True
        cur = conn.cursor()
        for name in DEFECT_TABLES + ["geometry_parent", "geometry_child"]:
            df = run["tables"][1][name]
            cols = ", ".join(f'"{c}" {_type(c, df[c])}' for c in df.columns)
            cur.execute(f"CREATE TABLE {DB_NAME_OF.get(name, name)} ({cols}, PRIMARY KEY (id))")
        for d in ("roughness", "rutting"):                        # children point to the parent's defect_id
            cur.execute(f"ALTER TABLE master_{d}_parent ADD UNIQUE (defect_id)")
            cur.execute(f"ALTER TABLE master_{d}_child_10m ADD FOREIGN KEY (parent_id) REFERENCES master_{d}_parent (defect_id)")
        cur.execute("CREATE TABLE master_upc_project (id text, upc text, alternate_upcs text, region_id text, piu_id text, "
                    "state_id text, nsv_zone_id text, contractor_id text, ae_ie_id text)")
        # other project id than in the Silver files: the push must take the ids of the database it writes to
        cur.execute("INSERT INTO master_upc_project VALUES ('909', %s, NULL, '1', '2', '3', '4', '5', '6')", (UPC_SLASH,))
        env = _clean_env(run["tmp"], DB_HOST="127.0.0.1", DB_PORT=str(port), DB_NAME="postgres", DB_USER="tester",
                         DB_PASSWORD="none", DB_SECRET_NAME="", DB_SCHEMA="public", MASTER_PROJECT_TABLE="master_upc_project",
                         SILVER_ROOT=str(run["silver"]))
        yield {"cur": cur, "env": env, "tmp": run["tmp"]}
        conn.close()
    finally:
        subprocess.run([binp / "pg_ctl", "-D", home, "-m", "immediate", "stop"], capture_output=True)


def _push(db, name, *args, surveys=None):
    """batch_push.py on the pipeline's own batch file. Returns (exit code, results.csv, output)."""
    lst = db["tmp"] / "batch.txt"
    if surveys:
        lst = db["tmp"] / f"{name}.txt"
        lst.write_text(surveys)
    p = subprocess.run([sys.executable, "batch_push.py", "--surveys", str(lst), "--out", str(db["tmp"] / name), *args],
                       cwd=ROOT / "push_silver", env=db["env"], capture_output=True, text=True, timeout=300)
    return p.returncode, pd.read_csv(db["tmp"] / name / "results.csv"), p.stdout + p.stderr


def _count(db, table, where="true"):
    db["cur"].execute(f"SELECT count(*) FROM {table} WHERE {where}")
    return db["cur"].fetchone()[0]


def _counts(db):
    return {t: _count(db, DB_NAME_OF.get(t, t)) for t in DEFECT_TABLES + ["geometry_parent", "geometry_child"]}


@pytest.fixture(scope="module")
def pushed(db):
    """Dry run, then the push of both cycles."""
    dry = _push(db, "dry", "--jobs", "2")
    after_dry = _counts(db)
    live = _push(db, "live", "--apply")
    return {"dry": dry, "after_dry": after_dry, "live": live}


def test_check_mapping_before_the_push(run, db):
    def check(master_id, silver):
        db["cur"].execute("UPDATE master_upc_project SET id = %s", (master_id,))
        p = subprocess.run([sys.executable, "check_mapping.py", "--surveys", str(db["tmp"] / "batch.txt"), "--out",
                            str(db["tmp"] / "map.csv")], cwd=ROOT / "push_silver", env={**db["env"], "SILVER_ROOT": str(silver)},
                           capture_output=True, text=True, timeout=120)
        return p.returncode, pd.read_csv(db["tmp"] / "map.csv").fillna(""), p.stdout + p.stderr
    try:
        rc, res, out = check(IDS["project_id"], run["silver"])
        assert rc == 0 and res.result.tolist() == ["OK", "OK"], out
        rc, res, out = check("909", run["silver"])                # the silver has the ids of another master
        assert rc == 0 and res.result.tolist() == ["WARN", "WARN"] and "project_id: silver 101, database 909 in 11" in out, out
        bad = db["tmp"] / "bad_silver"
        shutil.copytree(run["silver"], bad)
        d = bad / f"Zone=B/Phase=1/Cycle=1/UPC={UPC}/dlm_kpi_new"
        ravel, rut = (pd.read_parquet(d / f"{n}.parquet") for n in ("master_ravelling_10m", "master_rutting_as_per_ca"))
        ravel.loc[0, "parent_id"] = "somewhere_else"
        rut.loc[0, ["id", "upc"]] = ["N_1_P1_C1_x", "N/00001/00001/GJ"]
        ravel.to_parquet(d / "master_ravelling_10m.parquet")
        rut.to_parquet(d / "master_rutting_as_per_ca.parquet")
        rc, res, out = check(IDS["project_id"], bad)
        assert rc == 1 and res.result.tolist() == ["WRONG", "OK"], out
        assert all(x in res.wrong[0] for x in ("SURVEY master_rutting_as_per_ca.upc", "KEYS master_rutting_as_per_ca: 1",
                                               "LINKS master_ravelling_10m: 1 of 1200")), out
        db["cur"].execute("UPDATE master_upc_project SET upc = 'N/9/9/GJ'")
        assert "MASTER UPC" in check("909", run["silver"])[2]
    finally:
        db["cur"].execute("UPDATE master_upc_project SET id = '909', upc = %s", (UPC_SLASH,))


def test_dry_run_is_clean_and_writes_nothing(pushed):
    rc, res, out = pushed["dry"]
    assert rc == 0 and res.status.tolist() == ["DRY_OK", "DRY_OK"], out[-4000:]
    assert set(pushed["after_dry"].values()) == {0}


def test_push_is_verified_and_complete(run, db, pushed):
    rc, res, out = pushed["live"]
    assert rc == 0 and res.status.tolist() == ["PUSHED"] * 2 and res.verified.tolist() == ["yes"] * 2, out[-4000:]
    for name in DEFECT_TABLES:
        if name == "master_pothole":
            continue
        for cycle in (1, 2):
            assert _count(db, DB_NAME_OF.get(name, name), f"cycle::text = '{cycle}'") == len(run["tables"][cycle][name]), name
    assert _count(db, "geometry_child") == 1200


def test_only_potholes_above_the_push_limits_are_pushed(db, pushed):
    # the push keeps > 0.1 sqm and > 100 mm; the pothole exactly at the limits is is_defect = 1 in Silver but not pushed
    db["cur"].execute("SELECT start_chainage FROM master_pothole ORDER BY cycle")
    assert [r[0] for r in db["cur"].fetchall()] == [10100, 10100]


def test_project_id_is_the_one_of_the_database(db, pushed):
    assert _count(db, "master_roughness_child_10m", "project_id = '909'") == _count(db, "master_roughness_child_10m")


def test_second_push_replaces_instead_of_duplicating(db, pushed):
    before = _counts(db)
    rc, res, out = _push(db, "again", "--apply", "--copy")
    assert rc == 0 and res.verified.tolist() == ["yes"] * 2, out[-4000:]
    assert _counts(db) == before


def _check(db):
    p = subprocess.run([sys.executable, "check_push.py", "--surveys", str(db["tmp"] / "batch.txt"), "--fit-text", "image_name",
                        "--out", str(db["tmp"] / "check.csv")],
                       cwd=ROOT / "push_silver", env=db["env"], capture_output=True, text=True, timeout=300)
    return p.returncode, p.stdout + p.stderr


def test_check_push_finds_every_kind_of_difference(db, pushed):
    rc, out = _check(db)
    # geometry_parent has no cycle column: the push of cycle 2 replaced the row of cycle 1. All else is equal.
    res = pd.read_csv(db["tmp"] / "check.csv")
    odd = res[res.result != "OK"]
    assert len(res) == 26 and list(zip(odd.table, odd.cycle)) == [("geometry_parent", 1)], out[-4000:]
    assert rc == 1 and out.count("=> ALL OK") == 1 and "keeps only the last pushed survey" in out, out[-4000:]
    assert (res[res.result == "OK"]["values"] > 0).all()
    cur = db["cur"]
    cur.execute("SELECT id FROM master_rutting_as_per_ca WHERE cycle::text = '2' ORDER BY id LIMIT 1")
    rid = cur.fetchone()[0]
    cur.execute("UPDATE master_rutting_as_per_ca SET metric_value = metric_value + 0.001 WHERE id = %s", (rid,))
    cur.execute("CREATE TEMP TABLE gone AS SELECT * FROM geometry_child ORDER BY id LIMIT 1")
    cur.execute("DELETE FROM geometry_child WHERE id IN (SELECT id FROM gone)")
    cur.execute("CREATE TEMP TABLE more AS SELECT * FROM master_ravelling WHERE cycle::text = '1' LIMIT 1")
    cur.execute("UPDATE more SET id = 'extra'")
    cur.execute("INSERT INTO master_ravelling SELECT * FROM more")
    try:
        rc, out = _check(db)
    finally:
        cur.execute("UPDATE master_rutting_as_per_ca SET metric_value = metric_value - 0.001 WHERE id = %s", (rid,))
        cur.execute("INSERT INTO geometry_child SELECT * FROM gone")
        cur.execute("DELETE FROM master_ravelling WHERE id = 'extra'")
        cur.execute("DROP TABLE gone, more")
    assert rc == 1 and out.count("=> PROBLEM") == 2, out[-4000:]
    assert "master_rutting_as_per_ca.metric_value: 1 value(s) differ" in out
    assert "geometry_child: 1 row(s) missing in the database" in out
    assert "master_ravelling: 1 row(s) only in the database, e.g. extra" in out


def _compare(db, ref, new):
    p = subprocess.run([sys.executable, "compare_surveys.py", "--ref", ref, "--new", new, "--out", str(db["tmp"] / "cmp.csv")],
                       cwd=ROOT / "push_silver", env=db["env"], capture_output=True, text=True, timeout=300)
    return p.returncode, p.stdout + p.stderr


def test_compare_surveys_sees_an_empty_column_and_other_ids(db, pushed):
    one, two = f"{UPC_SLASH} 1 1", f"{UPC} 1 2"
    rc, out = _compare(db, one, two)
    assert "! EMPTY" not in out and "! FORMAT" not in out and "! CATEGORY" not in out and "! JSON" not in out, out[-4000:]
    assert "master_roughness_child_10m: rows reference 1,200, new 1,200" in out
    assert "geometry_child: rows reference 600, new 600" in out, out[-4000:]
    cur = db["cur"]
    cur.execute("CREATE TEMP TABLE keep AS SELECT * FROM master_cracking_as_per_ca WHERE cycle::text = '2'")
    cur.execute("UPDATE master_cracking_as_per_ca SET lane = NULL, id = replace(id, '_P1_C2_', '_P1C2_') WHERE cycle::text = '2'")
    try:
        rc, out = _compare(db, one, two)
    finally:
        cur.execute("DELETE FROM master_cracking_as_per_ca WHERE cycle::text = '2'")
        cur.execute("INSERT INTO master_cracking_as_per_ca SELECT * FROM keep")
        cur.execute("DROP TABLE keep")
    assert rc == 1 and "! EMPTY IN NEW  lane:" in out and "! FORMAT        id:" in out, out[-4000:]
    assert _compare(db, one, "N/99999/99999/XX 1 1")[0] == 2


def test_pushing_one_cycle_leaves_the_other_alone(db, pushed):
    db["cur"].execute("UPDATE master_rutting_as_per_ca SET lane = 'keep' WHERE cycle::text = '1'")
    rc, _, out = _push(db, "one", "--apply", surveys=f"{UPC} B 1 2\n")
    assert rc == 0, out[-4000:]
    assert _count(db, "master_rutting_as_per_ca", "lane = 'keep'") == 60


def test_unknown_upc_is_blocked_and_changes_nothing(db, pushed):
    before = _counts(db)
    db["cur"].execute("UPDATE master_upc_project SET upc = 'N/99999/99999/XX'")
    try:
        rc, res, _ = _push(db, "blocked", "--apply")
    finally:
        db["cur"].execute("UPDATE master_upc_project SET upc = %s", (UPC_SLASH,))
    assert rc == 1 and set(res.status) == {"BLOCKED"} and _counts(db) == before


def test_database_error_rolls_the_survey_back(db, pushed):
    before = _counts(db)
    # fails on the last insert, after the deletes and all other inserts of the survey
    db["cur"].execute("CREATE FUNCTION boom() RETURNS trigger AS $$ BEGIN RAISE EXCEPTION 'boom'; END $$ LANGUAGE plpgsql")
    db["cur"].execute("CREATE TRIGGER boom BEFORE INSERT ON geometry_child FOR EACH ROW EXECUTE FUNCTION boom()")
    try:
        rc, res, _ = _push(db, "error", "--apply", surveys=f"{UPC} B 1 1\n")
    finally:
        db["cur"].execute("DROP TRIGGER boom ON geometry_child; DROP FUNCTION boom()")
    assert rc == 1 and res.status.tolist() == ["FAILED"] and _counts(db) == before
