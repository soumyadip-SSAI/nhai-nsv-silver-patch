"""project_id, region_id, piu_id, state_id, zone_id, contractor_id, ae_ie_id from master_upc_project.csv."""
import os
import subprocess
import sys

import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from config.table_schema import FINAL_TABLE_SCHEMAS, enforce_table_schema  # noqa: E402
from src.output import master_project_ids as mpi  # noqa: E402

UPC = "N_02001_01009_DL"


def master_df():
    return pd.DataFrame([
        dict(id="p-1", upc="N/02001/01009/DL", alternate_upcs="", region_id="r-1", piu_id="piu-1", state_id="s-1",
             nsv_zone_id="z-1", zone_id="other-zone", contractor_id="c-1", ae_ie_id="ae-1"),
        dict(id="p-2", upc="N/04002/01001/DL", alternate_upcs="N/09011/01002/RJ, N/09011/01003/RJ", region_id="r-2",
             piu_id="piu-2", state_id="s-2", nsv_zone_id="z-2", zone_id="", contractor_id="", ae_ie_id="ae-2"),
        dict(id="p-3", upc="N/07001/01001/MH", alternate_upcs="", region_id="r-3", piu_id="piu-3", state_id="s-3",
             nsv_zone_id="z-3", zone_id="", contractor_id="c-3", ae_ie_id="ae-3"),
        dict(id="p-4", upc="N_07001_01001_MH", alternate_upcs="", region_id="r-4", piu_id="piu-4", state_id="s-4",
             nsv_zone_id="z-4", zone_id="", contractor_id="c-4", ae_ie_id="ae-4"),
    ])


def silver_tables():
    t = {name: enforce_table_schema(pd.DataFrame({"id": [f"{name}_{i}" for i in range(3)], "upc": UPC}), name)
         for name in FINAL_TABLE_SCHEMAS}
    t["geometry_parent"]["project_id"] = UPC
    t["master_ravelling"] = enforce_table_schema(pd.DataFrame(), "master_ravelling")       # empty table
    return t


def test_upc_spellings_match():
    ids, note = mpi.find_project_ids(master_df(), "n-02001-01009-dl")
    assert ids == dict(project_id="p-1", region_id="r-1", piu_id="piu-1", state_id="s-1", zone_id="z-1",
                       contractor_id="c-1", ae_ie_id="ae-1")
    assert "upc" in note


def test_zone_id_comes_from_nsv_zone_id():
    ids, _ = mpi.find_project_ids(master_df(), UPC)
    assert ids["zone_id"] == "z-1"                     # not the master's own zone_id column


def test_alternate_upcs_and_empty_master_values():
    ids, note = mpi.find_project_ids(master_df(), "N_09011_01003_RJ")
    assert ids["project_id"] == "p-2" and ids["contractor_id"] is None
    assert "alternate_upcs" in note and "contractor_id" in note


def test_not_in_master_and_ambiguous_give_none():
    assert mpi.find_project_ids(master_df(), "N_99999_01001_XX")[0] is None
    ids, note = mpi.find_project_ids(master_df(), "N/07001/01001/MH")       # two rows, different ids
    assert ids is None and "2 project master rows" in note


def test_fill_tables_all_id_columns_geometry_parent_kept():
    ids, _ = mpi.find_project_ids(master_df(), UPC)
    out, stats = mpi.fill_tables(silver_tables(), ids)
    for name, df in out.items():
        if name == "geometry_parent":
            assert (df["project_id"] == UPC).all()
            continue
        for col, val in ids.items():
            if col in df.columns and len(df):
                assert (df[col] == val).all(), (name, col)
    by = {r["table"]: r for r in stats}
    assert "geometry_parent" not in by
    assert by["master_pothole"] == dict(table="master_pothole", rows=3, filled=21, replaced=0, columns=7)
    assert by["master_ravelling"]["columns"] == 0                           # empty table untouched
    assert by["geometry_child"]["columns"] == 0 and by["master_chainage"]["columns"] == 0  # no id columns


def test_column_order_and_parquet_roundtrip(tmp_path):
    ids, _ = mpi.find_project_ids(master_df(), UPC)
    out, _ = mpi.fill_tables(silver_tables(), ids)
    df = out["master_rutting_parent"]
    assert list(df.columns) == FINAL_TABLE_SCHEMAS["master_rutting_parent"]
    p = tmp_path / "t.parquet"
    df.to_parquet(p, index=False)
    assert pd.read_parquet(p)["ae_ie_id"].tolist() == ["ae-1"] * 3


def test_existing_different_value_is_replaced():
    ids, _ = mpi.find_project_ids(master_df(), UPC)
    df = silver_tables()["master_pothole"]
    df["project_id"] = ["p-1", "old", None]
    new, st = mpi.fill_ids(df, ids)
    assert new["project_id"].tolist() == ["p-1"] * 3
    assert st["replaced"] == 1 and st["filled"] == 1 + 6 * 3


def test_apply_master_ids_never_stops_the_run(tmp_path, caplog):
    t = silver_tables()
    assert mpi.apply_master_ids(t, UPC, "") is t
    assert mpi.apply_master_ids(t, UPC, str(tmp_path / "missing.csv")) is t
    p = tmp_path / "m.csv"
    master_df().to_csv(p, index=False)
    assert mpi.apply_master_ids(t, "N_99999_01001_XX", str(p)) is t
    out = mpi.apply_master_ids(t, UPC, str(p))
    assert (out["master_cracking_10m"]["piu_id"] == "piu-1").all()


def test_patch_script_check_then_apply(tmp_path):
    silver = tmp_path / "Silver"
    folder = silver / "Zone=A" / "Phase=1" / "Cycle=2" / f"UPC={UPC}" / "dlm_kpi_new"
    folder.mkdir(parents=True)
    tables = silver_tables()
    for name in ("master_pothole", "master_roughness_parent", "geometry_parent", "master_ravelling"):
        tables[name].to_parquet(folder / f"{name}.parquet", index=False)
    mpath = tmp_path / "m.csv"
    master_df().to_csv(mpath, index=False)
    batch = tmp_path / "b.txt"
    batch.write_text(f"# test\n{UPC} A 1 2\nN_99999_01001_XX A 1 2\n", encoding="utf-8")
    env = tmp_path / ".env"
    env.write_text(f'SILVER_S3_ROOT="{silver.as_posix()}"\nMASTER_PROJECT_S3="{mpath.as_posix()}"\n', encoding="utf-8")
    script = os.path.join(ROOT, "scripts", "patch_master_ids.py")

    runs = []

    def run(*extra):
        runs.append(1)
        out = tmp_path / f"r{len(runs)}.csv"
        p = subprocess.run([sys.executable, script, str(batch), "--env-file", str(env), "--out", str(out), *extra],
                           capture_output=True, text=True)
        return p, pd.read_csv(out, dtype=str, keep_default_na=False)

    p, rep = run()
    assert p.returncode == 1, p.stderr                                       # one UPC not in the master
    assert pd.read_parquet(folder / "master_pothole.parquet")["project_id"].isna().all()   # check writes nothing
    st = dict(zip(rep["table"], rep["status"]))
    assert st["master_pothole"] == "TO FILL" and st["geometry_parent"] == "SKIPPED"
    assert st["master_ravelling"] == "EMPTY TABLE" and st["master_rutting_parent"] == "NO FILE"
    assert (rep["status"] == "NO PROJECT").sum() == 1

    p, rep = run("--apply")
    pot = pd.read_parquet(folder / "master_pothole.parquet")
    assert (pot["project_id"] == "p-1").all() and (pot["zone_id"] == "z-1").all()
    assert (pd.read_parquet(folder / "geometry_parent.parquet")["project_id"] == UPC).all()
    backups = list((silver / "_idpatch_backup").rglob("*.parquet"))
    assert sorted(b.name for b in backups) == ["master_pothole.parquet", "master_roughness_parent.parquet"]
    assert pd.read_parquet([b for b in backups if b.name == "master_pothole.parquet"][0])["project_id"].isna().all()

    p, rep = run("--apply")                                                  # second time: nothing left to do
    st = dict(zip(rep["table"], rep["status"]))
    assert st["master_pothole"] == "OK" and st["master_roughness_parent"] == "OK"
    assert len(list((silver / "_idpatch_backup").rglob("*.parquet"))) == 2
