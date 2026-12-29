#!/usr/bin/env python3
"""
Patch Silver that is already written: fill project_id, region_id, piu_id, state_id, zone_id, contractor_id, ae_ie_id
of the 18 Silver tables of every survey in the batch files, from the project master (master_upc_project.csv).

New runs of main.py fill these columns themselves (MASTER_PROJECT_S3 in .env); this script is for Silver written
before that. Same mapping and rules: src/output/master_project_ids.py (geometry_parent keeps project_id = UPC).

  check (default)  reads only: what would be filled per survey / table -> logs/patch_master_ids_<time>.csv
  --apply          writes the filled parquets back to the same S3 path; the original of every changed file is
                   copied first to <SILVER_S3_ROOT>/_idpatch_backup/<time>/Zone=/Phase=/Cycle=/UPC=/dlm_kpi_new/

    python3 scripts/patch_master_ids.py batches/batch_1229_1.txt batches/batch_1229_2.txt batches/batch_1229_3.txt
    python3 scripts/patch_master_ids.py batches/batch_1229_*.txt --apply
    python3 scripts/patch_master_ids.py batches/x.txt --master s3://bucket/path/master_upc_project.csv

Batch lines: 'UPC ZONE PHASE CYCLE' or 'ZONE PHASE CYCLE UPC' (same as main.py --batch-file).
Exit code: 0 all surveys found in the master, 1 otherwise.
"""
import argparse
import csv
import io
import os
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from config.settings import parse_env_file, normalize_upc  # noqa: E402
from config.table_schema import SILVER_TABLES  # noqa: E402
from src.common.fs_utils import path_exists, read_file_bytes, write_file_bytes  # noqa: E402
from src.output.master_project_ids import (ID_COLUMNS, SKIP_TABLES, fill_ids, find_project_ids,  # noqa: E402
                                           load_master)

TABLES = [t for t in SILVER_TABLES if t != "dlm_validation_results"]
COLUMNS = ["batch", "zone", "phase", "cycle", "upc", "table", "rows", "status", "columns_filled", "values_filled",
           "values_replaced", "note"] + list(ID_COLUMNS)


def parse_line(line):
    p = line.split()
    if len(p) < 4:
        return None
    if "_" in p[0] or "/" in p[0]:
        return normalize_upc(p[0]), p[1], str(p[2]), str(p[3])
    return normalize_upc(p[3]), p[0], str(p[1]), str(p[2])


def read_batches(files):
    surveys = []
    for f in files:
        if not os.path.exists(f):
            sys.exit(f"batch file not found: {f}")
        for raw in open(f, encoding="utf-8-sig"):
            line = raw.strip()
            if line and not line.startswith("#") and parse_line(line):
                upc, zone, phase, cycle = parse_line(line)
                surveys.append(dict(batch=Path(f).stem, upc=upc, zone=zone, phase=phase, cycle=cycle))
    return surveys


def survey_dir(silver_root, s):
    return f"{silver_root}/Zone={s['zone']}/Phase={s['phase']}/Cycle={s['cycle']}/UPC={s['upc']}/dlm_kpi_new"


def patch_survey(s, master, silver_root, apply, backup_root):
    base = {k: s[k] for k in ("batch", "zone", "phase", "cycle", "upc")}
    ids, note = find_project_ids(master, s["upc"])
    if ids is None:
        return [dict(base, status="NO PROJECT", note=note)]
    idv = {c: ids.get(c) or "" for c in ID_COLUMNS}
    folder = survey_dir(silver_root, s)
    rows = []
    for table in TABLES:
        path = f"{folder}/{table}.parquet"
        r = dict(base, table=table, **idv)
        if table in SKIP_TABLES:
            rows.append(dict(r, status="SKIPPED", note="geometry_parent keeps project_id = UPC (DLM rule)"))
            continue
        if not path_exists(path):
            rows.append(dict(r, status="NO FILE", note=path))
            continue
        raw = read_file_bytes(path)
        df = pd.read_parquet(io.BytesIO(raw))
        new, st = fill_ids(df, ids)
        changed = st["filled"] + st["replaced"]
        status = ("EMPTY TABLE" if df.empty else "NO ID COLUMNS" if not st["columns"]
                  else "OK" if not changed else ("FILLED" if apply else "TO FILL"))
        if apply and changed:
            write_file_bytes(f"{backup_root}/{path[len(silver_root) + 1:]}", raw)      # original first
            buf = io.BytesIO()
            new.to_parquet(buf, index=False)
            write_file_bytes(path, buf.getvalue())
        rows.append(dict(r, rows=len(df), status=status, columns_filled=st["columns"], values_filled=st["filled"],
                         values_replaced=st["replaced"], note=note))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("batch_files", nargs="+")
    ap.add_argument("--env-file", default=str(ROOT / ".env"))
    ap.add_argument("--master", default="", help="project master CSV (default: MASTER_PROJECT_S3 in .env)")
    ap.add_argument("--silver-root", default="", help="default: SILVER_S3_ROOT in .env")
    ap.add_argument("--apply", action="store_true", help="write the filled parquets (originals backed up first)")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    env = parse_env_file(a.env_file)
    master_path = a.master or env.get("MASTER_PROJECT_S3", "")
    silver_root = (a.silver_root or env.get("SILVER_S3_ROOT", "")).rstrip("/")
    if not master_path or not silver_root:
        sys.exit(f"missing setting: master={master_path!r} silver_root={silver_root!r} "
                 f"(.env {a.env_file} must have MASTER_PROJECT_S3 and SILVER_S3_ROOT)")
    os.environ.setdefault("AWS_REGION", env.get("AWS_REGION", "ap-south-1"))
    surveys = read_batches(a.batch_files)
    try:
        master = load_master(master_path)
    except Exception as e:
        sys.exit(f"project master not read: {master_path} ({type(e).__name__}: {e}). "
                 f"Give another copy with --master <s3:// or local csv>.")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_root = f"{silver_root}/_idpatch_backup/{stamp}"
    print(f"{'APPLY' if a.apply else 'CHECK (nothing written)'}: {len(surveys)} surveys | master {master_path} "
          f"({len(master)} rows) | silver {silver_root}")

    report, no_project = [], 0
    for n, s in enumerate(surveys, 1):
        try:
            rows = patch_survey(s, master, silver_root, a.apply, backup_root)
        except Exception as e:
            rows = [dict(s, status="ERROR", note=f"{type(e).__name__}: {e}")]
        report += rows
        if rows[0]["status"] in ("NO PROJECT", "ERROR"):
            no_project += 1
            print(f"[{n}/{len(surveys)}] {s['upc']:<20} P{s['phase']} C{s['cycle']}  {rows[0]['status']}: {rows[0]['note']}")
            continue
        vals = sum(int(r.get("values_filled") or 0) + int(r.get("values_replaced") or 0) for r in rows)
        tabs = sum(1 for r in rows if r["status"] in ("FILLED", "TO FILL"))
        missing = sum(1 for r in rows if r["status"] == "NO FILE")
        print(f"[{n}/{len(surveys)}] {s['upc']:<20} P{s['phase']} C{s['cycle']}  project_id {rows[0].get('project_id')}"
              f" | tables {'filled' if a.apply else 'to fill'} {tabs}, values {vals}"
              + (f", NO FILE {missing}" if missing else ""))

    out = Path(a.out) if a.out else ROOT / "logs" / f"patch_master_ids_{stamp}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(report)
    st = pd.Series([r["status"] for r in report]).value_counts().to_dict()
    print(f"\nsurveys {len(surveys)} | not in master / error {no_project} | table status {st}\nreport: {out}")
    if a.apply:
        print(f"originals of changed files: {backup_root}/")
    else:
        print("check only - run again with --apply to write.")
    return 1 if no_project else 0


if __name__ == "__main__":
    sys.exit(main())
