#!/usr/bin/env python3
"""
Before a batch run: does every survey have what main.py needs? READ ONLY, nothing is written to S3.

    python3 scripts/precheck_batch.py batches/batch_1230_1.txt batches/batch_1230_2.txt batches/batch_1230_3.txt

Per survey, with the paths and settings main.py itself uses (.env):
  tracker  exact = a row with this UPC + phase + cycle. main.py does not stop without one: it takes another phase / cycle
           of the UPC, or today's date when there is no date at all, and that date goes into the defect ids.
  intervals  reporting standard and interval (m) of ravelling / rutting / cracking / roughness; * = blank in the tracker,
           so main.py uses CA and 100 m
  bronze   lane folders of the backup, and which of Deliverable 1 - 4 have files
  ids      the UPC's row in the project master (project_id, region_id ...)
  silver   parquets already there: a run replaces them
"""
import argparse
import os
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config.settings import PipelineSettings  # noqa: E402
from main import parse_batch_entry  # noqa: E402
from src.common.fs_utils import list_dir, read_excel_df  # noqa: E402
from src.ingestion.backup_loader import discover_lane_folders  # noqa: E402
from src.ingestion.tracker_loader import find_tracker_row, parse_interval, parse_std  # noqa: E402
from src.output.master_project_ids import find_project_ids, load_master  # noqa: E402


def tracker_state(sheet, upc, phase, cycle):
    """(text, survey date, reporting intervals) of the row load_tracker_context() takes."""
    if sheet is None:
        return "SHEET NOT READ", None, "-"
    r, match, col = find_tracker_row(sheet, upc, phase, cycle)
    if r is None:
        return "NOT FOUND", None, "-"
    get = lambda i: r.iloc[i] if i < len(r) else None                                       # noqa: E731
    date = pd.to_datetime(get(col["survey_start"]), errors="coerce")
    iv = "/".join(f"{parse_std(get(col[d] - 1)) or 'CA*'}{parse_interval(get(col[d])) or '100*'}"
                  for d in ("ravelling", "rutting", "cracking", "roughness"))
    text = "exact" if match == "exact" else f"OTHER ({r.iloc[col['phase']]} {r.iloc[col['cycle']]})"
    return text, (None if pd.isna(date) else date.date()), iv


def main():
    ap = argparse.ArgumentParser(description="Read-only check of batch files before main.py runs them")
    ap.add_argument("batch_files", nargs="+")
    ap.add_argument("--env-file", default=".env")
    ap.add_argument("--data-root", default=None, help="local input folder, as for main.py")
    ap.add_argument("--tracker", default="", help="another tracker file (local or s3://) instead of TRACKER_S3")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    warnings.filterwarnings("ignore")

    def settings(upc, zone, phase, cycle):
        return PipelineSettings.from_cli(argparse.Namespace(upc=upc, zone=zone, phase=phase, cycle=cycle, data_root=a.data_root),
                                         env_file=a.env_file)

    entries = []
    for f in a.batch_files:
        for line in open(f, encoding="utf-8"):
            if line.strip() and not line.startswith("#"):
                if len(line.split()) < 4:
                    sys.exit(f"{f}: not 'UPC ZONE PHASE CYCLE': {line.strip()}")
                entries.append((os.path.basename(f), *parse_batch_entry(line.strip(), None)))
    if not entries:
        sys.exit("no surveys in the batch file(s)")
    first = settings(*entries[0][1:])
    if a.tracker:
        first.tracker_excel_path = a.tracker
    sheets, master = {}, None
    print(f"tracker: {first.tracker_excel_path}")
    for z in sorted({e[2].upper() for e in entries}):
        try:
            sheets[z] = read_excel_df(first.tracker_excel_path, sheet_name=f"Zone {z}", header=1)
        except Exception as e:
            print(f"  ! sheet Zone {z}: {e}")
    try:
        master = load_master(first.master_project_s3)
    except Exception as e:
        print(f"  ! project master {first.master_project_s3}: {e}")

    def one(entry):
        batch, upc, zone, phase, cycle = entry
        s, why = settings(upc, zone, phase, cycle), []
        trk, date, iv = tracker_state(sheets.get(zone.upper()), upc, phase, cycle)
        if trk != "exact":
            why.append(f"tracker {trk}")
        if date is None:
            why.append("no survey date -> today's date in the ids")
        lanes = discover_lane_folders(s.backup_base_dir)
        files = [n for n, d in enumerate((s.d1_dir, s.d2_dir, s.d3_dir, s.d4_dir), 1) if d and list_dir(d)]
        if not lanes:
            why.append("no backup lanes in Bronze")
        if len(files) < 4:
            why.append("Bronze deliverable missing: " + ",".join(f"D{n}" for n in range(1, 5) if n not in files))
        ids = find_project_ids(master, upc)[0] if master is not None else None
        if not ids:
            why.append("UPC not in the project master (ids stay empty)")
        old = sum(f.endswith(".parquet") for f in list_dir(s.silver_output_dir))
        return {"batch": batch, "upc": upc, "zone": zone, "P": phase, "C": cycle, "tracker": trk, "survey_date": date or "-", "intervals": iv,
                "lanes": ",".join(lanes) or "-", "D": ",".join(map(str, files)) or "-", "ids": "yes" if ids else "NO",
                "silver_now": old, "check": "; ".join(why) or "ok"}

    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        df = pd.DataFrame(list(ex.map(one, entries)))
    print(df.to_string(index=False))
    bad = df[df.check != "ok"]
    print(f"\nsurveys {len(df)} | ok {len(df) - len(bad)} | to look at {len(bad)} | silver already there {int((df.silver_now > 0).sum())}")
    return 1 if len(bad) else 0


if __name__ == "__main__":
    sys.exit(main())
