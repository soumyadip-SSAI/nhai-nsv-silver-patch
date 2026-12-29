#!/usr/bin/env python3
"""
Read-only: which CA reporting interval does Deliverable 2 show, next to the one in the tracker? For surveys whose tracker
interval is blank (main.py then uses CA 100 m).

    python3 scripts/inspect_d2_intervals.py batches/batch_1230_*.txt              # only surveys with a blank interval
    python3 scripts/inspect_d2_intervals.py batches/batch_1230_*.txt --all

Per comparison file of D2: the most common value of every '... Reporting Interval' column (current cycle), and the most
common row length (End - Start Chainage), which is the interval of the sheet when there is no such column.
"""
import argparse
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config.settings import PipelineSettings  # noqa: E402
from main import parse_batch_entry  # noqa: E402
from src.common.fs_utils import list_dir, read_excel_df, read_parquet_df  # noqa: E402
from src.ingestion.tracker_loader import find_tracker_row, parse_interval, parse_std  # noqa: E402

DEFECTS = {"ravelling": "ravel", "rutting": "rut", "cracking": "crack", "roughness": "rough"}


def mode(s):
    v = pd.to_numeric(s, errors="coerce").dropna()
    return None if v.empty else f"{v.mode().iloc[0]:g} ({(v == v.mode().iloc[0]).mean():.0%} of {len(v)})"


def d2_lines(folder):
    out = []
    for f in sorted(x for x in list_dir(folder) if x.endswith(".parquet")):
        try:
            df = read_parquet_df(f"{folder}/{f}")
        except Exception as e:
            out.append(f"{f[-60:]}: READ ERROR {e}")
            continue
        names = {c: " ".join(str(c).split()) for c in df.columns}
        iv = {n: mode(df[c]) for c, n in names.items() if "interval" in n.lower() and "previous" not in n.lower()}
        iv = {n: m for n, m in iv.items() if m}
        find = lambda w: next((c for c, n in names.items() if re.search(rf"{w}[ _]*chainage", n, re.I)), None)     # noqa: E731
        a, b = find("start"), find("end")
        text = "; ".join(f"{n[:90]} = {m}" for n, m in iv.items())
        measured = any(w in " ".join(names.values()).lower() for w in DEFECTS.values())
        if a is not None and b is not None and measured:
            step = mode((pd.to_numeric(df[b], errors="coerce") - pd.to_numeric(df[a], errors="coerce")).abs())
            text += ("; " if text else "") + f"row length = {step}"
        if text:
            out.append(f"{f[-60:]}: {text}")
    return out


def main():
    ap = argparse.ArgumentParser(description="CA reporting intervals in Deliverable 2 next to the tracker (read only)")
    ap.add_argument("batch_files", nargs="+")
    ap.add_argument("--all", action="store_true", help="every survey, not only those with a blank tracker interval")
    ap.add_argument("--env-file", default=".env")
    ap.add_argument("--data-root", default=None)
    a = ap.parse_args()
    entries = [parse_batch_entry(x.strip(), None) for f in a.batch_files for x in open(f, encoding="utf-8")
               if x.strip() and not x.startswith("#")]

    def settings(e):
        return PipelineSettings.from_cli(argparse.Namespace(upc=e[0], zone=e[1], phase=e[2], cycle=e[3], data_root=a.data_root),
                                         env_file=a.env_file)

    path, sheets = settings(entries[0]).tracker_excel_path, {}
    for z in sorted({e[1].upper() for e in entries}):
        sheets[z] = read_excel_df(path, sheet_name=f"Zone {z}", header=1)

    def one(e):
        row, match, col = find_tracker_row(sheets[e[1].upper()], *(e[0], e[2], e[3]))
        iv = {d: None if row is None else parse_interval(row.iloc[col[d]]) for d in DEFECTS}
        if not a.all and all(iv.values()):
            return None
        text = " ".join(f"{d}={(row is not None and parse_std(row.iloc[col[d] - 1])) or ''}{v or 'BLANK'}" for d, v in iv.items())
        return [f"\n{e[0]} {e[1]} P{e[2]} C{e[3]} | tracker ({match}): {text}"] + \
               [f"   {x}" for x in d2_lines(settings(e).d2_dir) or ["no interval or comparison table found in D2"]]

    with ThreadPoolExecutor(max_workers=8) as ex:
        for lines in ex.map(one, entries):
            if lines:
                print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
