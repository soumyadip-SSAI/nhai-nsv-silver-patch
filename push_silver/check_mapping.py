"""Read-only, before a push: do the silver ids of every survey belong to its UPC?

  python check_mapping.py --surveys ../push_1230_3.txt [--jobs 2] [--out reports/mapping.csv]

Per survey, from the silver files (S3) and master_upc_project of the database in .env:
  MASTER   the UPC is in the master, on one row only
  IDS      project_id, region_id, piu_id, state_id, zone_id, contractor_id, ae_ie_id of every silver table = the master row
           (a difference is a warning: the push writes the ids of the DATABASE, whatever the silver holds)
  SURVEY   upc / upc_code, zone, phase, cycle of every row are those of the survey list
  KEYS     every id starts with <UPC>_P<phase>_C<cycle>_, none is empty or twice
  LINKS    every child row points to a parent of the same survey
Verdict: OK, WARN (push is right, silver differs) or WRONG (do not push). Exit code 1 when a survey is WRONG.
Nothing is written to the database or S3.
"""
from __future__ import annotations

import argparse
import csv
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
from sqlalchemy import text

from batch_push import read_surveys, silver_of
from dhms_push import config
from dhms_push.project_ids import lookup_ids, upc_key
from dhms_push.silver import read_silver

# silver child table, silver parent table, parent column that the child's parent_id holds
LINKS = [("master_roughness_child_10m", "master_roughness_parent", "parent_id"),
         ("master_roughness_as_per_ca", "master_roughness_parent", "parent_id"),
         ("master_rutting_child_10m", "master_rutting_parent", "parent_id"),
         ("master_rutting_as_per_ca", "master_rutting_parent", "parent_id"),
         ("master_cracking_10m", "master_cracking_as_per_ca", "id"),
         ("master_ravelling_10m", "master_ravelling", "id"),
         ("geometry_child", "geometry_parent", "id")]


def norm(v):
    """12, 12.0, '12' and '12.0' are the same id; empty values give ''"""
    if v is None or (not isinstance(v, str) and pd.isna(v)):
        return ""
    s = re.sub(r"^(-?\d+)\.0+$", r"\1", str(v).strip())
    return "" if s.lower() in ("nan", "none", "null", "nat", "<na>") else s


def values(df, col):
    return {norm(v): int(n) for v, n in df[col].value_counts(dropna=False).items()}


def check_tables(frames, s, ids):
    """(wrong, warnings) of one survey; frames = {silver table: DataFrame}, ids = the master ids"""
    wrong, warn = [], []
    upc = re.sub(r"[/\s]+", "_", s["upc"])
    want = {"zone": s["zone"].upper(), "phase": s["phase"], "cycle": s["cycle"]}
    start = re.compile(rf"^{re.escape(upc)}_P{s['phase']}_C{s['cycle']}_", re.I)
    bad_ids = {}
    for t, df in frames.items():
        for col, v in ids.items():
            if col in df.columns and (t, col) not in config.KEEP_SILVER_VALUE:
                for got, n in values(df, col).items():
                    if got != norm(v):
                        bad_ids.setdefault((col, got or "empty", norm(v) or "empty"), []).append(t)
        for col in ("upc", "upc_code"):
            other = {v: n for v, n in values(df, col).items() if upc_key(v) != upc_key(upc)} if col in df.columns else {}
            if other:
                wrong.append(f"SURVEY {t}.{col}: other UPC {list(other)[:3]} in {sum(other.values())} rows")
        for col, w in want.items():
            other = {v: n for v, n in values(df, col).items() if v.upper().replace("ZONE", "").strip() != w} if col in df.columns else {}
            if other:
                wrong.append(f"SURVEY {t}.{col}: {list(other)[:3]} instead of {w} in {sum(other.values())} rows")
        if "id" in df.columns:
            k = df["id"].map(norm)
            n_form, n_twice = int((~k.str.match(start)).sum()), int(k.duplicated().sum())
            if n_form:
                wrong.append(f"KEYS {t}: {n_form} id(s) without {upc}_P{s['phase']}_C{s['cycle']}_, e.g. '{k[~k.str.match(start)].iloc[0][:60]}'")
            if n_twice:
                wrong.append(f"KEYS {t}: {n_twice} id(s) twice")
    for (col, got, w), tabs in bad_ids.items():
        warn.append(f"IDS {col}: silver {got}, database {w} in {len(tabs)} table(s)")
    for child, parent, col in LINKS:
        c, p = frames.get(child), frames.get(parent)
        if c is None or c.empty:
            continue
        have = set() if p is None else set(p[col].map(norm))
        k = c["parent_id"].map(norm)
        lost = k[~k.isin(have) | (k == "")]
        if len(lost):
            wrong.append(f"LINKS {child}: {len(lost)} of {len(c)} rows without a parent in {parent}, e.g. '{lost.iloc[0][:60]}'")
    return wrong, warn


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--surveys", required=True, help="same file as batch_push.py")
    ap.add_argument("--jobs", type=int, default=2, help="surveys read at the same time")
    ap.add_argument("--out", default="reports/mapping.csv")
    a = ap.parse_args()
    surveys = read_surveys(a.surveys)
    if not surveys:
        sys.exit(f"no survey lines in {a.surveys}")
    db, master = config.load_db_settings(), {}
    with config.get_engine(db).connect() as c:
        c.execute(text("SET SESSION CHARACTERISTICS AS TRANSACTION READ ONLY"))
        c.commit()
        for s in surveys:
            master[s["upc"]] = lookup_ids(c, db.schema, db.master_table, s["upc"])
    print(f"database {db.name} | master {db.master_table} | {len(surveys)} surveys\n", flush=True)

    def one(s):
        m = master[s["upc"]]
        wrong, warn = [], []
        if not m["found"]:
            wrong.append(f"MASTER {m['how']} - the push will be BLOCKED")
        elif "rows match" in m["how"]:
            wrong.append(f"MASTER {m['how']} - which project is it?")
        warn += [f"MASTER {x}" for x in m["missing"]]
        folder, n_tab = "", 0
        try:
            folder, _ = silver_of(s)
            frames = {}
            for _, name, _ in config.TARGETS:
                df, _ = read_silver(folder, name)
                if df is not None:
                    keep = set(config.ID_COLUMNS) | {"id", "parent_id", "upc", "upc_code", "zone", "phase", "cycle"}
                    frames[name] = df[[x for x in df.columns if x in keep]]
            n_tab = len(frames)
            if not frames:
                wrong.append(f"no silver files in {folder}")
            else:
                gone = [n for _, n, _ in config.TARGETS if n not in frames]
                if gone:
                    warn.append(f"FILES not in silver: {', '.join(gone)}")
                w1, w2 = check_tables(frames, s, m["ids"] if m["found"] else {})
                wrong, warn = wrong + w1, warn + w2
        except Exception as e:
            wrong.append(f"ERROR {type(e).__name__}: {e}")
        return s, m, n_tab, folder, wrong, warn

    rows, count = [], {"OK": 0, "WARN": 0, "WRONG": 0}
    with ThreadPoolExecutor(max_workers=max(1, a.jobs)) as ex:
        for s, m, n_tab, folder, wrong, warn in ex.map(one, surveys):
            v = "WRONG" if wrong else "WARN" if warn else "OK"
            count[v] += 1
            ids = {k: norm(x) for k, x in m["ids"].items()}
            on = (m["row"] or {}).get(config.MASTER_UPC_COLUMN, "")
            print(f"{v:5s} {s['upc']:22s} {s['zone']} P{s['phase']} C{s['cycle']}  tables {n_tab:2d}  master UPC {str(on)[:40]!r}  "
                  + " ".join(f"{k[:-3]}={x or '-'}" for k, x in ids.items()), flush=True)
            for x in wrong + warn:
                print(f"        {x}", flush=True)
            rows.append({"upc": s["upc"], "zone": s["zone"], "phase": s["phase"], "cycle": s["cycle"], "result": v, "tables": n_tab,
                         "master_upc": on, "matched_on": m["how"], **ids, "wrong": " | ".join(wrong), "warnings": " | ".join(warn),
                         "silver": folder})
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nTOTAL {len(rows)} | OK {count['OK']} | WARN {count['WARN']} | WRONG {count['WRONG']}\n{a.out}")
    sys.exit(1 if count["WRONG"] else 0)


if __name__ == "__main__":
    main()
