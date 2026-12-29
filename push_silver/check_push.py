"""READ ONLY: is a pushed survey in the database exactly as in its silver files? Every row, every column.

    python check_push.py --surveys ../one.txt --fit-text image_name
    python check_push.py --surveys ../all43.txt --fit-text image_name --out reports/check43.csv

The silver files are read again and prepared exactly as push.py does (pothole filter, project ids, --fit-text, foreign
keys), then compared by primary key with the survey's rows in the database. Give the same --fit-text as in the push.
Per table: rows expected / in the database, missing, extra, values compared, values different (first examples printed).
Nothing is written: the database session is READ ONLY, S3 is only read. Exit code 0 = everything equal.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from datetime import date, datetime
from decimal import Decimal

import pandas as pd
from psycopg2.extensions import AsIs
from psycopg2.extras import Json
from sqlalchemy import text

from batch_push import read_surveys, silver_of
from dhms_push import config
from dhms_push.fit_text import fit_frame
from dhms_push.fk_fix import resolve as resolve_foreign_keys
from dhms_push.pothole_filter import filter_potholes
from dhms_push.prepare import rows_for_insert
from dhms_push.project_ids import apply_ids, lookup_ids
from dhms_push.schema import read_table_def
from dhms_push.silver import read_silver
from dhms_push.survey import scope_sql, scope_values, survey_of
from dhms_push.upc_override import override_upc

NUM = (int, float, Decimal)


def _json_same(a, b):
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_json_same(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_json_same(x, y) for x, y in zip(a, b))
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, NUM) and isinstance(b, NUM):
        return math.isclose(a, b, rel_tol=1e-12)
    return a == b


def same(want, got, c):
    """Is the database value the one push.py sent for column c (after the column type's own rounding)?"""
    if want is None or got is None:
        return want is None and got is None
    if isinstance(want, Json):
        return _json_same(json.loads(json.dumps(want.adapted)), got if not isinstance(got, str) else json.loads(got))
    if isinstance(want, bool) or isinstance(got, bool):
        return want == got
    if isinstance(want, NUM) and isinstance(got, NUM):
        dt = c["data_type"]
        if dt == "numeric" and c["numeric_scale"] is not None:                  # numeric(p,s): rounded to s digits
            return abs(float(want) - float(got)) <= 0.5 * 10.0 ** -c["numeric_scale"] * (1 + 1e-6) + 1e-12 * abs(want)
        return math.isclose(want, got, rel_tol=1e-6 if dt == "real" else 1e-12)
    if isinstance(want, datetime) and isinstance(got, datetime):
        if want.tzinfo is None or got.tzinfo is None:
            want, got = want.replace(tzinfo=None), got.replace(tzinfo=None)
        return want == got
    if isinstance(want, list):
        return isinstance(got, list) and [None if x is None else str(x) for x in want] == \
            [None if x is None else str(x) for x in got]
    if isinstance(want, date) or isinstance(got, date):
        return str(want) == str(got)
    if c["data_type"] == "character":                                          # char(n) is padded with blanks
        return str(want).rstrip() == str(got).rstrip()
    return str(want) == str(got)


def check(conn, schema, master, s, fit):
    """[one dict per table] and [example lines] of one survey."""
    folder, _ = silver_of(s)
    frames = {t: read_silver(folder, name)[0] for t, name, _ in config.TARGETS}
    if all(f is None for f in frames.values()):
        return [], [f"no silver files in {folder}"]
    survey = survey_of(frames, folder)
    if frames["master_pothole"] is not None:
        frames["master_pothole"], _ = filter_potholes(frames["master_pothole"])
    if s.get("survey_upc"):
        override_upc(frames, survey["upc"], s["upc"])
        survey = survey_of(frames, folder)
        survey["upc"] = s["upc"]
    notes = [f"survey: {p}" for p in survey["problems"]]
    ids = lookup_ids(conn, schema, master, survey["upc"] or "")
    if not ids["found"]:
        notes.append("UPC not found in the project master")

    defs, prepared, scopes = {}, {}, {}
    for table, _, _ in config.TARGETS:                                          # the same steps as push.py
        t = defs[table] = read_table_def(conn, schema, table)
        if not t.exists:
            if frames[table] is not None:
                notes.append(f"{table}: table not in the database")
            continue
        cols = [c["name"] for c in t.columns]
        if frames[table] is not None:
            prepared[table], _ = apply_ids(table, frames[table], cols, ids["ids"])
            if fit:
                prepared[table], _ = fit_frame(table, prepared[table], t, fit)
        for child, (ptable, pcol) in config.SCOPE_PARENT.items():
            if table == ptable and table in prepared and pcol in prepared[table]:
                survey.setdefault("parent_ids", {})[child] = set(prepared[table][pcol].dropna().astype(str))
        scopes[table] = scope_sql(table, cols, survey,
                                  values=scope_values(conn, schema, table, cols, prepared.get(table)))
    resolve_foreign_keys(conn, schema, defs, prepared, scopes, "replace")

    out = []
    for table, _, _ in config.TARGETS:
        if table not in prepared:
            continue
        t = defs[table]
        cols, data = rows_for_insert(t, prepared[table])
        pk = t.primary_key
        if not pk or any(k not in cols for k in pk) or scopes[table] is None:
            notes.append(f"{table}: no primary key / survey filter - NOT CHECKED")
            out.append({"table": table, "expected": len(data), "in_db": None, "missing": None, "extra": None,
                        "values": 0, "different": None, "result": "NOT CHECKED"})
            continue
        col_sql = ", ".join(f'"{c}"' for c in cols)
        rows = conn.execute(text(f'SELECT {col_sql} FROM "{schema}"."{table}" WHERE {scopes[table][0]}'),
                            scopes[table][1]).fetchall()
        at, cdef = [cols.index(k) for k in pk], [t.column(c) for c in cols]
        have = {tuple(str(r[i]) for i in at): r for r in rows}
        want = {tuple(str(r[i]) for i in at): r for r in data}
        missing, extra = want.keys() - have.keys(), have.keys() - want.keys()
        diff, example, n = Counter(), {}, 0
        for k, w in want.items():
            g = have.get(k)
            if g is None:
                continue
            for i, c in enumerate(cdef):
                if isinstance(w[i], AsIs):                                      # the database default was used
                    continue
                n += 1
                if not (w[i] is g[i] or same(w[i], g[i], c)):
                    diff[c["name"]] += 1
                    example.setdefault(c["name"], (k, getattr(w[i], "adapted", w[i]), g[i]))
        why = "" if t.column("cycle") or table in config.SCOPE_BY_COLUMN else \
            " (no cycle column: this table keeps only the last pushed survey of a UPC)"
        for kind, keys in (("missing in the database", missing), ("only in the database", extra)):
            if keys:
                notes.append(f"{table}: {len(keys):,} row(s) {kind}, e.g. {'|'.join(sorted(keys)[0])}{why}")
        for c, m in diff.most_common():
            k, w, g = example[c]
            notes.append(f"{table}.{c}: {m:,} value(s) differ, e.g. {'|'.join(k)}: silver {str(w)[:80]!r} | db {str(g)[:80]!r}")
        ok = not missing and not extra and not diff and len(rows) == len(data) == len(want)
        out.append({"table": table, "expected": len(data), "in_db": len(rows), "missing": len(missing),
                    "extra": len(extra), "values": n, "different": sum(diff.values()), "result": "OK" if ok else "PROBLEM"})
    return out, notes


def main() -> int:
    ap = argparse.ArgumentParser(description="Compare pushed surveys with their silver files (read only)")
    ap.add_argument("--surveys", required=True, help="survey list, as for batch_push.py")
    ap.add_argument("--fit-text", default="", help="the same value as in the push, e.g. image_name")
    ap.add_argument("--db", help="database name (overrides DB_NAME in .env)")
    ap.add_argument("--schema", help="schema (overrides DB_SCHEMA in .env)")
    ap.add_argument("--out", help="write the per-table result to this csv")
    a = ap.parse_args()
    db = config.load_db_settings(a.db, a.schema)
    fit = [x.strip() for x in a.fit_text.split(",") if x.strip()]
    surveys = read_surveys(a.surveys)
    if not surveys:
        print(f"No surveys in {a.surveys}")
        return 2
    engine, bad, result = config.get_engine(db), [], []
    print(f"READ ONLY check | database {db.name} | {len(surveys)} survey(s)")
    for n, s in enumerate(surveys, 1):
        name = f"{s['upc']} P{s['phase']} C{s['cycle']}"
        print(f"\n[{n}/{len(surveys)}] {name}", flush=True)
        try:
            with engine.connect() as conn:
                conn.execute(text("SET TRANSACTION READ ONLY"))
                rows, notes = check(conn, db.schema, db.master_table, s, fit)
                conn.rollback()
        except Exception as e:                                                  # one survey must not stop the rest
            rows, notes = [], [f"ERROR {type(e).__name__}: {str(e).splitlines()[0][:300]}"]
        if rows:
            print(pd.DataFrame(rows).to_string(index=False))
        for x in notes:
            print(f"  ! {x}")
        ok = bool(rows) and not notes and all(r["result"] == "OK" for r in rows)
        print(f"  => {'ALL OK' if ok else 'PROBLEM'}: {sum(r['expected'] for r in rows):,} rows, "
              f"{sum(r['values'] for r in rows):,} values compared", flush=True)
        result += [{"upc": s["upc"], "phase": s["phase"], "cycle": s["cycle"], **r} for r in rows]
        if not ok:
            bad.append(name)
    if a.out:
        pd.DataFrame(result).to_csv(a.out, index=False)
    print(f"\nsurveys ok: {len(surveys) - len(bad)}, not ok: {len(bad)}" + "".join(f"\n  {x}" for x in bad))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
