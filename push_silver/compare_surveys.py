"""READ ONLY: is a pushed survey filled the same way as a survey that is already in the database?

    python compare_surveys.py --ref "N/01004/01007/PB 3 1" --new "N_04040_01002_DL 1 2"          # UPC PHASE CYCLE

Two surveys are different roads, so their values differ. Compared per table and column, database rows only:
  EMPTY IN NEW   the reference has values, the new survey has none (NEW ONLY: the other way round)
  FILL           share of filled rows differs by more than 25 points
  FORMAT         text built differently (ids, dates, file names; digits, UPC, lane and side are ignored) or another URL host
  CATEGORY       a word the reference never uses (columns with few different values, e.g. road_condition)
  JSON KEYS      other keys inside a JSON column
  SCALE          median more than 10x bigger / smaller (a unit problem?)
A finding is something to look at, not always an error. Every column goes to the csv (--out). Nothing is written to the
database: the session is READ ONLY.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter

import pandas as pd
from sqlalchemy import text

from dhms_push import config
from dhms_push.schema import read_table_def
from dhms_push.survey import parent_ids_in_db, scope_sql, scope_values

FEW = 15                                                   # up to so many different texts = a category column
UPC_RE = re.compile(r"(?<![A-Za-z0-9])[A-Z]([-_/])\d{3,}[A-Z]?\1\d{3,}\1[A-Z]{2}(?![A-Za-z])")
_NUM = ("smallint", "integer", "bigint", "numeric", "real", "double precision")


def filled(s: pd.Series) -> pd.Series:
    """The values that say something: no NULL, blank text, empty list / JSON."""
    return s[s.map(lambda v: v is not None and v == v and not (isinstance(v, (str, list, dict)) and not
                   (v.strip() if isinstance(v, str) else v)))]


def shape(v) -> str:
    """How a text is built: URL -> its host; else UPC -> <UPC>, L1 / R2 -> <LANE>, LHS / RHS -> <SIDE>, digits -> 9."""
    v = str(v).strip()
    m = re.match(r"(https?://[^/]+)", v)
    if m:
        return m.group(1)
    v = UPC_RE.sub(lambda x: f"<UPC{x.group(1)}>", v)
    v = re.sub(r"(?<![A-Za-z0-9])(LHS|RHS)(?![A-Za-z0-9])", "<SIDE>", v)
    v = re.sub(r"(?<![A-Za-z0-9])[LR]\d(?!\d)", "<LANE>", v)
    return re.sub(r"\d+(\.\d+)?", "9", v)[:120]


def json_keys(vals) -> set:
    out = set()
    for v in vals:
        try:
            v = json.loads(v) if isinstance(v, str) else v
        except ValueError:
            continue
        for x in v if isinstance(v, list) else [v]:
            if isinstance(x, dict):
                out |= set(x)
    return out


def _show(items, n=4):
    items = [str(x)[:90] for x in items]
    return ", ".join(items[:n]) + (f" (+{len(items) - n})" if len(items) > n else "")


def compare_column(ref: pd.Series, new: pd.Series, data_type: str) -> tuple:
    """([(kind, text)], example of ref, example of new, filled % of ref, filled % of new)"""
    a, b = filled(ref), filled(new)
    pa, pb = 100.0 * len(a) / max(len(ref), 1), 100.0 * len(b) / max(len(new), 1)
    ex = [str(x.iloc[0])[:120] if len(x) else "" for x in (a, b)]
    f = []
    if len(a) and not len(b):
        f.append(("EMPTY IN NEW", f"reference filled {pa:.0f}%, e.g. {ex[0][:90]}"))
    elif len(b) and not len(a):
        f.append(("NEW ONLY", f"new filled {pb:.0f}%, e.g. {ex[1][:90]}"))
    elif len(a) and len(b):
        if abs(pa - pb) > 25:
            f.append(("FILL", f"filled {pa:.0f}% in the reference, {pb:.0f}% in new"))
        dt = (data_type or "").lower()
        if dt in _NUM:
            ma, mb = (pd.to_numeric(x, errors="coerce").abs().median() for x in (a, b))
            if ma and mb and ma == ma and mb == mb and not 0.1 <= mb / ma <= 10:
                f.append(("SCALE", f"median {ma:g} in the reference, {mb:g} in new"))
        elif dt in ("json", "jsonb"):
            ka, kb = json_keys(a), json_keys(b)
            if ka != kb:
                f.append(("JSON KEYS", f"missing in new: {_show(sorted(ka - kb), 12) or '-'} | "
                                       f"new only: {_show(sorted(kb - ka), 12) or '-'}"))
        elif not dt.startswith(("date", "timestamp", "bool")):
            sa, sb = Counter(a.map(shape)), Counter(b.map(shape))
            va, vb = set(a.astype(str)), set(b.astype(str))
            words = not any(re.search(r"\d", v) for v in va | vb)
            if words and len(va) <= FEW and len(vb) <= FEW:
                if vb - va:
                    f.append(("CATEGORY", f"new uses {_show(sorted(vb - va))} | reference uses {_show(sorted(va))}"))
            elif not words and sb.most_common(1)[0][0] not in sa:
                f.append(("FORMAT", f"reference {_show([x for x, _ in sa.most_common(2)], 2)} | "
                                    f"new {_show([x for x, _ in sb.most_common(2)], 2)}"))
    return f, ex[0], ex[1], pa, pb


def survey_arg(v: str) -> dict:
    p = v.split()
    if len(p) != 3:
        raise argparse.ArgumentTypeError('give "UPC PHASE CYCLE", e.g. "N/01004/01007/PB 3 1"')
    return {"upc": p[0], "phase": p[1], "cycle": p[2]}


def load(conn, schema, table, t, survey) -> pd.DataFrame:
    cols = [c["name"] for c in t.columns]
    s = dict(survey)
    if table in config.SCOPE_PARENT:                       # geometry_child: by the survey's own geometry_parent rows
        s["parent_ids"] = {table: set(parent_ids_in_db(conn, schema, table, survey))}
    sc = scope_sql(table, cols, s, values=scope_values(conn, schema, table, cols))
    if sc is None:
        raise ValueError("no column to find the survey's rows by")
    rows = conn.execute(text(f'SELECT * FROM "{schema}"."{table}" WHERE {sc[0]}'), sc[1]).fetchall()
    return pd.DataFrame([tuple(r) for r in rows], columns=cols, dtype=object)


def main() -> int:
    ap = argparse.ArgumentParser(description="Compare how two surveys in the database are filled (read only)")
    ap.add_argument("--ref", required=True, type=survey_arg, help='the survey to compare with: "UPC PHASE CYCLE"')
    ap.add_argument("--new", required=True, type=survey_arg, help='the survey to look at: "UPC PHASE CYCLE"')
    ap.add_argument("--db", help="database name (overrides DB_NAME in .env)")
    ap.add_argument("--schema", help="schema (overrides DB_SCHEMA in .env)")
    ap.add_argument("--out", help="csv with every table and column")
    a = ap.parse_args()
    db = config.load_db_settings(a.db, a.schema)
    engine, every, total, no_ref, no_new = config.get_engine(db), [], Counter(), 0, 0
    name = lambda s: f"{s['upc']} P{s['phase']} C{s['cycle']}"                                   # noqa: E731
    print(f"READ ONLY | database {db.name}\nreference: {name(a.ref)}\nnew:       {name(a.new)}")
    with engine.connect() as conn:
        conn.execute(text("SET TRANSACTION READ ONLY"))
        for table, _, _ in config.TARGETS:
            t = read_table_def(conn, db.schema, table)
            if not t.exists:
                print(f"\n{table}: not in the database")
                continue
            ref, new = (load(conn, db.schema, table, t, s) for s in (a.ref, a.new))
            no_ref, no_new = no_ref + len(ref), no_new + len(new)
            print(f"\n{table}: rows reference {len(ref):,}, new {len(new):,}", flush=True)
            if not len(ref) or not len(new):
                kind = "NO ROWS" if len(ref) or len(new) else ""
                if kind:
                    total[kind] += 1
                    print(f"  ! NO ROWS       in {'the reference' if not len(ref) else 'new'} - columns not compared")
                every.append({"table": table, "column": "", "finding": kind, "detail": "", "ref_rows": len(ref),
                              "new_rows": len(new)})
                continue
            clean = 0
            for c in t.columns:
                f, ea, eb, pa, pb = compare_column(ref[c["name"]], new[c["name"]], c["data_type"])
                clean += not f
                for kind, detail in f:
                    total[kind] += 1
                    print(f"  ! {kind:13s} {c['name']}: {detail}")
                every.append({"table": table, "column": c["name"], "finding": "; ".join(k for k, _ in f),
                              "detail": " || ".join(d for _, d in f), "ref_rows": len(ref), "new_rows": len(new),
                              "ref_filled_pct": round(pa, 1), "new_filled_pct": round(pb, 1), "type": c["type"],
                              "ref_example": ea, "new_example": eb})
            print(f"  {clean} of {len(t.columns)} columns alike")
        conn.rollback()
    if a.out:
        pd.DataFrame(every).to_csv(a.out, index=False)
        print(f"\nevery column: {a.out}")
    for n, s in ((no_ref, a.ref), (no_new, a.new)):
        if not n:
            print(f"\n{name(s)}: NO ROWS in any table - check UPC, phase and cycle")
    print("\nfindings: " + (", ".join(f"{k} {v}" for k, v in total.most_common()) or "none"))
    return 2 if not (no_ref and no_new) else 1 if total else 0


if __name__ == "__main__":
    sys.exit(main())
