"""
Project-level ID columns of the Silver tables from the project master CSV (master_upc_project.csv).

Columns filled, in every Silver table that has them (same mapping as nsv_pipeline_rcw/silver):

    Silver column    master_upc_project column
    project_id       id
    region_id        region_id
    piu_id           piu_id
    state_id         state_id
    zone_id          nsv_zone_id
    contractor_id    contractor_id
    ae_ie_id         ae_ie_id

The UPC's row is the one whose 'upc' equals the UPC, else the one that lists the UPC in 'alternate_upcs'. Case and the
characters / - _ and spaces are ignored (N/02001/01009/DL = N_02001_01009_DL). Nothing is guessed: no row, or two rows
with different ids, and the columns stay as they are (NULL), with a warning.

geometry_parent is left out: its project_id keeps the UPC text (DLM rule, as in the RCW silver and the DB push).

The master is read from MASTER_PROJECT_S3 in .env (s3:// or a local path), once per process.
"""
import io
import logging
import re
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

logger = logging.getLogger("dlm_pipeline.master_ids")      # child of the run logger: INFO lines reach the run log

ID_COLUMNS: Dict[str, str] = {
    "project_id": "id",
    "region_id": "region_id",
    "piu_id": "piu_id",
    "state_id": "state_id",
    "zone_id": "nsv_zone_id",
    "contractor_id": "contractor_id",
    "ae_ie_id": "ae_ie_id",
}
SKIP_TABLES = {"geometry_parent"}

_MASTER_CACHE: Dict[str, pd.DataFrame] = {}


def upc_key(value: Any) -> str:
    """N/02001/01009/DL, N_02001_01009_DL and n-02001-01009-dl all give N0200101009DL."""
    return re.sub(r"[\s/_\-]", "", str(value or "")).upper()


def blank(v: Any) -> bool:
    return v is None or (isinstance(v, float) and pd.isna(v)) or str(v).strip() in ("", "nan", "None", "null", "NaT")


def load_master(path: str) -> pd.DataFrame:
    """The project master as text columns (cached per path). Raises when it cannot be read."""
    if path not in _MASTER_CACHE:
        from src.common.fs_utils import read_file_bytes
        df = pd.read_csv(io.BytesIO(read_file_bytes(path)), dtype=str, keep_default_na=False)
        if "upc" not in df.columns:
            raise ValueError(f"project master {path} has no 'upc' column")
        missing = [src for src in ID_COLUMNS.values() if src not in df.columns]
        if missing:
            logger.warning("Project master %s has no column(s) %s: those Silver columns stay NULL", path, missing)
        _MASTER_CACHE[path] = df
    return _MASTER_CACHE[path]


def find_project_ids(master: pd.DataFrame, upc: str) -> Tuple[Optional[Dict[str, Optional[str]]], str]:
    """({silver column: value}, note) of the UPC's master row; (None, reason) when absent or ambiguous."""
    want = upc_key(upc)
    hits = master[master["upc"].map(upc_key) == want]
    how = "upc"
    if hits.empty and "alternate_upcs" in master.columns:
        alt = master["alternate_upcs"].map(
            lambda s: {upc_key(x) for x in re.split(r"[\n,;|]+", str(s or "")) if x.strip()})
        hits = master[alt.map(lambda keys: want in keys)]
        how = "alternate_upcs"
    if hits.empty:
        return None, f"UPC {upc} not in the project master"
    present = [src for src in ID_COLUMNS.values() if src in hits.columns]
    distinct = hits[present].drop_duplicates()
    if len(distinct) > 1:
        return None, (f"UPC {upc} matches {len(distinct)} project master rows with different ids "
                      f"({', '.join(hits['upc'].astype(str))}) - not filled")
    row = distinct.iloc[0]
    ids = {col: (str(row[src]).strip() or None) if src in row.index else None for col, src in ID_COLUMNS.items()}
    note = f"found on {how} ({hits['upc'].iloc[0]})"
    empty = [c for c, v in ids.items() if v is None]
    if empty:
        note += f"; empty in the master: {', '.join(empty)}"
    return ids, note


def fill_ids(df: pd.DataFrame, ids: Dict[str, Optional[str]]) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Set the ID columns the table has to the master values. Returns (table, {filled, replaced, columns})."""
    stats = {"filled": 0, "replaced": 0, "columns": 0}
    if df is None or df.empty:
        return df, stats
    cols = [c for c, v in ids.items() if v is not None and c in df.columns]
    if not cols:
        return df, stats
    out = df.copy()
    for c in cols:
        cur = out[c]
        isblank = cur.map(blank)
        stats["filled"] += int(isblank.sum())
        stats["replaced"] += int((~isblank & (cur.astype(str) != ids[c])).sum())
        out[c] = pd.Series([ids[c]] * len(out), index=out.index, dtype=object)
        stats["columns"] += 1
    return out, stats


def fill_tables(tables: Dict[str, pd.DataFrame], ids: Dict[str, Optional[str]]
                ) -> Tuple[Dict[str, pd.DataFrame], List[Dict[str, Any]]]:
    """fill_ids on every table except SKIP_TABLES. Returns (tables, one stat row per table)."""
    out = dict(tables)
    rows: List[Dict[str, Any]] = []
    for name, df in tables.items():
        if name in SKIP_TABLES or df is None:
            continue
        new, st = fill_ids(df, ids)
        out[name] = new
        rows.append(dict(table=name, rows=0 if df is None else len(df), **st))
    return out, rows


def apply_master_ids(tables: Dict[str, pd.DataFrame], upc: str, master_path: str) -> Dict[str, pd.DataFrame]:
    """Pipeline step: fill the ID columns of all Silver tables of the UPC. Never stops the run (warning instead)."""
    if not master_path:
        logger.warning("MASTER_PROJECT_S3 not set in .env: %s stay NULL", ", ".join(ID_COLUMNS))
        return tables
    try:
        master = load_master(master_path)
    except Exception as e:
        logger.warning("Project master not read (%s: %s): %s stay NULL", type(e).__name__, e, ", ".join(ID_COLUMNS))
        return tables
    ids, note = find_project_ids(master, upc)
    if ids is None:
        logger.warning("Project ids not filled: %s (%s stay NULL)", note, ", ".join(ID_COLUMNS))
        return tables
    out, rows = fill_tables(tables, ids)
    n_tab = sum(1 for r in rows if r["columns"])
    logger.info("Project ids from %s: %s; %d table(s) filled, %d values (project_id %s)",
                master_path, note, n_tab, sum(r["filled"] + r["replaced"] for r in rows), ids.get("project_id"))
    return out
