"""
Tracker and survey metadata loader for the DLM Extraction Pipeline.

Migrated from Notebook Cell 3 (Tracker and D2 Threshold Parsing).
Preserves all business logic:
- Sheet lookup by Zone (e.g. 'Zone B')
- Columns found by their header, so columns added to the tracker do not shift the values (else by the old position)
- Fuzzy UPC normalization (replacing '/' and '_' and lowercase matching); the row that names exactly this UPC wins
- Phase and Cycle matching
- Extracting survey dates, PIU, contractor, AE/IE, state, pavement type, PCI
- Extracting defect standards and reporting intervals
- D2 filename override ('As per CA' or 'As per IRC')
"""

import copy
import os
import re
import pandas as pd
from typing import Any, Dict, Optional
from src.common.logger import logger
from src.common.constants import LEVEL_STANDARDS
from src.common.fs_utils import path_exists, list_dir, read_excel_df


def parse_std(val: Any) -> Optional[str]:
    """Parse standard string to either 'IRC', 'CA', or None."""
    s = str(val).strip().upper() if pd.notna(val) else ""
    if "IRC" in s:
        return "IRC"
    if "CA" in s:
        return "CA"
    return None


def parse_interval(val: Any) -> Optional[int]:
    """Parse reporting interval to integer meters; None when it is no usable interval (12.5 or 2400 is a threshold)."""
    try:
        v = float(val)
    except (ValueError, TypeError):
        return None
    if pd.isna(v):
        return None
    if v % 10 or not 10 <= v <= 1000:
        logger.warning(f"Tracker reporting interval {val!r} is not an interval in meters - ignored")
        return None
    return int(v)


# value -> (header text(s) in the tracker, position in the first tracker layout, used when the header is not there)
TRACKER_COLUMNS = {
    "phase": (("phase",), 2), "cycle": (("cycle",), 3), "state": (("state",), 6), "piu": (("piu", "piu/pmu/nh division"), 7),
    "contractor": (("contractor/ concessionaire",), 8), "ae_ie": (("ae/ ie",), 9),
    "survey_start": (("actual survey start date",), 21), "survey_end": (("actual survey end date",), 22),
    "pavement_type": (("type of pavement",), 42), "pci": (("pci",), 43),
    "ravelling": (("ravelling",), 47), "rutting": (("rutting",), 49), "cracking": (("cracks", "cracking"), 51),
    "roughness": (("roughness",), 53),
}
UPC_COLUMN = 12                                             # its header differs per sheet


def tracker_columns(df: pd.DataFrame) -> Dict[str, int]:
    """{value: column position}. The interval columns have their 'Reporting as per CA/IRC' column just before them.
    'upc_alt' (only when present): the UPC the survey was conducted under, for rows without the O&M master UPC."""
    heads = [re.sub(r"\.\d+$", "", " ".join(str(c).split())).lower() for c in df.columns]
    out = {}
    for key, (names, old) in TRACKER_COLUMNS.items():
        out[key] = next((i for i, h in enumerate(heads) if h in names), old)
    alt = next((i for i, h in enumerate(heads) if h.startswith("upc as per survey") and i != UPC_COLUMN), None)
    if alt is not None:
        out["upc_alt"] = alt
    return out


def _upc_text(v: Any) -> str:
    return "" if pd.isna(v) else str(v).strip().replace("/", "_").replace("_", "").lower()


def find_tracker_row(df: pd.DataFrame, upc: str, phase: Any, cycle: Any) -> tuple:
    """(row, match, column positions): match is 'exact' (this phase and cycle), 'other' (only another phase / cycle of the
    UPC is there) or 'none'. Of several rows: the exact phase / cycle, then the one that names only this UPC, then one
    with a survey date, then the first."""
    col = tracker_columns(df)
    want, best, best_rank = _upc_text(upc), None, None
    if len(df.columns) <= UPC_COLUMN:
        return None, "none", col
    for _, row in df.iterrows():
        have = _upc_text(row.iloc[UPC_COLUMN]) or (_upc_text(row.iloc[col["upc_alt"]]) if "upc_alt" in col else "")
        if not have or (want not in have and have not in want):
            continue
        ph = str(row.iloc[col["phase"]]).lower().replace("phase", "").strip()
        cy = str(row.iloc[col["cycle"]]).lower().replace("cycle", "").strip()
        dated = len(row) > col["survey_start"] and pd.notna(pd.to_datetime(row.iloc[col["survey_start"]], errors="coerce"))
        rank = (ph == str(phase).strip() and cy == str(cycle).strip(), have == want, bool(dated))
        if best is None or rank > best_rank:
            best, best_rank = row, rank
    return best, ("none" if best is None else "exact" if best_rank[0] else "other"), col


def get_default_tracker_context() -> Dict[str, Any]:
    defs = {
        d: {"standard": "CA", "interval_m": 100}
        for d in ["ravelling", "rutting", "cracking", "roughness", "pothole"]
    }
    return {
        "survey_start_date": None,
        "survey_end_date": None,
        "piu": None,
        "ae_ie": None,
        "contractor": None,
        "state": None,
        "pavement_type": None,
        "pci": None,
        "threshold_label_override": None,
        "defect_standards": defs,
        "raw_defect_standards": copy.deepcopy(defs),
    }


def load_tracker_context(
    tracker_path: str,
    d2_base: str,
    zone: str,
    phase: str,
    cycle: str,
    upc_slash: str,
) -> Dict[str, Any]:
    """
    Load tracker metadata and defect reporting standards for a specific UPC.
    """
    sheet_map = {"A": "Zone A", "B": "Zone B", "C": "Zone C", "D": "Zone D", "E": "Zone E"}
    sheet_name = sheet_map.get(zone.upper(), f"Zone {zone}")
    ctx = get_default_tracker_context()

    if not path_exists(tracker_path):
        logger.warning(f"Tracker path not found: {tracker_path}. Using default context.")
        _apply_d2_override(ctx, d2_base)
        return ctx

    try:
        df = read_excel_df(tracker_path, sheet_name=sheet_name, header=1)
    except Exception as e:
        logger.warning(f"Could not load tracker from {tracker_path} (sheet {sheet_name}): {e}")
        _apply_d2_override(ctx, d2_base)
        return ctx

    r, match, col = find_tracker_row(df, upc_slash, phase, cycle)
    if r is None:
        logger.warning(f"UPC {upc_slash} not found in tracker sheet {sheet_name}.")
        _apply_d2_override(ctx, d2_base)
        return ctx
    if match != "exact":
        logger.warning(f"UPC {upc_slash}: no tracker row for phase {phase} cycle {cycle} in sheet {sheet_name}; "
                       f"values taken from {r.iloc[col['phase']]} {r.iloc[col['cycle']]}.")

    def cell(key: str, before: int = 0) -> Any:
        i = col[key] - before
        return r.iloc[i] if i < len(r) else None

    survey_start = pd.to_datetime(cell("survey_start"), errors="coerce")
    survey_end = pd.to_datetime(cell("survey_end"), errors="coerce")

    defect_standards = {
        d: {"standard": parse_std(cell(d, before=1)) or "CA", "interval_m": parse_interval(cell(d)) or 100}
        for d in ("ravelling", "rutting", "cracking", "roughness")
    }
    defect_standards["pothole"] = defect_standards["cracking"].copy()
    raw_defect_standards = copy.deepcopy(defect_standards)

    pci_val = None
    if pd.notna(cell("pci")):
        pci_str = str(cell("pci")).replace(".", "", 1).replace("-", "", 1).strip()
        if pci_str.isdigit():
            pci_val = float(cell("pci"))

    ctx.update({
        "survey_start_date": survey_start.date() if pd.notnull(survey_start) else None,
        "survey_end_date": survey_end.date() if pd.notnull(survey_end) else None,
        "piu": str(cell("piu")).strip() if pd.notna(cell("piu")) else None,
        "ae_ie": str(cell("ae_ie")).strip() if pd.notna(cell("ae_ie")) else None,
        "contractor": str(cell("contractor")).strip() if pd.notna(cell("contractor")) else None,
        "state": str(cell("state")).strip() if pd.notna(cell("state")) else None,
        "pavement_type": str(cell("pavement_type")).strip() if pd.notna(cell("pavement_type")) else None,
        "pci": pci_val,
        "defect_standards": defect_standards,
        "raw_defect_standards": raw_defect_standards,
    })

    _apply_d2_override(ctx, d2_base)
    logger.info(f"Loaded tracker context for UPC {upc_slash}: Survey {ctx['survey_start_date']} to {ctx['survey_end_date']}")
    return ctx


def _apply_d2_override(ctx: Dict[str, Any], d2_base: str) -> None:
    """Check D2 deliverable directory for filename override."""
    if not d2_base or not path_exists(d2_base):
        return
    d2_files = [f.lower() for f in list_dir(d2_base) if f.endswith(".parquet")]
    if any("as per ca" in fl or "with ca" in fl for fl in d2_files):
        ctx["threshold_label_override"] = "As per CA"
        for dn in ctx["defect_standards"]:
            ctx["defect_standards"][dn]["standard"] = "CA"
    elif any("as per irc" in fl or "with irc" in fl for fl in d2_files):
        ctx["threshold_label_override"] = "As per IRC"
        for dn in ctx["defect_standards"]:
            ctx["defect_standards"][dn]["standard"] = "IRC"


def get_threshold_name(tracker_ctx: Dict[str, Any], defect_name: str) -> Optional[str]:
    override = tracker_ctx.get("threshold_label_override")
    if override:
        return override
    std = tracker_ctx.get("defect_standards", {}).get(defect_name, {}).get("standard")
    if std == "IRC":
        return "As per IRC"
    if std == "CA":
        return "As per CA"
    return "As per CA"


def get_reporting_interval(tracker_ctx: Dict[str, Any], defect_name: str) -> int:
    return tracker_ctx.get("defect_standards", {}).get(defect_name, {}).get("interval_m", 100) or 100


def get_level_standard(level: str) -> str:
    prefs = LEVEL_STANDARDS.get(level, ["CA"])
    return f"As per {prefs[0]}"
