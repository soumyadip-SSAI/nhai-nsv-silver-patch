"""master_pothole max_depth_mm / avg_depth_mm / is_defect (same rule as the Old-structure part of master_potholes_is_defect.py)."""
import json
import os
import sys
from datetime import date

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.table_schema import FINAL_TABLE_SCHEMAS, enforce_table_schema
from src.common.constants import POTHOLE_DEPTH_COLUMNS, POTHOLE_IS_DEFECT_RULE
from src.ingestion import d4_loader
from src.ingestion.d1_loader import D1Context
from src.ingestion.d4_loader import load_d4_potholes
from src.processing.pothole import pothole_is_defect, process_potholes


def _run(raw):
    return process_potholes(df_pothole_raw=raw, df_cracking_raw=pd.DataFrame(), d2_base="", image_root="",
                            upc="N_X", zone="C", phase="1", cycle="1", d1_ctx=D1Context(""), tracker_ctx={},
                            run_date=date(2026, 1, 1))


def _raw():
    return pd.DataFrame({
        "Start_Chainage": [100, 200, 300, 400, 500],
        "End_Chainage": [100, 200, 300, 400, 500],
        "Lane": ["L1", "L1", "R1", "R1", "L2"],
        "Area_sq_m": [0.1, 0.099, 0.5, 0.5, None],
        "Max_Depth_mm": [100.0, 150.0, 99.9, None, 200.0],
        "Average_Depth_mm": [60.0, 70.0, 50.0, None, 80.0],
        "Severity": ["High"] * 5,
    })


def test_rule_boundaries():
    assert POTHOLE_IS_DEFECT_RULE == "area_sqm >= 0.1 AND max_depth_mm >= 100"
    assert pothole_is_defect(0.1, 100) == 1            # both at the limit
    assert pothole_is_defect(0.099, 150) == 0          # area below
    assert pothole_is_defect(0.5, 99.9) == 0           # depth below
    assert pothole_is_defect(0.5, None) == 0           # missing depth
    assert pothole_is_defect(None, 200) == 0           # missing area
    assert pothole_is_defect("0.2", "120") == 1        # text values from the sheet
    assert pothole_is_defect(np.nan, 120) == 0


def test_process_potholes_adds_depths_and_is_defect():
    out = _run(_raw())
    assert list(out.columns[-3:]) == POTHOLE_DEPTH_COLUMNS
    assert out["is_defect"].tolist() == [1, 0, 0, 0, 0]
    assert str(out["is_defect"].dtype) == "int32"
    assert out["max_depth_mm"].dtype == float and out["avg_depth_mm"].dtype == float
    assert out["max_depth_mm"].iloc[0] == 100.0 and np.isnan(out["max_depth_mm"].iloc[3])
    assert out["avg_depth_mm"].iloc[2] == 50.0 and np.isnan(out["avg_depth_mm"].iloc[3])

    m = json.loads(out["measures"].iloc[0])
    assert m == {"area_sqm": 0.1, "max_depth_mm": 100.0, "avg_depth_mm": 60.0, "is_defect": 1,
                 "is_defect_rule": {"condition": POTHOLE_IS_DEFECT_RULE, "area_sqm_min": 0.1,
                                    "max_depth_mm_min": 100.0, "logic": "AND"}}
    m3 = json.loads(out["measures"].iloc[3])
    assert m3["max_depth_mm"] is None and m3["avg_depth_mm"] is None and m3["is_defect"] == 0
    assert json.loads(out["nsv"].iloc[0]) == {"area_sqm": 0.1, "max_depth_mm": 100.0, "average_depth_mm": 60.0}


def test_no_depth_columns_in_source_gives_zero():
    raw = _raw().drop(columns=["Max_Depth_mm", "Average_Depth_mm"])
    out = _run(raw)
    assert out["is_defect"].tolist() == [0] * 5
    assert out["max_depth_mm"].isna().all() and out["avg_depth_mm"].isna().all()


def test_no_potholes_keeps_the_columns():
    out = _run(pd.DataFrame())
    assert out.empty and all(c in out.columns for c in POTHOLE_DEPTH_COLUMNS)


def test_schema_keeps_the_columns_at_the_end():
    cols = FINAL_TABLE_SCHEMAS["master_pothole"]
    assert cols[-3:] == POTHOLE_DEPTH_COLUMNS and cols[-4] == "road_condition"
    enforced = enforce_table_schema(_run(_raw()), "master_pothole")
    assert enforced["is_defect"].tolist() == [1, 0, 0, 0, 0]
    assert str(enforced["is_defect"].dtype) == "int32"


def test_odd_lane_spellings_keep_their_depths(tmp_path, monkeypatch):
    """Lane written as 'L-1' / 'Lane R1' / 'LANE_L2' / 'l 2' / empty: the pipeline takes the depths from the same D4 row,
    so every row keeps its avg depth (the patch matched on lane and lost it for these)."""
    d4 = tmp_path / "d4"
    d4.mkdir()
    (d4 / "x_Potholes.parquet").write_text("x")
    sheet = pd.DataFrame({
        "lane_no": ["L-1", "Lane R1", "LANE_L2", " l 2 ", None],
        "from_ch_km": [1, 1, 2, 2, 3], "from_ch_m": [100, 200, 300, 400, 500],
        "area_sq_m": [0.2, 0.05, 0.3, 0.1, 0.4],
        "max_depth_mm": [120.0, 150.0, 99.0, 100.0, 110.0],
        "average_depth_mm": [60.0, 70.0, 50.0, 55.0, 65.0],
        "severity": ["High"] * 5,
    })
    monkeypatch.setattr(d4_loader, "read_parquet_df", lambda path: sheet)
    out = _run(load_d4_potholes(str(d4)))
    assert out["lane"].tolist() == ["L1", "R1", "L2", "L2", "UNKNOWN"]
    assert out["avg_depth_mm"].tolist() == [60.0, 70.0, 50.0, 55.0, 65.0]
    assert out["max_depth_mm"].tolist() == [120.0, 150.0, 99.0, 100.0, 110.0]
    assert out["is_defect"].tolist() == [1, 0, 0, 1, 1]


def test_d4_avg_depth_header_variant(tmp_path, monkeypatch):
    d4 = tmp_path / "d4"
    d4.mkdir()
    (d4 / "x_Potholes.parquet").write_text("x")
    sheet = pd.DataFrame({"lane_no": ["L1"], "chainage": [1500], "area_sq_m": [0.2], "severity": ["High"],
                          "Max Depth (mm)": [120.0], "Avg. Depth (mm)": [80.0]})
    monkeypatch.setattr(d4_loader, "read_parquet_df", lambda path: sheet)
    out = load_d4_potholes(str(d4))
    assert out["Max_Depth_mm"].iloc[0] == 120.0 and out["Average_Depth_mm"].iloc[0] == 80.0
