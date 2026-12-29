"""Tracker lookup: columns by header in both layouts, and which row is taken."""
import pandas as pd
import pytest

from src.ingestion.tracker_loader import load_tracker_context, parse_interval

EXTRA = ["Start chainage", "End chainage", "Start Latitude", "Start Longitude", "End Latitude", "End Longitude", "Remarks"]
TAIL = ["Type of pavement", "PCI", "Upload status on Inspection saathi", "Upload status on PMM", "Reporting as per CA/IRC",
        "Ravelling", "Reporting as per CA/IRC2", "Rutting", "Reporting as per CA/IRC", "Cracks", "Reporting as per CA/IRC", "Roughness"]


def _write(path, rows, extra=(), named=True):
    head = [f"x{i}" for i in range(42)]
    for i, h in {2: "Phase", 3: "Cycle", 12: "UPC code as per O&M master", 13: "UPC as per survey conducted",
                 21: "Actual Survey Start Date", 22: "Actual Survey End Date"}.items():
        head[i] = h
    cols = head + list(extra) + TAIL
    data = []
    for ph, cy, upc, alt, start, tail in rows:
        r = [None] * len(cols)
        r[2], r[3], r[12], r[13], r[21], r[22] = f"Phase {ph}", f"Cycle {cy}", upc, alt, start, start
        r[42:42 + len(extra)] = [77.1] * len(extra)
        r[42 + len(extra):] = tail
        data.append(r)
    with pd.ExcelWriter(path) as xl:
        pd.DataFrame([["top"] * len(cols)] + [cols if named else [f"c{i}" for i in range(len(cols))]] + data).to_excel(
            xl, sheet_name="Zone E", index=False, header=False)


T = ["Flexible", 64.14, "Uploaded", "Uploaded", "IRC", 100, "CA", 1000, "CA", 50, "IRC", 200]
D = pd.Timestamp


def _ctx(path, upc, phase="1", cycle="2"):
    return load_tracker_context(str(path), "", "E", phase, cycle, upc)


@pytest.mark.parametrize("extra, named", [((), True), (EXTRA, True), ((), False)])
def test_same_values_in_every_layout(tmp_path, extra, named):
    _write(tmp_path / "t.xlsx", [(1, 2, "N/01/02/UP", None, D("2025-08-16"), T)], extra, named)
    c = _ctx(tmp_path / "t.xlsx", "N/01/02/UP")
    s = c["raw_defect_standards"]
    assert {d: (v["standard"], v["interval_m"]) for d, v in s.items()} == {
        "ravelling": ("IRC", 100), "rutting": ("CA", 1000), "cracking": ("CA", 50), "roughness": ("IRC", 200), "pothole": ("CA", 50)}
    assert (c["pavement_type"], c["pci"], str(c["survey_start_date"])) == ("Flexible", 64.14, "2025-08-16")


def test_which_row(tmp_path):
    _write(tmp_path / "t.xlsx", [
        (1, 1, "N/01/02/UP", None, D("2024-01-01"), T),
        (1, 2, "N/01/02/UP\nN/01/03/UP", None, None, T),                # an umbrella row without a survey
        (1, 2, "N/01/02/UP", None, D("2025-08-16"), T),
        (2, 1, None, "N/05/06/UP", D("2026-07-16"), T),                 # only the UPC the survey was conducted under
        (1, 2, "N/08/09/WB", None, D("2025-01-01"), T),
        (1, 2, "N/08/09/WB-RCW", None, D("2025-10-05"), T)], EXTRA)
    day = lambda *a: str(_ctx(tmp_path / "t.xlsx", *a)["survey_start_date"])
    assert day("N/01/02/UP") == "2025-08-16" and day("N/05/06/UP", "2", "1") == "2026-07-16"
    assert day("N/08/09/WB-RCW") == "2025-10-05" and day("N/08/09/WB") == "2025-01-01"
    assert day("N/01/02/UP", "1", "3") == "2024-01-01"                  # no such cycle: the first dated row of the UPC (warned)
    assert day("N/99/99/UP") == "None"


@pytest.mark.parametrize("v, want", [(100, 100), ("50", 50), (1000.0, 1000), (12.5, None), (2400, None), (None, None), ("CA", None)])
def test_interval(v, want):
    assert parse_interval(v) == want
