"""batch_push.read_surveys: both column orders give the same surveys."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from batch_push import read_surveys


def _read(tmp_path, text):
    f = tmp_path / "s.txt"
    f.write_text(text, encoding="utf-8")
    return [(s["zone"], s["phase"], s["cycle"], s["upc"], s["survey_upc"]) for s in read_surveys(f)]


def test_zone_phase_cycle_upc(tmp_path):
    assert _read(tmp_path, "zone\tphase\tcycle\tupc\n15\tB\t1\t1\tN/01001/06001/GJ\n"
                           "C 1 2 M/04014/07001/MH-RCW N/04014/07001/MH\n") == [
        ("B", "1", "1", "N/01001/06001/GJ", ""), ("C", "1", "2", "M/04014/07001/MH-RCW", "N/04014/07001/MH")]


def test_pipeline_batch_order(tmp_path):
    assert _read(tmp_path, "# columns: UPC ZONE PHASE CYCLE\nN_02001_01009_DL A 1 2\n"
                           "7 N_01003_02001_KA D 2 1\nM_04014_07001_MH-RCW C 1 1\nN_03010_02002_MP C 2 1 STRETCHES\n") == [
        ("A", "1", "2", "N_02001_01009_DL", ""), ("D", "2", "1", "N_01003_02001_KA", ""),
        ("C", "1", "1", "M_04014_07001_MH-RCW", ""), ("C", "2", "1", "N_03010_02002_MP", "")]
