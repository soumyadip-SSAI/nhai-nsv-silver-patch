"""compare_surveys.compare_column(): what counts as a difference between two surveys and what does not."""
import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from compare_surveys import compare_column  # noqa: E402


def kinds(ref, new, dt="text"):
    f = compare_column(pd.Series(ref, dtype=object), pd.Series(new, dtype=object), dt)[0]
    return [k for k, _ in f]


@pytest.mark.parametrize("ref, new, dt, want", [
    (["x"], [None], "text", ["EMPTY IN NEW"]), (["x"], [" "], "text", ["EMPTY IN NEW"]), ([None], [1], "integer", ["NEW ONLY"]),
    ([None], [None], "text", []), ([1, 1, 1, 1], [1, None, None, None], "integer", ["FILL"]),
    (["N_01004_01007_PB_P3C1_master_pothole_1"], ["N_04040_01002_DL_P1C2_master_pothole_22"], "text", []),
    (["N_01004_01007_PB_P3C1_master_pothole_1"], ["N_04040_01002_DL_P1_C2_master_pothole_1"], "text", ["FORMAT"]),
    (["N/01004/01007/PB"], ["N_04040_01002_DL"], "text", ["FORMAT"]), (["N/01004/01007/PB"], ["N/04040/01002/DL"], "text", []),
    (["K_L1_10_LHS"], ["K_R2_500_RHS"], "text", []),
    (["https://prod.x/a/1.jpg"], ["https://prod.x/b/2.jpg"], "text", []),
    (["https://prod.x/1.jpg"], ["https://stage.x/1.jpg"], "text", ["FORMAT"]),
    (["Good", "Bad"], ["Bad"], "text", []), (["Good", "Bad"], ["Poor"], "text", ["CATEGORY"]),
    ([{"a": 1}], [{"a": 2}], "jsonb", []), ([{"a": 1, "b": 1}], [{"a": 2}], "jsonb", ["JSON KEYS"]),
    ([5000], [7000], "integer", []), ([5000], [5], "integer", ["SCALE"]), ([0], [0], "numeric", []),
])
def test_compare_column(ref, new, dt, want):
    assert kinds(ref, new, dt) == want
