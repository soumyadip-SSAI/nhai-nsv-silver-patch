"""check_push.same(): equal after the column type's own rounding, different otherwise."""
import os
import sys
from datetime import date, datetime, timezone
from decimal import Decimal

import pytest
from psycopg2.extras import Json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from check_push import same  # noqa: E402


def col(data_type, scale=None):
    return {"data_type": data_type, "numeric_scale": scale}


@pytest.mark.parametrize("want, got, c, ok", [
    (None, None, col("text"), True), (None, "", col("text"), False), ("x", None, col("text"), False),
    (1.23456, Decimal("1.23"), col("numeric", 2), True), (1.23456, Decimal("1.24"), col("numeric", 2), False),
    (1.005, Decimal("1.01"), col("numeric", 2), True), (0.1, Decimal("0.1"), col("numeric"), True),
    (23.0123456, 23.012346, col("real"), True), (23.0123456, 23.0124, col("real"), False),
    (23.0123456, 23.0123457, col("double precision"), False), (5, 5, col("integer"), True), (0.0, 0.0, col("numeric", 2), True),
    (True, False, col("boolean"), False), ("L1", "L1   ", col("character"), True), ("L1", "L2", col("text"), False),
    (Json({"a": 1, "b": [1.5, None]}), {"b": [1.5, None], "a": 1.0}, col("jsonb"), True),
    (Json({"a": 1}), {"a": 2}, col("jsonb"), False), (Json({"a": 1}), {}, col("jsonb"), False),
    (["NSV"], ["NSV"], col("ARRAY"), True), (["NSV"], ["DAMS"], col("ARRAY"), False),
    (date(2026, 1, 10), date(2026, 1, 10), col("date"), True), (date(2026, 1, 10), date(2026, 1, 11), col("date"), False),
    (datetime(2026, 1, 10, 5), datetime(2026, 1, 10, 5, tzinfo=timezone.utc), col("timestamp with time zone"), True),
    (datetime(2026, 1, 10, 5), datetime(2026, 1, 10, 6), col("timestamp without time zone"), False),
])
def test_same(want, got, c, ok):
    assert same(want, got, c) is ok
