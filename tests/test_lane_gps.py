"""Lane correction: the data team's algorithm and its use on the four backup files."""
import contextlib
import io
import unittest

import numpy as np
import pandas as pd
import pytest

from src.processing import lane_correction as lc
from src.processing.lane_gps import AUDIT_COLUMNS, audit_csv, correct_lane_gps

LAT0, LON0, R, W = 18.2, 83.2, 6371008.8, 3.5
K = np.cos(np.radians(LAT0))
GPS = ["Start_Lat", "Start_Lon", "End_Lat", "End_Lon"]


def road(lanes=("L1", "L2", "L3", "R1", "R2"), merge=None, length=4000):
    """Backup rows of 10 m on a road heading north-east; merge = (lane, from, to, offset from the centre line in m)."""
    ch, t = np.arange(0, length + 10, 10.0), np.array([np.cos(0.7), np.sin(0.7)])
    n, rows = np.array([-t[1], t[0]]), []
    for ln in lanes:
        off = np.full(len(ch), (1 if ln[0] == "L" else -1) * (int(ln[1:]) - 0.5) * W)
        if merge and merge[0] == ln:
            off[(ch >= merge[1]) & (ch <= merge[2])] = merge[3]
        xy = ch[:, None] * t + off[:, None] * n
        la, lo = LAT0 + np.degrees(xy[:, 1] / R), LON0 + np.degrees(xy[:, 0] / (R * K))
        rows.append(pd.DataFrame({"Lane": ln, "Source_Lane_Folder": ln, "Start_Chainage": ch[:-1], "End_Chainage": ch[1:],
                                  "Start_Lat": la[:-1], "Start_Lon": lo[:-1], "End_Lat": la[1:], "End_Lon": lo[1:], "v": 1.5}))
    return pd.concat(rows, ignore_index=True)


def raw(df, **other):
    return {**{k: df.copy() for k in ("roughness", "rutting", "cracking", "ravelling")}, "pothole": pd.DataFrame(), **other}


def offset(df, lane, end="Start"):
    g = df[df.Lane == lane]
    x, y = np.radians(g[f"{end}_Lon"] - LON0) * R * K, np.radians(g[f"{end}_Lat"] - LAT0) * R
    return pd.Series((-np.sin(0.7) * x + np.cos(0.7) * y).to_numpy(), index=g[f"{end}_Chainage"].to_numpy())


MERGED = ("L2", 1500, 1900, 0.5 * W + 0.6)                      # L2 only 0.6 m from L1


def test_data_team_self_tests():
    with contextlib.redirect_stdout(io.StringIO()):
        res = unittest.TextTestRunner(stream=io.StringIO()).run(unittest.TestLoader().loadTestsFromModule(lc))
    assert res.testsRun == 26 and res.wasSuccessful(), (res.failures, res.errors)


def test_good_road_is_not_touched():
    src = raw(road())
    out, audit = correct_lane_gps(src, "T")
    for k in src:
        pd.testing.assert_frame_equal(out[k], src[k])
    assert set(audit[audit.status == "reference"].lane) == {"L1", "R1"} and (audit.rows_moved == 0).all()


def test_merged_lane_goes_back_in_all_four_files():
    df = road(merge=MERGED)
    src = raw(df)
    out, audit = correct_lane_gps(src, "T")
    for k in ("roughness", "rutting", "cracking", "ravelling"):
        for end in ("Start", "End"):
            assert np.abs(offset(out[k], "L2", end).loc[1500:1900] - 1.5 * W).max() < 0.15, (k, end)
        pd.testing.assert_frame_equal(out[k].drop(columns=GPS), df.drop(columns=GPS))
        far = (df.Lane != "L2") & (df.Lane != "L3") | ~df.Start_Chainage.between(1350, 2050)
        pd.testing.assert_frame_equal(out[k][far], df[far])
        pd.testing.assert_frame_equal(out[k], out["roughness"])
    pd.testing.assert_frame_equal(src["rutting"], df)            # the input is not changed
    r = audit.set_index("lane").loc["L2"]
    assert r.rows == 4 * 400 and r.rows_moved >= 4 * 40 and 2.5 < r.max_shift_m < 3.2 and r.rows_other_track == 0


def test_merge_up_to_the_end_of_the_road():
    """The data team's algorithm never moves the very last point of a lane (3990 here); everything before it is moved."""
    out, _ = correct_lane_gps(raw(road(merge=("L2", 3500, 4000, 0.5 * W + 0.6))), "T")
    assert np.abs(offset(out["rutting"], "L2", "End").loc[3600:3980] - 1.5 * W).max() < 0.15


def test_same_shift_for_a_file_with_missing_lane_and_rows():
    df = road(merge=MERGED)
    part = df[(df.Lane == "L2") & (df.Start_Chainage % 30 == 0)]     # no L1 here, a third of the rows
    out, _ = correct_lane_gps(raw(df, cracking=part), "T")
    pd.testing.assert_frame_equal(out["cracking"], out["roughness"].loc[part.index])


def test_file_with_other_gps_is_left_alone():
    df = road(merge=MERGED)
    good = road()
    good = good[good.Start_Chainage < 3990]                      # fewer rows: not the file the shift comes from
    out, audit = correct_lane_gps(raw(df, ravelling=good), "T")
    pd.testing.assert_frame_equal(out["ravelling"][good.Lane == "L2"], good[good.Lane == "L2"])
    assert audit.set_index("lane").loc["L2", "rows_other_track"] > 30


def test_decreasing_rows_and_nullable_or_text_numbers():
    df = road(merge=("R2", 1500, 1900, -(0.5 * W + 0.6)))
    want = correct_lane_gps(raw(df), "T")[0]["rutting"]
    sw = df.rename(columns={a: a.replace("Start", "End") if "Start" in a else a.replace("End", "Start")
                            for a in ["Start_Chainage", "End_Chainage"] + GPS})
    got = offset(correct_lane_gps(raw(sw), "T")[0]["rutting"], "R2").sort_index()
    assert np.abs(got.loc[1510:1900] + 1.5 * W).max() < 0.15
    for kind in ("Float64", str):
        odd = df.astype({c: kind for c in GPS})
        got = correct_lane_gps(raw(df, rutting=odd), "T")[0]["rutting"]
        assert np.allclose(got[GPS].astype(float), want[GPS])


def test_no_positions():
    df = road()
    df[GPS] = np.nan
    out, audit = correct_lane_gps(raw(df), "T")
    pd.testing.assert_frame_equal(out["rutting"], df)
    assert set(audit.status) == {"excluded"}
    empty, audit = correct_lane_gps({k: pd.DataFrame() for k in ("roughness", "pothole")}, "T")
    assert audit.empty and audit_csv([("", audit)]).decode().strip() == ",".join(["stretch"] + AUDIT_COLUMNS)


@pytest.mark.parametrize("value,on", [(None, True), ("1", True), ("0", False), ("off", False)])
def test_switch(monkeypatch, tmp_path, value, on):
    import argparse
    from config.settings import PipelineSettings
    monkeypatch.delenv("NSV_LANE_CORRECTION", raising=False)
    env = tmp_path / "x.env"
    env.write_text("" if value is None else f"NSV_LANE_CORRECTION={value}\n")
    args = argparse.Namespace(upc="N_1_1_GJ", zone="B", phase="1", cycle="1", data_root=str(tmp_path))
    assert PipelineSettings.from_cli(args, env_file=str(env)).lane_correction is on


def test_inspect_report_shows_the_correction():
    from scripts.inspect_lane_correction import report
    src = raw(road(merge=MERGED))
    out, audit = correct_lane_gps(src, "T")
    text = report(src, out, audit, big=2.0)
    l2 = "\n".join(text[[i for i, x in enumerate(text) if x.startswith("  L2")][0]:])
    assert "after 3.5 / 3.5 / 3.5" in l2 and "changed side of L1: 0" in l2 and "> 2 m at 1" in l2


def hairpins(radius=15, drift=4.0):
    """20 km of hairpin bends, L2 wandering up to drift metres towards and away from L1."""
    import pyproj
    s = np.arange(0, 20001, 1.0)
    k = np.where((s % 600) < np.pi * radius, 1 / radius, 0) * np.where((s // 600) % 2, 1, -1)
    h = np.cumsum(k)
    p = np.cumsum(np.c_[np.cos(h), np.sin(h)], 0) + [700000, 3500000]
    n = np.c_[-np.sin(h), np.cos(h)]
    inv, rows = pyproj.Transformer.from_crs(32643, 4326, always_xy=True), []
    for ln, off in (("L1", np.full(len(s), 1.75)), ("L2", 5.25 + drift * np.sin(s / 450))):
        lo, la = inv.transform(*(p + off[:, None] * n)[::10].T)
        rows.append(pd.DataFrame({"Lane": ln, "Source_Lane_Folder": ln, "Start_Chainage": s[::10], "End_Chainage": s[::10] + 10,
                                  "Start_Lat": la, "Start_Lon": lo, "End_Lat": la, "End_Lon": lo}))
    return pd.concat(rows, ignore_index=True)


def test_tight_bends_are_never_made_worse(monkeypatch):
    import pyproj
    from src.processing import lane_gps
    T = pyproj.Transformer.from_crs(4326, 32643, always_xy=True)
    xy = lambda d, ln: np.column_stack(T.transform(*d.loc[d.Lane == ln, ["Start_Lon", "Start_Lat"]].to_numpy().T))   # noqa: E731
    df = hairpins()
    ref = xy(df, "L1")

    def error(d):
        return np.abs(lane_gps.signed_distance(xy(d, "L2"), ref) - W)

    out, audit = correct_lane_gps(raw(df), "T")
    fixed, moved = out["rutting"], np.hypot(*(xy(out["rutting"], "L2") - xy(df, "L2")).T)
    e0, e1 = error(df), error(fixed)
    assert (e1 <= np.maximum(e0, 0.5) + 0.1).all() and moved.max() < 5.5
    assert (e1[e0 > 1] < 0.5).sum() > 300                        # the merged stretches are still corrected
    assert audit.set_index("lane").loc["L2", "points_refused"] > 0
    monkeypatch.setattr(lane_gps, "_checked", lambda ch, xy, d, ref, want: (d, 0))
    assert (error(correct_lane_gps(raw(df), "T")[0]["rutting"]) > e0 + 2).any()      # what the check is for
