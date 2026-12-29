"""
Lane correction: lat / long of lanes that have merged onto a neighbouring lane, fixed before any table is built.

The algorithm is the data team's (src/processing/lane_correction.py, unchanged): L1 / R1 (else the lowest lane of the side) is the
reference and never moves; another lane is moved sideways only where it comes closer than 3.0 m (3.5 m lane width - 0.5 m)
to an adjacent lane of its side, back to (lane number - reference number) x 3.5 m from the reference, blended over 30 m.

On tight bends the algorithm can throw a point many metres off (it looks the reference up by chainage, and the chainages of
two lanes drift apart). So every shifted point is measured against the real reference line, and a shift that does not bring
the lane nearer to its right distance and side, or that slides it along the road, is refused: the point stays as delivered
and the shift fades out over 30 m around it.

Here the positions come from four backup files per lane (roughness, rutting, cracking, ravelling). The shift is computed
once per lane, from the file with the most positions, and applied by chainage to all four, so every table keeps the same
position for the same 10 m. A row of another file that is not on that track (> 2 m away) keeps its own position.
Potholes with their own position in D4 are not moved; those that take it from the backup get the corrected one.
"""
import contextlib
import io
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.common.logger import get_logger

logger = get_logger("dlm_pipeline")

SOURCES = ("roughness", "rutting", "cracking", "ravelling")
PARAMS = dict(W=3.5, T=0.5, gap=1000.0, min_part=30.0, min_valid=0.5, blend_m=30.0, win=3)    # win: 3 points of 10 m
MIN_MOVE_M = 0.001            # a smaller shift keeps the original value exactly
SAME_TRACK_M = 2.0
TOLERANCE_M = 0.5             # a shifted point this close to its right distance is always fine
OVERSHOOT_M = 1.0             # a shift may not end this far beyond the right distance
ALONG_M = 1.0                 # a shift may be this much longer than the change in distance to the reference
AUDIT_COLUMNS = ["lane", "status", "reason", "source", "valid_coords", "merged_km", "max_shift_m",
                 "points_refused", "rows", "rows_moved", "rows_other_track"]


def _num(df: pd.DataFrame, col: str) -> np.ndarray:
    if col not in df.columns:
        return np.full(len(df), np.nan)
    return pd.to_numeric(df[col], errors="coerce").astype(float).to_numpy()


def _lanes(df: pd.DataFrame) -> pd.Series:
    col = "Source_Lane_Folder" if "Source_Lane_Folder" in df.columns else "Lane"
    return df[col].astype("object").map(lambda v: str(v).strip().upper()) if col in df.columns else pd.Series("", index=df.index)


def _track_points(raw: Dict[str, pd.DataFrame], known: List[str]) -> Tuple[Dict[str, list], Dict[str, str]]:
    """{lane: [(chainage, lon, lat)]} of the file with the most positions for that lane, and which file that is."""
    points, source = {}, {}
    for name in SOURCES:
        df = raw.get(name)
        if df is None or df.empty:
            continue
        lanes = _lanes(df)
        ch, lon, lat = _num(df, "Start_Chainage"), _num(df, "Start_Lon"), _num(df, "Start_Lat")
        has = np.isfinite(ch) & np.isfinite(lon) & np.isfinite(lat)
        for ln in sorted(set(lanes) & set(known)):
            m = (lanes == ln).to_numpy()
            n = len(np.unique(ch[m & has]))
            if ln not in points or n > points[ln][0]:
                points[ln] = (n, list(zip(ch[m], lon[m], lat[m])))
                source[ln] = name
    return {ln: p for ln, (_, p) in points.items()}, source


def signed_distance(xy: np.ndarray, line: np.ndarray) -> np.ndarray:
    """Distance (m) of every point to the polyline, + on the left of its direction, - on the right."""
    import shapely
    seg = np.stack([line[:-1], line[1:]], axis=1)
    (_, j), d = shapely.STRtree(shapely.linestrings(seg)).query_nearest(shapely.points(xy), return_distance=True, all_matches=False)
    v, w = seg[j, 1] - seg[j, 0], xy - seg[j, 0]
    return d * np.where(v[:, 0] * w[:, 1] - v[:, 1] * w[:, 0] >= 0, 1.0, -1.0)


def _checked(ch: np.ndarray, xy: np.ndarray, d: np.ndarray, ref: np.ndarray, want: float) -> Tuple[np.ndarray, int]:
    """(shift without its wrong points, number of points refused)"""
    size = np.hypot(d[:, 0], d[:, 1])
    before, after = signed_distance(xy, ref), signed_distance(xy + d, ref)
    side = np.sign(np.median(before)) or 1.0
    off0, off1 = np.abs(side * before - want), np.abs(side * after - want)
    past = side * after > np.maximum(want, side * before) + OVERSHOOT_M
    bad = (size >= MIN_MOVE_M) & (((off1 > TOLERANCE_M) & (off1 >= off0)) | past | (size > np.abs(after - before) + ALONG_M))
    if not bad.any():
        return d, 0
    at = np.flatnonzero(bad)
    k = np.searchsorted(at, np.arange(len(ch)))
    lo, hi = at[np.clip(k - 1, 0, len(at) - 1)], at[np.clip(k, 0, len(at) - 1)]
    fade = np.clip(np.minimum(np.abs(ch - ch[lo]), np.abs(ch - ch[hi])) / PARAMS["blend_m"], 0.0, 1.0)
    fade[bad] = 0.0
    return d * fade[:, None], int(bad.sum())


def correct_lane_gps(raw: Dict[str, pd.DataFrame], upc: str) -> Tuple[Dict[str, pd.DataFrame], pd.DataFrame]:
    """(raw with corrected Start / End lat-long, audit with one row per lane). The input frames are not changed."""
    import pyproj
    import shapely
    from src.processing import lane_correction as lc

    points, source = _track_points(raw, [ln for side in lc.CARR for ln in side])
    if not points:
        return raw, pd.DataFrame(columns=AUDIT_COLUMNS)
    log, rows = io.StringIO(), []
    with contextlib.redirect_stdout(log):
        res = lc.correct_project(upc, points, PARAMS["W"], PARAMS["T"], PARAMS["gap"], PARAMS["min_part"],
                                 PARAMS["min_valid"], PARAMS["blend_m"], PARAMS["win"], audit_rows=rows)
    logger.debug("Lane correction details:\n%s", log.getvalue().rstrip())
    audit = {a["lane"]: {**{c: a.get(c) for c in AUDIT_COLUMNS}, "source": source[a["lane"]], "rows": 0, "rows_moved": 0,
                         "rows_other_track": 0, "points_refused": 0} for a in rows}
    out = dict(raw)
    if res:
        fwd = pyproj.Transformer.from_crs(4326, res["epsg"], always_xy=True)
        inv = pyproj.Transformer.from_crs(res["epsg"], 4326, always_xy=True)
        shifts, ref_of = {}, {ln[0]: ln for ln, v in res["is_ref"].items() if v}
        for ln, corr in res["corr"].items():
            if res["is_ref"].get(ln):
                audit[ln]["status"] = "reference"
                continue
            order = np.argsort(res["chain"][ln], kind="stable")
            ch, xy, d = res["chain"][ln][order], res["xy0"][ln][order], (corr - res["xy0"][ln])[order]
            ref = ref_of[ln[0]]
            ref_xy = res["xy0"][ref][np.argsort(res["chain"][ref], kind="stable")]
            d, audit[ln]["points_refused"] = _checked(ch, xy, d, ref_xy, (int(ln[1:]) - int(ref[1:])) * PARAMS["W"])
            audit[ln]["max_shift_m"] = round(float(np.hypot(d[:, 0], d[:, 1]).max()), 3)
            if np.hypot(d[:, 0], d[:, 1]).max() >= MIN_MOVE_M:
                shifts[ln] = (ch, d, res["spans"][ln], shapely.STRtree(shapely.linestrings(np.stack([xy[:-1], xy[1:]], axis=1))))
        for name in SOURCES:
            df = raw.get(name)
            if df is None or df.empty:
                continue
            lanes = _lanes(df)
            for ln in audit:
                audit[ln]["rows"] += int((lanes == ln).sum())
            if shifts:
                out[name] = _apply(df, lanes, shifts, fwd, inv, audit)
    return out, pd.DataFrame(list(audit.values()), columns=AUDIT_COLUMNS)


def _apply(df, lanes, shifts, fwd, inv, audit) -> pd.DataFrame:
    import shapely
    start = _num(df, "Start_Chainage")
    new, moved = {}, np.zeros(len(df), bool)
    for ch_col, lat_col, lon_col in (("Start_Chainage", "Start_Lat", "Start_Lon"), ("End_Chainage", "End_Lat", "End_Lon")):
        if lat_col not in df.columns or lon_col not in df.columns:
            continue
        ch, lat, lon = _num(df, ch_col), _num(df, lat_col).copy(), _num(df, lon_col).copy()
        usable = np.isfinite(start) & np.isfinite(ch) & np.isfinite(lat) & np.isfinite(lon)
        for ln, (tch, d, spans, tree) in shifts.items():
            of_lane = usable & (lanes == ln).to_numpy()
            for a, b in spans:                       # parts of the lane; a row belongs to the part its start lies in
                i = np.flatnonzero(of_lane & (start >= min(a, b)) & (start <= max(a, b)))
                if not len(i):
                    continue
                c = np.clip(ch[i], min(a, b), max(a, b))        # the end of the last row of a part moves with that part
                sx, sy = np.interp(c, tch, d[:, 0]), np.interp(c, tch, d[:, 1])
                go = np.hypot(sx, sy) >= MIN_MOVE_M
                i, sx, sy = i[go], sx[go], sy[go]
                if not len(i):
                    continue
                x, y = (np.asarray(v, float) for v in fwd.transform(lon[i], lat[i]))
                on = np.zeros(len(i), bool)
                near = tree.query(shapely.points(x, y), predicate="dwithin", distance=SAME_TRACK_M)[0]
                on[near] = True
                if ch_col == "Start_Chainage":
                    audit[ln]["rows_other_track"] += int((~on).sum())
                    audit[ln]["rows_moved"] += int(on.sum())
                lon[i[on]], lat[i[on]] = inv.transform((x + sx)[on], (y + sy)[on])
                moved[i[on]] = True
        new[lat_col], new[lon_col] = lat, lon
    return df.assign(**new) if moved.any() else df


def log_audit(audit: Optional[pd.DataFrame]) -> None:
    """One line per lane in the run log."""
    if audit is None or audit.empty:
        logger.warning("Lane correction: no lane positions in the backup files - nothing to correct")
        return
    for r in audit.to_dict("records"):
        if r["status"] == "reference":
            logger.info("Lane correction: %s is the reference, not moved", r["lane"])
        elif r["status"] == "excluded":
            logger.warning("Lane correction: %s not checked (%s)", r["lane"], r["reason"])
        elif not r["rows_moved"]:
            logger.info("Lane correction: %s is fine, nothing moved", r["lane"])
        else:
            logger.info("Lane correction: %s CORRECTED - merged %.2f km, %d of %d rows moved, at most %.1f m", r["lane"],
                        r["merged_km"] or 0, r["rows_moved"], r["rows"], r["max_shift_m"] or 0)
        if r["points_refused"]:
            logger.info("Lane correction: %s kept as delivered at %d point(s) where the shift would have been wrong (tight bends)",
                        r["lane"], r["points_refused"])
        if r["rows_other_track"]:
            logger.warning("Lane correction: %s has %d row(s) in the merged part whose position is more than %.0f m from the %s "
                           "track - left as delivered", r["lane"], r["rows_other_track"], SAME_TRACK_M, r["source"])


def audit_csv(audits: List[Tuple[Any, pd.DataFrame]]) -> bytes:
    """dlm_logs/lane_correction.csv; audits = [(stretch label or '', audit)]."""
    frames = [a.assign(stretch=s) for s, a in audits if a is not None and not a.empty]
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=AUDIT_COLUMNS + ["stretch"])
    return df[["stretch"] + AUDIT_COLUMNS].to_csv(index=False).encode("utf-8")
