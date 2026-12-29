#!/usr/bin/env python3
"""
Read-only: is the lane correction of a survey right? Reads the backup files, runs the same correction as main.py and
compares every lane with its reference lane (L1 / R1) before and after. Nothing is written to S3.

    python3 scripts/inspect_lane_correction.py batches/test_1.txt
    python3 scripts/inspect_lane_correction.py batches/batch_1230_*.txt --big 7 --top 3

Per lane: distance to the reference before / after, rows per size of shift, rows that changed side of the reference,
kinks (two 10 m points in a row more than 20 m apart) before / after, and the stretches with a shift above --big m, with
map links of the worst point.
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

BANDS = [0.001, 2, 4, 7, 15, 1e9]


def to_line(xy, ref):
    """signed distance of points to the polyline ref (+ = left of its direction)"""
    import shapely
    seg = np.stack([ref[:-1], ref[1:]], axis=1)
    tree = shapely.STRtree(shapely.linestrings(seg))
    pts = shapely.points(xy)
    i, d = tree.query_nearest(pts, return_distance=True, all_matches=False)
    j = i[1]
    v, w = seg[j, 1] - seg[j, 0], xy - seg[j, 0]
    return d * np.where(v[:, 0] * w[:, 1] - v[:, 1] * w[:, 0] >= 0, 1, -1)


def report(before, after, audit, big=7.0, top=5):
    """text lines for one survey; before / after = the raw defect frames"""
    import pyproj
    from src.processing.lane_correction import utm_epsg_for_lon
    out, src = [], audit[audit.status != "excluded"].set_index("lane")
    track, T = {}, None
    for ln, name in src["source"].items():
        a, b = before[name], after[name]
        m = (a["Source_Lane_Folder"] == ln).to_numpy()
        num = lambda df, c: pd.to_numeric(df[c], errors="coerce").astype(float).to_numpy()[m]            # noqa: E731
        t = pd.DataFrame({"ch": num(a, "Start_Chainage"), "lat0": num(a, "Start_Lat"), "lon0": num(a, "Start_Lon"),
                          "lat1": num(b, "Start_Lat"), "lon1": num(b, "Start_Lon")})
        t = t[t.lat0.between(6, 38) & t.lon0.between(68, 98)].drop_duplicates("ch").sort_values("ch").dropna()
        T = T or pyproj.Transformer.from_crs(4326, utm_epsg_for_lon(t.lon0.median(), t.lat0.median()), always_xy=True)
        track[ln] = (t.reset_index(drop=True), np.column_stack(T.transform(t.lon0, t.lat0)), np.column_stack(T.transform(t.lon1, t.lat1)))
    for ln, (t, p0, p1) in track.items():
        ref = next((r for r in src.index[src.status == "reference"] if r[0] == ln[0]), None)
        if ref is None or ref == ln:
            continue
        want = (int(ln[1:]) - int(ref[1:])) * 3.5
        d0, d1 = to_line(p0, track[ref][1]), to_line(p1, track[ref][1])
        shift = np.hypot(*(p1 - p0).T)
        mv = shift >= BANDS[0]
        q = lambda d: " / ".join(f"{x:.1f}" for x in np.percentile(np.abs(d), [5, 50, 95]))             # noqa: E731
        kink = lambda p: int((np.hypot(*np.diff(p, axis=0).T)[np.diff(t.ch) <= 11] > 20).sum())        # noqa: E731
        side = int((mv & (d0 * d1 < 0) & (np.abs(d0) > 1)).sum())
        out.append(f"  {ln} ({len(t)} points, {t.ch.min():.0f}-{t.ch.max():.0f}): moved {mv.sum()} ({mv.mean():.0%})")
        out.append(f"     distance to {ref} in m, 5% / middle / 95%:  before {q(d0)}   after {q(d1)}   (should be about {want:.1f})")
        if mv.any():
            ok = np.abs(np.abs(d1[mv]) - want) <= 1.0
            n = np.histogram(shift[mv], BANDS)[0]
            out.append(f"     moved points now within 1 m of the right distance: {ok.mean():.0%}")
            out.append(f"     shift: up to 2 m {n[0]}, 2-4 m {n[1]}, 4-7 m {n[2]}, 7-15 m {n[3]}, above 15 m {n[4]}")
        out.append(f"     changed side of {ref}: {side}   kinks: before {kink(p0)}, after {kink(p1)}")
        i = np.flatnonzero(shift > big)
        runs = np.split(i, np.flatnonzero(np.diff(i) > 3) + 1) if len(i) else []
        for r in sorted(runs, key=lambda r: -shift[r].max())[:top]:
            k = r[np.argmax(shift[r])]
            x = t.iloc[k]
            out.append(f"     > {big:g} m at {t.ch[r[0]]:.0f}-{t.ch[r[-1]]:.0f} ({len(r)} points), most {shift[k]:.1f} m at {x.ch:.0f}: "
                       f"distance to {ref} {d0[k]:.1f} -> {d1[k]:.1f}")
            out.append(f"        before https://maps.google.com/?q={x.lat0:.6f},{x.lon0:.6f}   after https://maps.google.com/?q={x.lat1:.6f},{x.lon1:.6f}")
        if len(runs) > top:
            out.append(f"     ... and {len(runs) - top} more stretches above {big:g} m")
    return out


def one(args):
    line, env_file, data_root, big, top = args
    try:
        import contextlib
        import io
        import logging
        from config.settings import PipelineSettings
        from main import parse_batch_entry
        from src.ingestion.bronze_loader import load_all_raw_defects
        from src.processing.lane_gps import correct_lane_gps
        logging.disable(logging.WARNING)
        upc, z, p, c = parse_batch_entry(line, None)
        with contextlib.redirect_stdout(io.StringIO()):
            s = PipelineSettings.from_cli(argparse.Namespace(upc=upc, zone=z, phase=p, cycle=c, data_root=data_root), env_file=env_file)
            raw = load_all_raw_defects(s.backup_base_dir, "", {})
            fixed, audit = correct_lane_gps(raw, upc)
        if audit.empty:
            return line, ["  no lane positions in the backup files"]
        return line, report(raw, fixed, audit, big, top)
    except Exception as e:
        return line, [f"  ERROR {type(e).__name__}: {e}"]


def main():
    ap = argparse.ArgumentParser(description="Lane correction before / after (read only)")
    ap.add_argument("batch_files", nargs="+")
    ap.add_argument("--big", type=float, default=7.0, help="list stretches with a shift above this (m)")
    ap.add_argument("--top", type=int, default=5, help="stretches listed per lane")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--env-file", default=".env")
    ap.add_argument("--data-root", default=None)
    a = ap.parse_args()
    lines = [x.strip() for f in a.batch_files for x in open(f, encoding="utf-8") if x.strip() and not x.startswith("#")]
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for line, text in ex.map(one, [(x, a.env_file, a.data_root, a.big, a.top) for x in lines]):
            print("\n".join([f"\n{line}"] + text), flush=True)


if __name__ == "__main__":
    main()
