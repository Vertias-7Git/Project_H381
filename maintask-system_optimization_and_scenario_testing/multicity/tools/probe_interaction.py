"""Probe: can the ray angles localise the physical obstacle of a link?

The obstacle-footprint task failed because "receiving at street level is blocked"
is almost unrelated to "this cell is inside a building footprint"
(see analyze_obstacle_identifiability.py: even perfect blockage gives F1 0.22).
The obstacle itself is the *interaction point* of the path, and DeepMIMO gives
both the departure angle at the BS and the arrival angle at the RX, so for a
single-bounce path the scatterer is where the two rays cross:

    p_bs + s * u(AoD)  =  p_rx - t * v(AoA)

This script checks, on one scene, what fraction of the resulting interaction
points falls inside a real building box, versus the building volume fraction of
the scene.
"""
from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from dm_multicity import C_LIGHT, building_boxes, scene_meta   # noqa: E402

ROOT = r"I:\deepmimo\deepmimo_scenarios_3p5"
NAME = "city_13_columbus_3p5"


def dir_vec(az_deg, th_deg):
    """Unit direction from DeepMIMO azimuth + *polar* angle.

    DeepMIMO's ``*_el`` columns are polar angles measured from the zenith
    (0 = up, 90 = horizon, 180 = down), not elevations: on LoS links
    ``dir_vec(aod_az, aod_el)`` reproduces (rx - tx)/|rx - tx| to 1e-4.
    """
    az, th = np.deg2rad(az_deg), np.deg2rad(th_deg)
    return np.stack([np.sin(th) * np.cos(az), np.sin(th) * np.sin(az),
                     np.cos(th)], axis=-1)


def closest_points(p1, d1, p2, d2):
    """Closest points on two lines (N, 3) + the distance between them."""
    d1 = d1 / np.linalg.norm(d1, axis=-1, keepdims=True)
    d2 = d2 / np.linalg.norm(d2, axis=-1, keepdims=True)
    w = p1 - p2
    a = np.sum(d1 * d1, -1); b = np.sum(d1 * d2, -1); c = np.sum(d2 * d2, -1)
    d = np.sum(d1 * w, -1); e = np.sum(d2 * w, -1)
    den = a * c - b * b
    den = np.where(np.abs(den) < 1e-12, np.nan, den)
    s = (b * e - c * d) / den
    t = (a * e - b * d) / den
    q1 = p1 + s[..., None] * d1
    q2 = p2 + t[..., None] * d2
    return 0.5 * (q1 + q2), np.linalg.norm(q1 - q2, axis=-1)


def main():
    import deepmimo as dm
    dm.config.set("scenarios_folder", ROOT)
    ds = dm.load(NAME, max_paths=10)
    meta = scene_meta(ROOT, NAME)
    boxes = building_boxes(ROOT, NAME)
    print(f"{NAME}: {len(boxes)} building boxes; meta keys {sorted(meta)}")

    los = np.asarray(ds.los)
    if los.ndim == 1:
        los = los[None]
    pw = np.asarray(ds.power)
    if pw.ndim == 2:
        pw = pw[None]
    rz = np.asarray(ds.rx_pos, dtype=np.float64)
    rz = rz[None] if rz.ndim == 2 else rz
    tz = np.asarray(ds.tx_pos, dtype=np.float64)
    tz = tz[None] if tz.ndim == 2 else tz
    aoa = np.asarray(ds.aoa_az, dtype=np.float64)
    if aoa.ndim == 2:
        aoa = aoa[None]
    aoa_el = np.asarray(ds.aoa_el, dtype=np.float64)
    if aoa_el.ndim == 2:
        aoa_el = aoa_el[None]
    aod = np.asarray(ds.aod_az, dtype=np.float64)
    if aod.ndim == 2:
        aod = aod[None]
    aod_el = np.asarray(ds.aod_el, dtype=np.float64)
    if aod_el.ndim == 2:
        aod_el = aod_el[None]

    lo = np.array([boxes[:, 0].min(), boxes[:, 2].min(), boxes[:, 4].min()])
    hi = np.array([boxes[:, 1].max(), boxes[:, 3].max(), boxes[:, 5].max()])
    print("scene bbox:", np.round(lo, 1), np.round(hi, 1))

    def in_box(q):
        return bool(np.any((boxes[:, 0] <= q[0]) & (q[0] <= boxes[:, 1]) &
                           (boxes[:, 2] <= q[1]) & (q[1] <= boxes[:, 3]) &
                           (boxes[:, 4] <= q[2]) & (q[2] <= boxes[:, 5])))

    t = 0
    n_rx = rz.shape[1]
    p_rx = rz[t]
    p_tx = tz[t].reshape(-1, 3)[0]
    mask = np.isfinite(pw[t]) & (pw[t] > -200.0)
    print(f"valid paths for tx {t}: {mask.sum()}")
    pts, dists, inside = [], [], []
    for i in range(n_rx):
        for p in np.flatnonzero(mask[i]):
            if los[t, i] == 1 and p == 0:
                continue                      # skip the direct LoS path
            el = aod_el[t, i, p]; al = aoa_el[t, i, p]
            if not (np.isfinite(el) and np.isfinite(al)):
                continue
            u = dir_vec(aod[t, i, p], el)
            v = dir_vec(aoa[t, i, p], al)
            q, dd = closest_points(p_tx, u, p_rx[i], -v)
            if not np.isfinite(dd):
                continue
            pts.append(q); dists.append(dd)
            inside.append(in_box(q))
    pts = np.asarray(pts); dists = np.asarray(dists); inside = np.asarray(inside)
    print(f"NLoS paths evaluated: {len(pts)}")
    for tol in (1.0, 3.0, 5.0, 10.0):
        k = dists < tol
        if k.sum():
            print(f"  ray-crossing residual < {tol:4.1f} m : {k.sum():6d} paths "
                  f"({k.mean():.1%}), inside a building box: {inside[k].mean():.1%}")
    ok = dists < 3.0
    if ok.sum() == 0:
        return
    P = pts[ok]
    print("\n  height distribution of interaction points (m):",
          np.round(np.percentile(P[:, 2], [5, 25, 50, 75, 95]), 1))
    print("  rx height", np.round(p_rx[:, 2].mean(), 1), " tx height",
          np.round(p_tx[2], 1))
    rng = np.random.default_rng(0)
    # Fair baseline: a *random low-height* point, not a random point in the
    # whole air column.  The building boxes are solid from z = 0, so any point
    # near the ground inside a footprint counts as "inside"; using a uniform
    # sample over z in [0, 60] (the first version of this probe) understates the
    # baseline by ~3x and fabricates a spurious 8x enrichment.
    samp = rng.uniform([lo[0], lo[1], 0.0], [hi[0], hi[1], 3.0], (20000, 3))
    inb = np.array([in_box(q) for q in samp[::20]])
    print(f"  baseline: random low-height point inside a building: {inb.mean():.1%}")
    print(f"  interaction points at the same heights     : {inside[ok].mean():.1%}")


if __name__ == "__main__":
    main()
