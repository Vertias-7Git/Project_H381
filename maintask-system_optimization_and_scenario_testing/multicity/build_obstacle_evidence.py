"""Task 3c - localise the *physical obstacles* from the ray angles.

Motivation (measured, see results/obstacle_identifiability.json): the building
footprint is **not** identifiable from blockage.  Even with the exact, noise-free
LoS/NLoS flag of every cell from all three stations, the best rule
("blocked to at least one station") reaches F1 0.22 / balanced accuracy 0.20 /
MCC -0.56 - worse than predicting "building everywhere" (F1 0.63).  The reason is
geometric: the base stations are at 6 m and the receivers at 2 m inside a
20 m city, so almost everything is NLoS to almost everything; being in shadow
says nothing about standing on a building.

The obstacle itself is the *interaction point* of the path, and DeepMIMO gives
the departure angle at the BS and the arrival angle at the RX.  For a
single-bounce path the scatterer is where the two rays cross:

    p_bs + s * u(AoD)  =  p_rx - t * v(AoA)

Probe result (tools/probe_interaction.py, Columbus, tx 0): 69.6 % of the
non-LoS paths have a ray crossing with residual < 1 m and 60.1 % of those
crossing points fall inside a building *box*.  That number is nevertheless
**not** evidence that the footprint is recoverable: the boxes are solid from
z = 0, and 70 % of the Columbus map is inside some building footprint, so a
random low-height point already has a ~70 % chance of landing "inside".  Scored
properly against the 2-D footprint the points are mildly enriched in Denver
(0.256 vs 0.203) but *depleted* in San Francisco (0.312 vs 0.304) and Columbus
(0.481 vs 0.698).  The script is kept because it produces the evidence maps that
``run_obstacle_evidence.py`` scores, and because the negative result is worth
recording.

Output: data/obstacle_evidence.npz
    <city>__ip_xy   (N, 2)  float32  crossing point (metres, grid frame)
    <city>__ip_w    (N,)    float32  linear path power weight
    <city>__ip_t    (N,)    int8     station index
    <city>__ip_lin  (N,)    int32    global link index (t * n_rx + rx)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from dm_multicity import ROOT_DEFAULT, list_scenarios                # noqa: E402

MAPS = os.path.join(HERE, "data", "multicity_maps.npz")
OUT = os.path.join(HERE, "data", "obstacle_evidence.npz")


def dir_vec(az_deg, th_deg):
    """DeepMIMO azimuth + polar angle -> unit direction (verified on LoS)."""
    az, th = np.deg2rad(az_deg), np.deg2rad(th_deg)
    return np.stack([np.sin(th) * np.cos(az), np.sin(th) * np.sin(az),
                     np.cos(th)], axis=-1)


def crossings(p1, d1, p2, d2):
    """Closest points between lines (p1 + s d1) and (p2 + t d2).

    ``p1``/``d1``/``p2``/``d2`` broadcast to (..., 3).  Returns the midpoint and
    the residual distance.
    """
    d1 = d1 / np.linalg.norm(d1, axis=-1, keepdims=True)
    d2 = d2 / np.linalg.norm(d2, axis=-1, keepdims=True)
    w = p1 - p2
    a = (d1 * d1).sum(-1); b = (d1 * d2).sum(-1); c = (d2 * d2).sum(-1)
    d = (d1 * w).sum(-1); e = (d2 * w).sum(-1)
    den = a * c - b * b
    den = np.where(np.abs(den) < 1e-9, np.nan, den)
    s = (b * e - c * d) / den
    tt = (a * e - b * d) / den
    q1 = p1 + s[..., None] * d1
    q2 = p2 + tt[..., None] * d2
    return 0.5 * (q1 + q2), np.linalg.norm(q1 - q2, axis=-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=ROOT_DEFAULT)
    ap.add_argument("--maps", default=MAPS)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--residual", type=float, default=5.0,
                    help="max ray-crossing residual (m) to accept a point")
    ap.add_argument("--only", default=None)
    args = ap.parse_args()

    import deepmimo as dm
    dm.config.set("scenarios_folder", args.root)

    meta = json.load(open(args.maps.replace(".npz", "_meta.json"), encoding="utf-8"))
    bbox = {m["city"]: m["bbox"] for m in meta["cities"]}
    names = list_scenarios(args.root)
    if args.only:
        want = {s.strip() for s in args.only.split(",") if s.strip()}
        names = [n for n in names if n in want]

    store, info = {}, []
    for name in names:
        t0 = time.time()
        ds = dm.load(name, max_paths=10)

        def arr(x, nd):
            a = np.asarray(x, dtype=np.float64)
            return a[None, ...] if a.ndim == nd - 1 else a

        los = arr(ds.los, 2)                       # (T, N)
        pwd = arr(ds.power, 3)                     # (T, N, P) dBm
        azd = arr(ds.aod_az, 3); thd = arr(ds.aod_el, 3)
        aza = arr(ds.aoa_az, 3); tha = arr(ds.aoa_el, 3)
        rx = arr(ds.rx_pos, 3)                     # (T, N, 3)
        txs = np.asarray(ds.tx_pos, dtype=np.float64)
        txs = txs[None, ...] if txs.ndim == 2 else txs
        T, N, P = pwd.shape

        xy_all, w_all, t_all, lin_all = [], [], [], []
        for t in range(T):
            p_tx = txs[t].reshape(-1, 3)[0]
            m = np.isfinite(pwd[t]) & (pwd[t] > -200.0)
            if los.ndim == 2:
                m &= ~((los[t] == 1)[:, None] & (np.arange(P)[None, :] == 0))
            u = dir_vec(azd[t], thd[t])            # (N, P, 3)
            v = dir_vec(aza[t], tha[t])
            q, res = crossings(p_tx, u, rx[t][:, None, :], -v)
            keep = m & np.isfinite(res) & (res < args.residual)
            ii, pp = np.nonzero(keep)
            if len(ii) == 0:
                continue
            w = 10.0 ** (pwd[t][ii, pp] / 10.0)    # linear power
            xy_all.append(q[ii, pp, :2].astype(np.float32))
            w_all.append(w.astype(np.float32))
            t_all.append(np.full(len(ii), t, dtype=np.int8))
            lin_all.append((t * N + ii).astype(np.int32))
        if not xy_all:
            print(f"{name:28s} no interaction points", flush=True)
            continue
        xy = np.concatenate(xy_all); w = np.concatenate(w_all)
        tt = np.concatenate(t_all); lin = np.concatenate(lin_all)
        store[f"{name}__ip_xy"] = xy
        store[f"{name}__ip_w"] = w
        store[f"{name}__ip_t"] = tt
        store[f"{name}__ip_lin"] = lin
        lo = np.array(bbox[name][:2]); hi = np.array(bbox[name][2:])
        inside = np.all((xy >= lo) & (xy <= hi), axis=1)
        info.append({"city": name, "n_points": int(len(xy)),
                     "inside_bbox": float(inside.mean()),
                     "per_station": [int((tt == t).sum()) for t in range(T)]})
        print(f"{name:28s} T={T} points={len(xy):7d} "
              f"in-bbox={inside.mean():.2f} ({time.time()-t0:.1f}s)", flush=True)
        del ds

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez_compressed(args.out, **store)
    with open(args.out.replace(".npz", "_meta.json"), "w", encoding="utf-8") as f:
        json.dump({"cities": info, "residual_m": args.residual}, f,
                  ensure_ascii=False, indent=1)
    print("saved:", os.path.abspath(args.out),
          f"({os.path.getsize(args.out)/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
