"""Build ground-truth 2-D radio/obstacle maps from the 21 DeepMIMO city scenes.

For the spatial situation reconstruction task (task 3) we need, per city:

  pl_map    (T, G, G)  path-loss map from each base station (dB)
  los_map   (T, G, G)  ray-tracing LoS indicator, rasterised (1 = direct path)
  cov_map   (T, G, G)  cell coverage (how many UE grid points fell in the cell)
  bldg_map  (G, G)     building occupancy (ground truth obstacle footprint)
  tx_pos    (T, 3)     base-station coordinates used for the map

The UE grid of every city scenario is a dense street-level sampling of the
bounding box (tens of thousands of points), so rasterising it gives a genuine
ray-traced radio map rather than a synthetic one.

Run:  python build_maps.py [--grid 128]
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
from dm_multicity import ROOT_DEFAULT, building_boxes, list_scenarios


def rasterise(xy, values, lo, hi, grid):
    """Average `values` (n,) or (n,C) onto a grid x grid raster."""
    v = np.asarray(values, dtype=np.float64)
    single = v.ndim == 1
    if single:
        v = v[:, None]
    c = np.clip(((xy - lo) / (hi - lo) * grid).astype(int), 0, grid - 1)
    flat = c[:, 1] * grid + c[:, 0]
    n_cells = grid * grid
    s = np.zeros((n_cells, v.shape[1]))
    n = np.zeros(n_cells)
    np.add.at(s, flat, v)
    np.add.at(n, flat, 1.0)
    out = np.full((n_cells, v.shape[1]), np.nan)
    m = n > 0
    out[m] = s[m] / n[m, None]
    cov = n.reshape(grid, grid)
    out = out.reshape(grid, grid, v.shape[1])
    return (out[..., 0] if single else out), cov


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=ROOT_DEFAULT)
    ap.add_argument("--grid", type=int, default=128)
    ap.add_argument("--out", default=os.path.join(HERE, "data", "multicity_maps.npz"))
    ap.add_argument("--max-points", type=int, default=120000)
    args = ap.parse_args()

    import deepmimo as dm
    dm.config.set("scenarios_folder", args.root)

    names = list_scenarios(args.root)
    G = args.grid
    store = {}
    meta = []
    for name in names:
        t0 = time.time()
        ds = dm.load(name, max_paths=10)

        def arr(x, nd):
            a = np.asarray(x)
            return a[None, ...] if a.ndim == nd - 1 else a
        los = arr(ds.los, 2).astype(np.float32)
        pl = arr(ds.path_loss, 2).astype(np.float32)
        rx = arr(ds.rx_pos, 3).astype(np.float64)
        tx = np.asarray(ds.tx_pos)
        tx = tx[None, ...] if tx.ndim == 2 else tx
        T, N = los.shape
        valid_any = np.isfinite(pl).any(axis=0)
        idx_pts = np.where(valid_any)[0]
        if len(idx_pts) > args.max_points:
            step = len(idx_pts) // args.max_points + 1
            idx_pts = idx_pts[::step]
        xy_all = rx[0, idx_pts, :2]
        lo = xy_all.min(axis=0)
        hi = xy_all.max(axis=0)
        pad = 0.02 * (hi - lo)
        lo, hi = lo - pad, hi + pad

        pl_maps = np.full((T, G, G), np.nan, dtype=np.float32)
        los_maps = np.full((T, G, G), np.nan, dtype=np.float32)
        cov_maps = np.zeros((T, G, G), dtype=np.float32)
        for t in range(T):
            m = np.isfinite(pl[t, idx_pts])
            if m.sum() == 0:
                continue
            pm, cm = rasterise(xy_all[m], pl[t, idx_pts][m], lo, hi, G)
            lm, _ = rasterise(xy_all[m], los[t, idx_pts][m], lo, hi, G)
            pl_maps[t] = pm
            los_maps[t] = lm
            cov_maps[t] = cm.astype(np.float32)
        cov = cov_maps.max(axis=0)

        boxes = building_boxes(args.root, name)
        # rasterise building occupancy at 2 m height (the UE grid height)
        xs = lo[0] + (np.arange(G) + 0.5) * (hi[0] - lo[0]) / G
        ys = lo[1] + (np.arange(G) + 0.5) * (hi[1] - lo[1]) / G
        xx, yy = np.meshgrid(xs, ys)
        bldg = np.zeros((G, G), dtype=np.float32)
        for b in boxes:
            if b[5] < 2.0:            # building shorter than the UE height
                continue
            inside = ((xx >= b[0]) & (xx <= b[1]) & (yy >= b[2]) & (yy <= b[3]))
            bldg[inside] = 1.0

        key = name
        store[f"{key}__pl"] = pl_maps
        store[f"{key}__los"] = los_maps
        store[f"{key}__cov"] = cov_maps
        store[f"{key}__bldg"] = bldg
        store[f"{key}__tx"] = tx[:, 0, :].astype(np.float32)
        store[f"{key}__bbox"] = np.stack([lo, hi]).astype(np.float32)
        meta.append({"city": name, "n_tx": int(T), "grid": G,
                     "bbox": [float(v) for v in np.concatenate([lo, hi])],
                     "cov_mean": float((cov > 0).mean()),
                     "obs_frac": float(np.nanmean(np.where(np.isfinite(pl_maps), (los_maps < 0.5).astype(float), np.nan))),
                     "bldg_frac": float(bldg.mean()),
                     "sec": round(time.time() - t0, 1)})
        print(f"{name:28s} T={T} G={G} cov={(cov>0).mean():.2f} "
              f"obs={meta[-1]['obs_frac']:.2f} bldg={bldg.mean():.2f} ({time.time()-t0:.1f}s)")
        del ds

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez_compressed(args.out, **store)
    with open(args.out.replace(".npz", "_meta.json"), "w", encoding="utf-8") as f:
        json.dump({"cities": meta, "grid": G}, f, ensure_ascii=False, indent=1)
    print("saved:", os.path.abspath(args.out), f"({os.path.getsize(args.out)/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
