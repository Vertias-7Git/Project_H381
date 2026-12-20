import os, json, time
import numpy as np
import deepmimo as dm

ROOT = r"I:\deepmimo\deepmimo_scenarios_3p5"
dm.config.set("scenarios_folder", ROOT)

rows = []
for name in sorted(os.listdir(ROOT)):
    if not os.path.isdir(os.path.join(ROOT, name)):
        continue
    t0 = time.time()
    ds = dm.load(name, max_paths=10)
    def arr(x, n):
        a = np.asarray(x)
        return a[None, ...] if a.ndim == n - 1 else a
    los = arr(ds.los, 2).astype(np.int8)          # (T, N)
    pl = arr(ds.path_loss, 2)                     # (T, N)
    pw = arr(ds.power, 3)                         # (T, N, P)
    rx = arr(ds.rx_pos, 3)                        # (T, N, 3)
    tx = np.asarray(ds.tx_pos)
    tx = tx[None, ...] if tx.ndim == 2 else tx    # (T, 1, 3)
    T, N = los.shape
    valid = np.isfinite(pl)
    r = dict(name=name, T=int(T), N=int(N),
             valid_frac=float(valid.mean()),
             los_frac_valid=float(np.mean(los[valid] == 1)),
             los_frac_all=float(np.mean(los == 1)),
             pl_mean=float(np.nanmean(pl)), pl_p05=float(np.nanpercentile(pl, 5)),
             pl_p95=float(np.nanpercentile(pl, 95)),
             pl_los_mean=float(np.nanmean(np.where(los == 1, pl, np.nan))),
             pl_nlos_mean=float(np.nanmean(np.where(los == 0, pl, np.nan))),
             rx_extent_x=float(rx[0, :, 0].max() - rx[0, :, 0].min()),
             rx_extent_y=float(rx[0, :, 1].max() - rx[0, :, 1].min()),
             rx_z=float(np.mean(rx[0, :, 2])),
             tx_pos=[[float(v) for v in p] for p in tx[:, 0, :]],
             npaths_mean=float(np.isfinite(pw).sum(-1).mean()),
             t=time.time() - t0)
    rows.append(r)
    print(f"{name:26s} T={T} N={N} valid={r['valid_frac']:.2f} LOS(all)={r['los_frac_all']:.3f} "
          f"LOS(valid)={r['los_frac_valid']:.3f} PL {r['pl_mean']:.1f} "
          f"[{r['pl_p05']:.1f},{r['pl_p95']:.1f}] LOSpl={r['pl_los_mean']:.1f} NLOSpl={r['pl_nlos_mean']:.1f} "
          f"z={r['rx_z']:.1f} ext={r['rx_extent_x']:.0f}x{r['rx_extent_y']:.0f} "
          f"np={r['npaths_mean']:.1f} ({r['t']:.1f}s)")

json.dump(rows, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "scene_stats.json"), "w"), indent=1)
