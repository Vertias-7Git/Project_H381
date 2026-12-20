"""Build a multi-station dataset: every scene is one receiver location seen by
up to three real base stations of the same city scene.

Why: task 2 of the project ("multi-station / multi-band cooperative sensing") is
about deciding the environment state of a *link* by fusing the observations of
the surrounding stations.  DeepMIMO city scenes give exactly 3 co-located
receivers per location, so this is a genuine 3-station fusion testbed.

Scene label = the state of the *serving* link (the strongest RSRP), which is the
link the UAV is actually using:
    0 normal        serving link is LoS, no (or weak) interference
    1 obstacle      serving link is NLoS
    2 interference  serving link is LoS + injected co-channel interferer
Other visible links carry their own link-level labels and can be missing
(coverage holes / dropped links), which the attention fusion has to cope with.

Run:  python build_multistation.py --per-class 400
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
from build_dataset import (EIRP_DBM, N0_DBM, N_TAPS, SIGMA_SHADOW_LOS,      # noqa: E402
                           SIGMA_SHADOW_NLOS, geo_block, inject_interference)
from dm_multicity import (ROOT_DEFAULT, build_cir, list_scenarios,          # noqa: E402
                          link_physics, scene_meta)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=ROOT_DEFAULT)
    ap.add_argument("--per-class", type=int, default=400)
    ap.add_argument("--weak-frac", type=float, default=0.25)
    ap.add_argument("--sir-min", type=float, default=-5.0)
    ap.add_argument("--sir-max", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", default=os.path.join(HERE, "data", "multistation_v1.npz"))
    ap.add_argument("--only", default=None)
    args = ap.parse_args()

    import deepmimo as dm
    dm.config.set("scenarios_folder", args.root)
    names = list_scenarios(args.root)
    if args.only:
        want = {s.strip() for s in args.only.split(",")}
        names = [n for n in names if n in want]
    rng = np.random.default_rng(args.seed)

    S = {k: [] for k in ("scalar", "csi_re", "csi_im", "mask", "link_label",
                         "scene_label", "serving", "station_pos",
                         "city_id", "rx_x", "rx_y", "los", "sir_db", "excess_pl")}
    city_names = []
    n_tx_total = 3

    for ci, name in enumerate(names):
        t0 = time.time()
        meta = scene_meta(args.root, name)
        ds = dm.load(name, max_paths=10)

        def arr(x, nd):
            a = np.asarray(x)
            return a[None, ...] if a.ndim == nd - 1 else a
        los_all = arr(ds.los, 2).astype(np.int8)
        pl_all = arr(ds.path_loss, 2).astype(np.float64)
        pw_all = arr(ds.power, 3).astype(np.float64)
        dl_all = arr(ds.delay, 3).astype(np.float64)
        ph_all = arr(ds.phase, 3).astype(np.float64)
        aoa_az = arr(ds.aoa_az, 3).astype(np.float64)
        aoa_el = arr(ds.aoa_el, 3).astype(np.float64)
        aod_az = arr(ds.aod_az, 3).astype(np.float64)
        aod_el = arr(ds.aod_el, 3).astype(np.float64)
        rx_all = arr(ds.rx_pos, 3).astype(np.float64)
        tx_all = np.asarray(ds.tx_pos)
        tx_all = tx_all[None, ...] if tx_all.ndim == 2 else tx_all
        T = los_all.shape[0]

        valid = np.isfinite(pl_all)                      # (T, N)
        vis = valid.sum(axis=0)
        cand = np.where((vis >= 2) & (vis <= T))[0]
        if len(cand) < 10:
            print(f"  [{name}] skipped")
            continue
        # serving station = strongest received power (path loss is dB, add EIRP)
        p_rx = np.where(valid, EIRP_DBM - pl_all, -np.inf)   # (T, N)
        serving = np.argmax(p_rx, axis=0)
        if T < 2:
            print(f"  [{name}] skipped (single station)")
            continue
        serv_los = los_all[serving[cand], cand] == 1
        idx_los = cand[serv_los]
        idx_nlos = cand[~serv_los]
        rng.shuffle(idx_los)
        rng.shuffle(idx_nlos)
        k = int(min(args.per_class, len(idx_los) // 2, len(idx_nlos)))
        if k < 20:
            print(f"  [{name}] skipped (los={len(idx_los)} nlos={len(idx_nlos)})")
            continue
        n_weak = int(round(args.weak_frac * k))
        normal_idx = idx_los[:k]
        intf_idx = idx_los[k:2 * k]
        obs_idx = idx_nlos[:k]
        sel = np.concatenate([normal_idx, obs_idx, intf_idx])
        scene_lab = np.concatenate([np.zeros(len(normal_idx), np.int64),
                                    np.ones(len(obs_idx), np.int64),
                                    np.full(len(intf_idx), 2, np.int64)])
        weak = np.zeros(len(sel), bool)
        weak[:k][k - n_weak:k] = True
        n = len(sel)

        scalar = np.zeros((n, T, 7), np.float32)
        csi_re = np.zeros((n, T, N_TAPS), np.float32)
        csi_im = np.zeros((n, T, N_TAPS), np.float32)
        mask = np.zeros((n, T), bool)
        link_lab = np.zeros((n, T), np.int64)
        station_pos = np.tile(tx_all[:, 0, :], (n, 1, 1)).astype(np.float32)
        sir_arr = np.full((n, T), np.nan)
        excess = np.zeros((n, T), np.float32)

        for t in range(T):
            v = valid[t, sel]
            if not v.any():
                continue
            idx_t = sel[v]
            tx_pos = tx_all[t, 0]
            phys = link_physics(pw_all[t, idx_t], dl_all[t, idx_t],
                                aoa_az[t, idx_t], aoa_el[t, idx_t],
                                aod_az[t, idx_t], aod_el[t, idx_t],
                                los_all[t, idx_t], pl_all[t, idx_t],
                                rx_all[t, idx_t], tx_pos, meta["fc_hz"])
            dwin = float(np.nanmedian(phys["delay_window_ns"])) if len(idx_t) else 50.0
            cr, cim = build_cir(pw_all[t, idx_t], dl_all[t, idx_t], ph_all[t, idx_t],
                                N_TAPS, dwin)
            is_los = los_all[t, idx_t] == 1
            shadow = rng.normal(0.0, np.where(is_los, SIGMA_SHADOW_LOS, SIGMA_SHADOW_NLOS),
                                len(idx_t))
            p_serv = EIRP_DBM - pl_all[t, idx_t] - shadow
            rsrp = p_serv + rng.normal(0, 0.5, len(idx_t))
            snr = p_serv - N0_DBM + rng.normal(0, 0.3, len(idx_t))
            # interference only on the serving link of the scene
            srv = serving[sel][v] == t
            is_int = srv & np.isin(scene_lab[v], [2])
            is_weak = srv & weak[v]
            sir = np.full(len(idx_t), np.nan)
            sir[is_int] = rng.uniform(args.sir_min, args.sir_max, is_int.sum())
            sir[is_weak] = rng.uniform(15.0, 25.0, is_weak.sum())
            has_int = is_int | is_weak
            p_int_lin = np.where(has_int, 10 ** ((p_serv - np.nan_to_num(sir)) / 10), 0.0)
            rssi = 10 * np.log10(10 ** (p_serv / 10) + p_int_lin) + rng.normal(0, 0.3, len(idx_t))
            sinr = p_serv - 10 * np.log10(p_int_lin + 10 ** (N0_DBM / 10)) \
                + rng.normal(0, 0.3, len(idx_t))
            pl_obs = EIRP_DBM - rsrp
            for j in np.where(has_int)[0]:
                cr[j], cim[j] = inject_interference(cr[j], cim[j], float(sir[j]), rng)

            rows = np.where(v)[0]
            scalar[rows, t, 0] = rssi
            scalar[rows, t, 1] = rsrp
            scalar[rows, t, 2] = pl_obs
            scalar[rows, t, 3] = phys["rms_ds_ns"]
            scalar[rows, t, 4] = phys["doppler_rms_hz"]
            scalar[rows, t, 5] = snr
            scalar[rows, t, 6] = sinr
            csi_re[rows, t] = cr
            csi_im[rows, t] = cim
            mask[rows, t] = True
            link_lab[rows, t] = np.where(is_los, 0, 1)
            link_lab[rows[has_int], t] = 2
            excess[rows, t] = pl_obs - phys["fspl"]
            sir_arr[rows, t] = sir

        for kk, vv in (("scalar", scalar), ("csi_re", csi_re), ("csi_im", csi_im),
                       ("mask", mask), ("link_label", link_lab),
                       ("scene_label", scene_lab), ("serving", serving[sel]),
                       ("station_pos", station_pos), ("los", los_all[:, sel].T),
                       ("sir_db", sir_arr), ("excess_pl", excess)):
            S[kk].append(vv)
        S["city_id"].append(np.full(n, ci))
        S["rx_x"].append(rx_all[0, sel, 0])
        S["rx_y"].append(rx_all[0, sel, 1])
        city_names.extend([name] * n)
        print(f"[{ci+1:2d}/{len(names)}] {name:28s} T={T} scenes={n:5d} "
              f"({time.time()-t0:.1f}s)", flush=True)
        del ds

    out = {k: np.concatenate(v, axis=0) for k, v in S.items()}
    out["city_name"] = np.asarray(city_names, dtype=object)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez_compressed(args.out, **out)
    meta = {"n_scenes": int(len(out["scene_label"])),
            "per_class": {str(c): int((out["scene_label"] == c).sum()) for c in range(3)},
            "n_stations": int(out["mask"].shape[1]),
            "visible_links_mean": float(out["mask"].sum(1).mean()),
            "rule": "scene label = state of the serving (strongest-RSRP) link",
            "eirp_dbm": EIRP_DBM, "noise_floor_dbm": N0_DBM}
    with open(args.out.replace(".npz", "_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    print(json.dumps(meta, ensure_ascii=False))


if __name__ == "__main__":
    main()
