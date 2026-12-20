"""Build a 21-city DeepMIMO link-level dataset for the low-altitude perception tasks.

Classes
-------
normal       (0): LoS link, no (or only weak) co-channel interference
obstacle     (1): NLoS link (no direct path in the ray tracing)
interference (2): link + injected co-channel interferer parameterised by SIR

Measurement model (applied on top of the deterministic ray tracing so that the
reported primitives are *observations*, not simulation constants):

* shadow fading        X ~ N(0, sigma), sigma = 3.0 dB (LoS) / 4.3 dB (NLoS)
* receiver noise       N(0, 0.5 dB) on RSRP, N(0, 0.3 dB) on RSSI/SNR
* interferer           co-channel BS, SIR ~ U(sir_min, sir_max) dB, 1-3 taps
* weak interference    SIR ~ U(15, 25) dB, kept inside the *normal* class as a
                       hard negative (it must not be flagged as a risk)

All primitives stay mutually consistent:
    path_loss = EIRP - RSRP,   SNR  = RSRP - N0
    RSSI = 10log10(10^(RSRP/10) + 10^(P_int/10))
    SINR = RSRP - 10log10(10^(P_int/10) + 10^(N0/10))

Outputs
-------
data/multicity_v1.npz        per-link primitives, physics descriptors, 16-tap CIR
data/multicity_v1_meta.json  provenance / label rules / per-city statistics

Run:  python build_dataset.py --per-class 600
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
from dm_multicity import (ROOT_DEFAULT, building_boxes, building_occlusion,
                          build_cir, list_scenarios, link_physics, scene_meta)

# --- link budget (3.5 GHz, 100 MHz) -----------------------------------------
EIRP_DBM = 38.0                                   # 23 dBm + 15 dBi
N0_DBM = -174.0 + 10 * np.log10(100e6) + 7.0      # -87 dBm
N_TAPS = 16
GEO_BLOCK_GRID = 6                                # spatial blocks per city
SIGMA_SHADOW_LOS = 3.0
SIGMA_SHADOW_NLOS = 4.3

HARD_LABELS = {0: "clean", 1: "shallow_obstacle", 2: "deep_obstacle",
               3: "strong_interference", 4: "weak_interference"}


def inject_interference(cir_re, cir_im, sir_db, rng):
    """Add a co-channel interferer (1-3 taps) to a unit-energy CIR."""
    z = cir_re.astype(np.float64) + 1j * cir_im.astype(np.float64)
    rel_amp = 10.0 ** (-sir_db / 20.0)
    n_hits = int(rng.integers(1, 4))
    hit = rng.choice(len(z), size=n_hits, replace=False)
    z[hit] += rel_amp * np.exp(1j * rng.uniform(0, 2 * np.pi, size=n_hits))
    e = np.sqrt((np.abs(z) ** 2).sum())
    if e > 0:
        z = z / e
    return z.real.astype(np.float32), z.imag.astype(np.float32)


def geo_block(pos_xy: np.ndarray, n: int = GEO_BLOCK_GRID) -> np.ndarray:
    lo = pos_xy.min(axis=0)
    hi = pos_xy.max(axis=0)
    span = np.maximum(hi - lo, 1e-6)
    c = np.clip(((pos_xy - lo) / span * n).astype(int), 0, n - 1)
    return (c[:, 1] * n + c[:, 0]).astype(np.int64)


REC_KEYS = (
    "rssi", "rsrp", "path_loss", "delay_spread", "doppler", "snr", "sinr",
    "csi_re", "csi_im", "label", "hard_type", "city_id", "tx_id",
    "rx_x", "rx_y", "rx_z", "tx_x", "tx_y", "tx_z", "dist3d", "d2d",
    "geo_block", "los", "sir_db", "eirp_dbm", "noise_dbm",
    "fspl", "excess_pl", "losp_delay_ns", "delay_window_ns",
    "excess_delay_ns", "mean_excess_delay_ns", "peak_excess_delay_ns",
    "k_factor_db", "n_sig_paths", "n_paths", "asa_rad", "esa_rad",
    "asd_rad", "esd_rad", "doppler_mean_hz", "doppler_rms_hz",
    "occ_frac", "occ_crossings", "occ_first_frac",
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=ROOT_DEFAULT)
    ap.add_argument("--per-class", type=int, default=600)
    ap.add_argument("--out", default=os.path.join(HERE, "data", "multicity_v1.npz"))
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--sir-min", type=float, default=-5.0)
    ap.add_argument("--sir-max", type=float, default=10.0)
    ap.add_argument("--weak-frac", type=float, default=0.25,
                    help="fraction of the normal class carrying weak interference")
    ap.add_argument("--intf-nlos-frac", type=float, default=0.0)
    ap.add_argument("--shallow-db", type=float, default=15.0,
                    help="excess path loss below which an NLoS link is 'shallow'")
    ap.add_argument("--only", default=None)
    args = ap.parse_args()

    import deepmimo as dm
    dm.config.set("scenarios_folder", args.root)

    names = list_scenarios(args.root)
    if args.only:
        want = [s.strip() for s in args.only.split(",") if s.strip()]
        names = [n for n in names if n in want]
    rng = np.random.default_rng(args.seed)
    rec = {k: [] for k in REC_KEYS}
    city_names = []

    for ci, name in enumerate(names):
        t0 = time.time()
        meta = scene_meta(args.root, name)
        ds = dm.load(name, max_paths=10)
        boxes = building_boxes(args.root, name)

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

        n_tx, _ = los_all.shape
        n_added = 0
        n_per = args.per_class
        n_weak = int(round(args.weak_frac * n_per))
        n_intf_nlos = int(round(args.intf_nlos_frac * n_per))

        for t in range(n_tx):
            valid = np.isfinite(pl_all[t])
            if valid.sum() == 0:
                continue
            idx_los = np.where(valid & (los_all[t] == 1))[0]
            idx_nlos = np.where(valid & (los_all[t] == 0))[0]
            rng.shuffle(idx_los)
            rng.shuffle(idx_nlos)
            k = int(min(n_per, len(idx_los) // 2, len(idx_nlos) + n_intf_nlos))
            if k < 20:
                print(f"  [{name} tx{t}] skipped (los={len(idx_los)} nlos={len(idx_nlos)})")
                continue

            normal_idx = idx_los[:k]
            intf_idx = np.concatenate([idx_los[k:2 * k - n_intf_nlos],
                                       idx_nlos[k:k + n_intf_nlos]])
            obs_idx = idx_nlos[:k]
            sel = np.concatenate([normal_idx, obs_idx, intf_idx])
            lab = np.concatenate([np.zeros(len(normal_idx), np.int64),
                                  np.ones(len(obs_idx), np.int64),
                                  np.full(len(intf_idx), 2, np.int64)])
            weak_flag = np.zeros(len(sel), bool)
            weak_flag[:k][k - n_weak:k] = True     # last n_weak normal links

            tx_pos = tx_all[t, 0]
            phys = link_physics(pw_all[t, sel], dl_all[t, sel], aoa_az[t, sel],
                                aoa_el[t, sel], aod_az[t, sel], aod_el[t, sel],
                                los_all[t, sel], pl_all[t, sel], rx_all[t, sel],
                                tx_pos, meta["fc_hz"])
            dwin = float(np.nanmedian(phys["delay_window_ns"]))
            csi_re, csi_im = build_cir(pw_all[t, sel], dl_all[t, sel],
                                       ph_all[t, sel], N_TAPS, dwin)
            occ = building_occlusion(rx_all[t, sel], tx_pos, boxes, n_sample=64)

            n = len(sel)
            is_los = los_all[t, sel] == 1

            # ---- observations -------------------------------------------------
            sigma = np.where(is_los, SIGMA_SHADOW_LOS, SIGMA_SHADOW_NLOS)
            shadow = rng.normal(0.0, sigma, n)
            p_serv = EIRP_DBM - pl_all[t, sel] - shadow         # serving-cell RSRP

            sir = np.full(n, np.nan)
            strong = lab == 2
            sir[strong] = rng.uniform(args.sir_min, args.sir_max, strong.sum())
            sir[weak_flag] = rng.uniform(15.0, 25.0, weak_flag.sum())
            has_int = strong | weak_flag
            p_int = np.where(has_int, p_serv - np.nan_to_num(sir), -np.inf)
            p_int_lin = np.where(has_int, 10 ** (p_int / 10), 0.0)
            p_noise_lin = 10 ** (N0_DBM / 10)

            rsrp = p_serv + rng.normal(0, 0.5, n)
            rssi = 10 * np.log10(10 ** (p_serv / 10) + p_int_lin) + rng.normal(0, 0.3, n)
            snr = p_serv - N0_DBM + rng.normal(0, 0.3, n)
            sinr = p_serv - 10 * np.log10(p_int_lin + p_noise_lin) + rng.normal(0, 0.3, n)
            pl_obs = EIRP_DBM - rsrp
            excess_pl = pl_obs - phys["fspl"]

            for j in np.where(has_int)[0]:
                csi_re[j], csi_im[j] = inject_interference(
                    csi_re[j], csi_im[j], float(sir[j]), rng)
            # complex channel noise at the observed SNR
            sig_pow = np.maximum(rsrp, -150.0)
            cn_std = np.sqrt(10 ** ((N0_DBM + 10.0 - sig_pow) / 10.0)) / np.sqrt(2.0)
            csi_re = csi_re + (rng.normal(0, 1, csi_re.shape) * cn_std[:, None]).astype(np.float32)
            csi_im = csi_im + (rng.normal(0, 1, csi_im.shape) * cn_std[:, None]).astype(np.float32)

            # ---- hard-type tag ------------------------------------------------
            hard = np.zeros(n, np.int64)
            hard[lab == 1] = np.where(excess_pl[lab == 1] < args.shallow_db, 1, 2)
            hard[lab == 2] = 3
            hard[weak_flag] = 4

            r = {
                "rssi": rssi, "rsrp": rsrp, "path_loss": pl_obs,
                "delay_spread": phys["rms_ds_ns"], "doppler": phys["doppler_rms_hz"],
                "snr": snr, "sinr": sinr,
                "csi_re": csi_re, "csi_im": csi_im,
                "label": lab, "hard_type": hard,
                "city_id": np.full(n, ci), "tx_id": np.full(n, t),
                "rx_x": rx_all[t, sel, 0], "rx_y": rx_all[t, sel, 1],
                "rx_z": rx_all[t, sel, 2], "tx_x": np.full(n, tx_pos[0]),
                "tx_y": np.full(n, tx_pos[1]), "tx_z": np.full(n, tx_pos[2]),
                "dist3d": phys["d3d"], "d2d": phys["d2d"],
                "geo_block": geo_block(rx_all[t, sel, :2]),
                "los": los_all[t, sel].astype(np.float32), "sir_db": sir,
                "eirp_dbm": EIRP_DBM, "noise_dbm": N0_DBM,
                "fspl": phys["fspl"], "excess_pl": excess_pl,
                "losp_delay_ns": phys["los_delay_ns"],
                "delay_window_ns": phys["delay_window_ns"],
                "excess_delay_ns": phys["excess_delay_ns"],
                "mean_excess_delay_ns": phys["mean_excess_delay_ns"],
                "peak_excess_delay_ns": phys["peak_excess_delay_ns"],
                "k_factor_db": phys["k_factor_db"], "n_sig_paths": phys["n_sig_paths"],
                "n_paths": phys["n_paths"], "asa_rad": phys["asa_rad"],
                "esa_rad": phys["esa_rad"], "asd_rad": phys["asd_rad"],
                "esd_rad": phys["esd_rad"], "doppler_mean_hz": phys["doppler_mean_hz"],
                "doppler_rms_hz": phys["doppler_rms_hz"],
                "occ_frac": occ["occ_frac"], "occ_crossings": occ["occ_crossings"],
                "occ_first_frac": occ["occ_first_frac"],
            }
            for kk, v in r.items():
                rec[kk].append(v)
            city_names.extend([name] * n)
            n_added += n

        print(f"[{ci+1:2d}/{len(names)}] {name:28s} tx={n_tx} links={n_added:6d} "
              f"bldg={len(boxes):4d} ({time.time()-t0:.1f}s)")
        del ds

    def _cat(chunks):
        parts = []
        for x in chunks:
            a = np.asarray(x)
            if a.ndim == 0:
                a = a.reshape(1, 1)
            elif a.ndim == 1:
                a = a[:, None]
            parts.append(a)
        return np.concatenate(parts, axis=0)

    out = {}
    for k, v in rec.items():
        a = _cat(v)
        out[k] = a[:, 0] if a.shape[1] == 1 and np.asarray(v[0]).ndim <= 1 else a
    out["city_name"] = np.asarray(city_names, dtype=object)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez_compressed(args.out, **out)
    lab = out["label"]
    meta_out = {
        "n_links": int(len(lab)),
        "per_class": {str(c): int((lab == c).sum()) for c in range(3)},
        "hard_types": {HARD_LABELS[k]: int((out["hard_type"] == k).sum())
                       for k in HARD_LABELS},
        "n_cities": len(names), "cities": names,
        "class_names": ["normal", "obstacle", "interference"],
        "eirp_dbm": EIRP_DBM, "noise_floor_dbm": N0_DBM, "n_taps": N_TAPS,
        "sigma_shadow_db": {"los": SIGMA_SHADOW_LOS, "nlos": SIGMA_SHADOW_NLOS},
        "sir_range_db": [args.sir_min, args.sir_max],
        "weak_sir_range_db": [15.0, 25.0], "weak_frac": args.weak_frac,
        "intf_nlos_frac": args.intf_nlos_frac,
        "shallow_threshold_db": args.shallow_db,
        "geo_block_grid": GEO_BLOCK_GRID,
        "label_rule": {
            "normal": "LoS ray-tracing link; optionally weak interference (SIR 15-25 dB)",
            "obstacle": "NLoS ray-tracing link (no direct path)",
            "interference": "link + injected co-channel interferer, SIR ~ U(-5,10) dB",
        },
        "source": "DeepMIMO v4 city scenarios, 3.5 GHz, ray tracing (Remcom Wireless InSite)",
        "impairments": "3GPP-style shadow fading + receiver noise; interference is injected",
    }
    with open(args.out.replace(".npz", "_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta_out, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: meta_out[k] for k in ("n_links", "per_class", "hard_types")},
                     ensure_ascii=False))
    print("saved:", os.path.abspath(args.out))


if __name__ == "__main__":
    main()
