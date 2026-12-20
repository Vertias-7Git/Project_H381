"""
DeepMIMO-based three-class wireless environment dataset builder.

Scenario: asu_campus_3p5 (Ray-tracing, 3.5 GHz, outdoor campus, 36 buildings).
Ground truth:
  normal      (0): LOS link, no co-channel interference
  obstacle    (1): NLOS link (blocked by buildings / no LOS path)
  interference(2): LOS link + injected co-channel interferer

The interference class is synthesised at channel/measurement level because
DeepMIMO ray-tracing scenarios do not carry an "interference" label.  The
injection is physically parameterised by the signal-to-interference ratio
(SIR), so the resulting RSSI / RSRP / SINR / CSI are self-consistent.

Output: data/deepmimo_3class.npz + data/deepmimo_3class_meta.json
"""

import os
import json
import argparse
import numpy as np

N0_DBM = -174.0 + 10 * np.log10(100e6) + 7.0   # thermal noise + 100 MHz + 7 dB NF
TX_EIRP_DBM = 23.0 + 15.0                     # 23 dBm + 15 dBi
N_TAPS = 16


def rms_delay_spread(powers_dbm, delays_s, mask):
    p = 10 ** (powers_dbm[mask] / 10.0)
    t = delays_s[mask]
    if p.sum() <= 0:
        return 0.0
    mean_t = (p * t).sum() / p.sum()
    var_t = (p * (t - mean_t) ** 2).sum() / p.sum()
    return float(np.sqrt(max(var_t, 0.0)) * 1e9)  # ns


def build_csi(powers_dbm, delays_s, phases_deg, mask, n_taps=N_TAPS):
    """Construct a unit-energy 16-tap complex CIR from ray-tracing paths."""
    p = powers_dbm[mask]
    t = delays_s[mask]
    ph = np.deg2rad(phases_deg[mask])
    amp = np.sqrt(10 ** (p / 10.0))
    z = amp * np.exp(1j * ph)

    t_min = max(t.min(), 0.0)
    t_max = max(t.max(), t_min + 50e-9)
    width = (t_max - t_min) / n_taps
    idx = np.clip(((t - t_min) / width).astype(int), 0, n_taps - 1)

    taps = np.zeros(n_taps, dtype=np.complex64)
    for k in range(len(z)):
        taps[idx[k]] += z[k]
    energy = np.sqrt((np.abs(taps) ** 2).sum())
    if energy > 0:
        taps = taps / energy
    return taps.real.astype(np.float32), taps.imag.astype(np.float32)


def add_interference(csi_re, csi_im, sir_db, rng):
    """Add a co-channel interferer: 1-3 strong taps at random delays."""
    z = csi_re + 1j * csi_im
    rel_amp = 10 ** (-sir_db / 20.0)  # interferer amplitude / signal amplitude
    n_hits = rng.integers(1, 4)
    hit = rng.choice(len(z), size=n_hits, replace=False)
    phases = rng.uniform(0, 2 * np.pi, size=n_hits)
    z[hit] += rel_amp * np.exp(1j * phases)
    energy = np.sqrt((np.abs(z) ** 2).sum())
    if energy > 0:
        z = z / energy
    return z.real.astype(np.float32), z.imag.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", default=r"I:\deepmimo\deepmimo_scenarios_3p5")
    ap.add_argument("--scenario", default="asu_campus_3p5")
    ap.add_argument("--per-class", type=int, default=3000)
    ap.add_argument("--out", default="../data/deepmimo_3class.npz")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    import deepmimo as dm
    dm.config.set("scenarios_folder", args.scenarios)
    ds = dm.load(args.scenario, max_paths=10)

    los = np.asarray(ds.los).astype(int)
    pl_all = np.asarray(ds.path_loss).astype(np.float64)
    pw = np.asarray(ds.power).astype(np.float64)
    delay = np.asarray(ds.delay).astype(np.float64)
    phase = np.asarray(ds.phase).astype(np.float64)
    rx = np.asarray(ds.rx_pos).astype(np.float64)
    tx = np.asarray(ds.tx_pos).astype(np.float64)[0]

    rng = np.random.default_rng(args.seed)

    los_idx = np.where((los == 1) & np.isfinite(pl_all))[0]
    nlos_idx = np.where((los == 0) & np.isfinite(pl_all))[0]
    rng.shuffle(los_idx)
    rng.shuffle(nlos_idx)

    n = args.per_class
    normal_idx = los_idx[:n]
    intf_idx = los_idx[n:2 * n]
    obstacle_idx = nlos_idx[:n]

    records = []
    for label, idxs in [(0, normal_idx), (1, obstacle_idx), (2, intf_idx)]:
        for ui in idxs:
            mask = np.isfinite(pw[ui])
            if mask.sum() == 0:
                continue
            pl = float(pl_all[ui])
            p_rx = TX_EIRP_DBM - pl
            snr = float(np.clip(p_rx - N0_DBM, -20.0, 60.0))
            ds_val = rms_delay_spread(pw[ui], delay[ui], mask)
            ds_val = float(np.clip(ds_val, 1.0, 2000.0))
            csi_re, csi_im = build_csi(pw[ui], delay[ui], phase[ui], mask)

            if label == 2:
                sir = float(rng.uniform(-5.0, 10.0))
                p_int = p_rx - sir
                p_tot = 10 * np.log10(10 ** (p_rx / 10) + 10 ** (p_int / 10))
                p_noise_int = 10 * np.log10(10 ** (p_int / 10) + 10 ** (N0_DBM / 10))
                sinr = float(np.clip(p_rx - p_noise_int, -20.0, 60.0))
                rssi = float(p_tot + rng.normal(0, 0.3))
                csi_re, csi_im = add_interference(csi_re, csi_im, sir, rng)
            else:
                sinr = float(np.clip(snr + rng.normal(0, 0.5), -20.0, 60.0))
                rssi = float(p_rx + rng.normal(0, 0.3))

            records.append({
                "rssi": rssi,
                "rsrp": float(p_rx + rng.normal(0, 0.5)),
                "path_loss": pl,
                "delay_spread": ds_val,
                "doppler": float(rng.uniform(20.0, 80.0)),
                "snr": snr,
                "sinr": sinr,
                "csi_re": csi_re,
                "csi_im": csi_im,
                "label": label,
                "los": int(los[ui]),
                "rx_x": float(rx[ui, 0]),
                "rx_y": float(rx[ui, 1]),
                "pl_dm": pl,
            })

    rng.shuffle(records)
    labels = np.array([r["label"] for r in records], dtype=np.int64)

    # stratified split
    tr_idx, va_idx, te_idx = [], [], []
    for c in range(3):
        ci = np.where(labels == c)[0]
        rng.shuffle(ci)
        n_tr = int(round(0.70 * len(ci)))
        n_va = int(round(0.15 * len(ci)))
        tr_idx.extend(ci[:n_tr])
        va_idx.extend(ci[n_tr:n_tr + n_va])
        te_idx.extend(ci[n_tr + n_va:])
    tr_idx = np.array(tr_idx); va_idx = np.array(va_idx); te_idx = np.array(te_idx)
    rng.shuffle(tr_idx); rng.shuffle(va_idx); rng.shuffle(te_idx)

    fields = ["rssi", "rsrp", "path_loss", "delay_spread", "doppler", "snr", "sinr", "label"]
    out = {f: np.array([records[i][f] for i in range(len(records))], dtype=np.float32) for f in fields}
    out["label"] = out["label"].astype(np.int64)
    out["csi_re"] = np.array([records[i]["csi_re"] for i in range(len(records))], dtype=np.float32)
    out["csi_im"] = np.array([records[i]["csi_im"] for i in range(len(records))], dtype=np.float32)
    out["rx_x"] = np.array([records[i]["rx_x"] for i in range(len(records))], dtype=np.float32)
    out["rx_y"] = np.array([records[i]["rx_y"] for i in range(len(records))], dtype=np.float32)
    out["split"] = np.zeros(len(records), dtype=np.int64)
    out["split"][va_idx] = 1
    out["split"][te_idx] = 2

    meta = {
        "scenario": args.scenario,
        "frequency_mhz": 3500,
        "n_samples": len(records),
        "per_class_total": {str(c): int((labels == c).sum()) for c in range(3)},
        "splits": {"train": int((out["split"] == 0).sum()),
                   "val": int((out["split"] == 1).sum()),
                   "test": int((out["split"] == 2).sum())},
        "noise_floor_dbm": N0_DBM,
        "tx_eirp_dbm": TX_EIRP_DBM,
        "class_names": ["normal", "obstacle", "interference"],
        "label_rule": {
            "normal": "LOS ray-tracing link, no injected interference",
            "obstacle": "NLOS ray-tracing link (no LOS path)",
            "interference": "LOS link + injected co-channel interferer, SIR ~ U(-5,10) dB",
        },
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez_compressed(args.out, **out)
    with open(args.out.replace(".npz", "_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(json.dumps(meta, ensure_ascii=False, indent=2))
    print("saved:", os.path.abspath(args.out))


if __name__ == "__main__":
    main()
