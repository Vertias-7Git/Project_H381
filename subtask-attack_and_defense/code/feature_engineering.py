# -*- coding: utf-8 -*-
"""Physics-derived feature engineering for the optimised perception model (M2).

M2 keeps the observable radio measurements of M1 and adds:
  * cross-measurement evidence  : RSSI-RSRP, SINR-SNR, SNR+PL, RSRP+PL, log(DS)
  * CSI morphology descriptors  : PAPR, peak tap, sparsity, tap-domain RMS
                                  delay, first-tap energy, spectral flatness,
                                  phase circular variance

All derived quantities are deterministic functions of the reported primitives,
so the feature layer does not create a new trust assumption by itself.
"""

import numpy as np

BASE = ["rssi", "rsrp", "path_loss", "delay_spread", "doppler", "snr", "sinr"]
DERIVED = ["rssi_rsrp", "sinr_snr", "snr_pl", "rsrp_pl", "log_ds"]
CSI_STATS = ["csi_papr", "csi_peak", "csi_nz", "csi_ds", "csi_first",
             "csi_flat", "csi_phasecv"]
M2 = BASE + DERIVED + CSI_STATS


def csi_morphology(re, im):
    """Per-sample morphology descriptors of the unit-energy 16-tap CIR."""
    z = re + 1j * im
    p = np.abs(z) ** 2
    p = p / np.maximum(p.sum(1, keepdims=True), 1e-12)
    papr = p.max(1) / np.maximum(p.mean(1), 1e-12)
    peak = p.argmax(1).astype(np.float64)
    nz = (p > 0.05).sum(1).astype(np.float64)
    idx = np.arange(p.shape[1])[None, :]
    mean_tap = (p * idx).sum(1)
    ds = np.sqrt(np.maximum((p * (idx - mean_tap[:, None]) ** 2).sum(1), 0.0))
    first = p[:, 0]
    H = np.fft.fft(z, axis=1)
    ph = np.abs(H) ** 2 + 1e-12
    flat = np.exp(np.mean(np.log(ph), 1)) / np.mean(ph, 1)
    ang = np.angle(z)
    phase_cv = 1.0 - np.abs(np.mean(np.exp(1j * ang), 1))
    return np.stack([papr, peak, nz, ds, first, flat, phase_cv], 1).astype(np.float32)


def build_matrix(data, feats, idx=None):
    """Build the full scalar feature matrix for an arbitrary feature list."""
    if idx is not None:
        data = {k: v[idx] for k, v in data.items()}
    cols = {}
    for f in BASE:
        cols[f] = np.asarray(data[f], dtype=np.float32)
    morph = csi_morphology(data["csi_re"], data["csi_im"])
    for j, f in enumerate(CSI_STATS):
        cols[f] = morph[:, j]
    cols["rssi_rsrp"] = cols["rssi"] - cols["rsrp"]
    cols["sinr_snr"] = cols["sinr"] - cols["snr"]
    cols["snr_pl"] = cols["snr"] + cols["path_loss"]
    cols["rsrp_pl"] = cols["rsrp"] + cols["path_loss"]
    cols["log_ds"] = np.log1p(cols["delay_spread"])
    return np.stack([cols[f] for f in feats], 1).astype(np.float32)


def csi_tensor(data, idx=None):
    if idx is not None:
        data = {k: v[idx] for k, v in data.items()}
    return np.stack([data["csi_re"], data["csi_im"]], 1).astype(np.float32)
