"""Feature bank: prototype primitives + physics descriptors of the ray-traced link.

Every feature is either an *observed primitive* (what the UAV can report) or a
*deterministic physics descriptor* derived from those primitives plus prior
knowledge of the environment (BS position, building map).  Nothing here uses
the label.

Levels (used for the ablation)
------------------------------
M0  prototype primitives + CIR                       (no SINR)
M1  M0 + explicit SINR
M2  M1 + 5 physical derivations + 7 CIR morphology
M3  M2 + multipath physics (K factor, excess delay, angular / Doppler spreads)
M4  M3 + geometry priors (free-space anchor, building-occlusion fraction)
"""
from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.join(os.path.dirname(HERE), "code")
if CODE not in sys.path:
    sys.path.insert(0, CODE)

from feature_engineering import csi_morphology, derived_scalars   # noqa: E402

SCALAR_COLS = ("rssi", "rsrp", "path_loss", "delay_spread", "doppler", "snr", "sinr")
DERIVED = ("rssi_rsrp", "sinr_snr", "snr_pl", "rsrp_pl", "log_ds")
CSI_MORPH = ("csi_papr", "csi_peak", "csi_nz", "csi_ds", "csi_first",
             "csi_flat", "csi_phasecv")

# --- channel-level physics: needs only the reported measurement -------------
PHYS_CHANNEL = ("k_factor_db", "delay_window_ns", "n_sig_paths",
                "asa_rad", "esa_rad", "asd_rad", "esd_rad",
                "doppler_mean_hz", "doppler_rms_hz")
# --- geometry-level physics: needs the base-station position and the map ----
PHYS_GEOMETRY = ("fspl", "excess_pl", "excess_delay_ns", "mean_excess_delay_ns",
                 "peak_excess_delay_ns", "log_excess_delay", "occ_frac",
                 "occ_crossings", "occ_first_frac", "d3d")

M0_FEATURES = ("rssi", "rsrp", "path_loss", "delay_spread", "doppler", "snr")
M1_FEATURES = M0_FEATURES + ("sinr",)
M2_FEATURES = M1_FEATURES + DERIVED + CSI_MORPH
M3_FEATURES = M2_FEATURES + PHYS_CHANNEL
M4_FEATURES = M3_FEATURES + PHYS_GEOMETRY

PHYS_MULTIPATH = PHYS_CHANNEL          # backwards-compatible alias

CATALOG = {
    "M0": M0_FEATURES,
    "M1": M1_FEATURES,
    "M2": M2_FEATURES,
    "M3": M3_FEATURES,
    "M4": M4_FEATURES,
    # low-cost receiver: no CIR, no timing, no SINR (run with --zero-csi)
    "L0": ("rssi", "rsrp", "path_loss", "snr"),
    "L1": ("rssi", "rsrp", "path_loss", "snr", "fspl", "excess_pl", "occ_frac", "d3d"),
    "L2": ("rssi", "rsrp", "path_loss", "snr", "fspl", "excess_pl", "occ_frac",
           "d3d", "sinr"),
}


def build_feature_bank(ds, index: np.ndarray | None = None) -> dict:
    """Compute every feature once; returns name -> (n,) array."""
    if index is None:
        index = np.arange(len(ds["label"]))
    scalar = np.stack([np.asarray(ds[c], dtype=np.float64)[index] for c in SCALAR_COLS],
                      axis=1)
    csi_re = np.asarray(ds["csi_re"], dtype=np.float64)[index]
    csi_im = np.asarray(ds["csi_im"], dtype=np.float64)[index]

    bank = {c: scalar[:, i] for i, c in enumerate(SCALAR_COLS)}
    bank.update({k: v.astype(np.float64) for k, v in derived_scalars(scalar).items()})
    bank.update({k: v.astype(np.float64)
                 for k, v in csi_morphology(csi_re, csi_im).items()})
    for c in PHYS_CHANNEL + PHYS_GEOMETRY:
        if c == "log_excess_delay":
            continue
        if c == "d3d":
            bank["d3d"] = np.asarray(ds["dist3d"], dtype=np.float64)[index]
            continue
        bank[c] = np.asarray(ds[c], dtype=np.float64)[index]
    bank["log_excess_delay"] = np.log1p(np.maximum(bank["excess_delay_ns"], 0.0))
    return bank


def matrix_from(bank: dict, names) -> np.ndarray:
    cols = []
    for n in names:
        if n not in bank:
            raise KeyError(f"feature {n} not in bank (have {sorted(bank)})")
        cols.append(np.asarray(bank[n], dtype=np.float64))
    X = np.stack(cols, axis=1)
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
