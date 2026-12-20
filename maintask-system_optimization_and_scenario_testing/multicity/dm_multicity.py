"""DeepMIMO v4 multi-city loader + physics feature extraction.

All 21 `*_3p5` scenarios share the same 3GPP-style urban layout: one dense
street-level UE grid (rx_set 0) and 2-3 roof-top base stations (tx sets 1..N).
We read them through the official DeepMIMO API (fast, < 1 s per scene) and turn
each (tx, rx) link into a physically consistent measurement record.
"""
from __future__ import annotations

import json
import os
from typing import Dict, List, Optional

import numpy as np

ROOT_DEFAULT = r"I:\deepmimo\deepmimo_scenarios_3p5"

C_LIGHT = 299_792_458.0
FSPL_CONST = -147.55  # 20log10(4*pi/c), i.e. FSPL = 20log10(d)+20log10(f)+FSPL_CONST


# ---------------------------------------------------------------------------
# scenario discovery
# ---------------------------------------------------------------------------

def list_scenarios(root: str = ROOT_DEFAULT) -> List[str]:
    return sorted(d for d in os.listdir(root)
                  if os.path.isdir(os.path.join(root, d)))


def scene_meta(root: str, name: str) -> Dict:
    with open(os.path.join(root, name, "params.json"), encoding="utf-8") as f:
        p = json.load(f)
    sets = p.get("txrx_sets", {})
    tx_sets = [k for k, v in sets.items() if v.get("is_tx") and not v.get("is_rx")]
    rx_sets = [k for k, v in sets.items() if v.get("is_rx") and not v.get("is_tx")]
    return {
        "name": name,
        "fc_hz": float(p["rt_params"]["frequency"]),
        "bandwidth_hz": float(p["rt_params"]["raw_params"]["waveform"]["bandwidth"]),
        "tx_sets": tx_sets,
        "rx_sets": rx_sets,
        "scene": p.get("scene", {}),
    }


def building_boxes(root: str, name: str) -> np.ndarray:
    """Axis-aligned bounding boxes (xmin,xmax,ymin,ymax,zmin,zmax) per building.

    DeepMIMO city scenes are extruded rectangular footprints, so the boxes are
    exact rather than approximations.
    """
    import scipy.io as sio
    d = os.path.join(root, name)
    verts = sio.loadmat(os.path.join(d, "vertices.mat"))["vertices"]
    with open(os.path.join(d, "objects.json"), encoding="utf-8") as f:
        objs = json.load(f)
    boxes = []
    for o in objs:
        idxs = np.concatenate([np.asarray(f, dtype=np.int64).ravel()
                               for f in o["face_vertex_idxs"]])
        v = verts[np.unique(idxs)]
        boxes.append([v[:, 0].min(), v[:, 0].max(),
                      v[:, 1].min(), v[:, 1].max(),
                      v[:, 2].min(), v[:, 2].max()])
    return np.asarray(boxes, dtype=np.float64)


# ---------------------------------------------------------------------------
# per-link physics
# ---------------------------------------------------------------------------

def _spread_deg(angles_deg: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Power-weighted circular spread (rad) of directional data, per row."""
    a = np.deg2rad(np.asarray(angles_deg, dtype=np.float64))
    w = np.asarray(weights, dtype=np.float64)
    w = np.where(np.isfinite(w), w, 0.0)
    tot = w.sum(axis=1, keepdims=True)
    tot = np.where(tot > 0, tot, 1.0)
    c = (w * np.cos(a)).sum(axis=1) / tot[:, 0]
    s = (w * np.sin(a)).sum(axis=1) / tot[:, 0]
    r = np.clip(np.hypot(c, s), 1e-9, 1.0)
    return np.sqrt(-2.0 * np.log(r))


def link_physics(pw_dbm: np.ndarray, delay_s: np.ndarray,
                 aoa_az: np.ndarray, aoa_el: np.ndarray,
                 aod_az: np.ndarray, aod_el: np.ndarray,
                 los: np.ndarray, pl_db: np.ndarray,
                 rx: np.ndarray, tx: np.ndarray,
                 fc_hz: float, uav_speed: float = 30.0,
                 uav_heading_rad: float = 0.0) -> Dict[str, np.ndarray]:
    """Turn one tx's ray-tracing paths into per-link physical descriptors.

    All inputs are (N, P) path matrices (+ per-link vectors).  Padding paths are
    NaN in ``pw_dbm`` and are masked out here.
    """
    pw = np.asarray(pw_dbm, dtype=np.float64)
    dl = np.asarray(delay_s, dtype=np.float64)
    mask = np.isfinite(pw)
    n_paths = mask.sum(axis=1)
    w_lin = np.where(mask, 10.0 ** (pw / 10.0), 0.0)
    tot = w_lin.sum(axis=1)
    tot_safe = np.where(tot > 0, tot, 1.0)

    # --- geometry ---
    d3d = np.linalg.norm(rx - tx[None, :], axis=1)
    d2d = np.linalg.norm(rx[:, :2] - tx[:2][None, :], axis=1)
    fspl = 20.0 * np.log10(np.maximum(d3d, 1.0)) + 20.0 * np.log10(fc_hz) + FSPL_CONST
    los_delay = d3d / C_LIGHT

    # --- delay statistics ---
    dlm = np.where(mask, dl, np.nan)
    first_delay = np.nanmin(np.where(mask, dl, np.inf), axis=1)
    first_delay = np.where(np.isfinite(first_delay), first_delay, np.nan)
    last_delay = np.nanmax(np.where(mask, dl, -np.inf), axis=1)
    p_bar = w_lin / tot_safe[:, None]
    mean_delay = (np.nan_to_num(p_bar) * np.nan_to_num(dlm)).sum(axis=1)
    var_delay = (np.nan_to_num(p_bar) * (np.nan_to_num(dlm) - mean_delay[:, None]) ** 2).sum(axis=1)
    rms_ds = np.sqrt(np.maximum(var_delay, 0.0))
    delay_window = last_delay - first_delay
    delay_window = np.where(np.isfinite(delay_window), delay_window, 0.0)

    excess_delay_ns = np.maximum(0.0, (first_delay - los_delay)) * 1e9
    mean_excess_delay_ns = np.maximum(0.0, mean_delay - los_delay) * 1e9
    # delay of the strongest path relative to the geometric LoS delay
    peak_idx = np.where(mask, pw, -np.inf).argmax(axis=1)
    peak_pw = pw[np.arange(len(pw)), peak_idx]
    peak_delay = dl[np.arange(len(dl)), np.where(mask[np.arange(len(mask)), peak_idx],
                                                    peak_idx, 0)]
    peak_delay = np.where(np.isfinite(peak_pw), peak_delay, np.nan)
    peak_excess_delay_ns = np.maximum(0.0, (peak_delay - los_delay)) * 1e9

    # --- K factor ---
    p_max = np.where(n_paths > 0, w_lin.max(axis=1), np.nan)
    rest = tot - np.nan_to_num(p_max)
    k_factor_db = 10.0 * np.log10(np.maximum(p_max, 1e-30) / np.maximum(rest, 1e-30))
    n_sig = (w_lin > (np.nan_to_num(p_max)[:, None] / 100.0)).sum(axis=1)

    # --- angular spreads (power weighted, circular) ---
    pw_nan = np.nan_to_num(w_lin)
    asa = _spread_deg(aoa_az, pw_nan)
    esa = _spread_deg(aoa_el, pw_nan)
    asd = _spread_deg(aod_az, pw_nan)
    esd = _spread_deg(aod_el, pw_nan)

    # --- Doppler: UAV (receiver) moving in the plane ---
    lam = C_LIGHT / fc_hz
    v_hat = np.array([np.cos(uav_heading_rad), np.sin(uav_heading_rad)])
    aoa_rad = np.deg2rad(np.nan_to_num(aoa_az))
    # unit vector of the arrival direction projected on the horizontal plane
    cos_gamma = np.cos(aoa_rad) * v_hat[0] + np.sin(aoa_rad) * v_hat[1]
    fd = (uav_speed / lam) * np.nan_to_num(cos_gamma)          # (N,P) Hz
    fd_mean = (p_bar * fd).sum(axis=1)
    fd_rms = np.sqrt(np.maximum((p_bar * (fd - fd_mean[:, None]) ** 2).sum(axis=1), 0.0))

    # --- received power levels (our own link budget) ---
    p_rx = -pl_db                                        # dBm at 0 dBm EIRP
    return {
        "d3d": d3d.astype(np.float32),
        "d2d": d2d.astype(np.float32),
        "fspl": fspl.astype(np.float32),
        "excess_pl": (pl_db - fspl).astype(np.float32),
        "los_delay_ns": (los_delay * 1e9).astype(np.float32),
        "rms_ds_ns": (rms_ds * 1e9).astype(np.float32),
        "delay_window_ns": (delay_window * 1e9).astype(np.float32),
        "excess_delay_ns": excess_delay_ns.astype(np.float32),
        "mean_excess_delay_ns": mean_excess_delay_ns.astype(np.float32),
        "peak_excess_delay_ns": peak_excess_delay_ns.astype(np.float32),
        "k_factor_db": np.nan_to_num(k_factor_db, nan=0.0).astype(np.float32),
        "n_sig_paths": n_sig.astype(np.float32),
        "n_paths": n_paths.astype(np.float32),
        "asa_rad": asa.astype(np.float32),
        "esa_rad": esa.astype(np.float32),
        "asd_rad": asd.astype(np.float32),
        "esd_rad": esd.astype(np.float32),
        "doppler_mean_hz": np.nan_to_num(fd_mean).astype(np.float32),
        "doppler_rms_hz": np.nan_to_num(fd_rms).astype(np.float32),
        "p_rx_dbm": p_rx.astype(np.float32),
    }


def build_cir(pw_dbm: np.ndarray, delay_s: np.ndarray, phase_deg: np.ndarray,
              n_taps: int = 16, delay_window_ns: Optional[float] = None
              ) -> (np.ndarray, np.ndarray):
    """Unit-energy CIR on a uniform delay grid (same convention as the prototype)."""
    n = pw_dbm.shape[0]
    re = np.zeros((n, n_taps), dtype=np.float32)
    im = np.zeros((n, n_taps), dtype=np.float32)
    mask = np.isfinite(pw_dbm)
    for i in range(n):
        m = mask[i]
        if not m.any():
            continue
        p = pw_dbm[i, m]
        t = delay_s[i, m]
        ph = np.deg2rad(phase_deg[i, m])
        amp = np.sqrt(10.0 ** (p / 10.0))
        z = amp * np.exp(1j * ph)
        t0 = max(float(t.min()), 0.0)
        span = max(float(t.max()) - t0, 50e-9)
        if delay_window_ns is not None:
            span = max(span, delay_window_ns * 1e-9)
        width = span / n_taps
        idx = np.clip(((t - t0) / width).astype(int), 0, n_taps - 1)
        taps = np.zeros(n_taps, dtype=np.complex128)
        np.add.at(taps, idx, z)
        e = np.sqrt((np.abs(taps) ** 2).sum())
        if e > 0:
            taps = taps / e
        re[i] = taps.real
        im[i] = taps.imag
    return re, im


def building_occlusion(rx: np.ndarray, tx: np.ndarray, boxes: np.ndarray,
                       n_sample: int = 64) -> Dict[str, np.ndarray]:
    """Fractional 3-D line-of-sight features from the building boxes.

    Vectorised 3-D Bresenham: the tx->rx segment is sampled at ``n_sample``
    points; a point inside a box means the ray is obstructed there.
    """
    L = rx.shape[0]
    t = np.linspace(0.0, 1.0, n_sample)[None, :, None]           # (1,S,1)
    seg = tx[None, None, :] + (rx[:, None, :] - tx[None, None, :]) * t   # (L,S,3)
    occ = np.zeros((L, n_sample), dtype=bool)
    if boxes.size:
        # chunk over links to bound memory
        step = max(1, int(4e6 / (n_sample * max(len(boxes), 1))))
        for i in range(0, L, step):
            s = seg[i:i + step]                                   # (l,S,3)
            inside = ((s[:, :, 0:1] >= boxes[None, None, :, 0])
                      & (s[:, :, 0:1] <= boxes[None, None, :, 1])
                      & (s[:, :, 1:2] >= boxes[None, None, :, 2])
                      & (s[:, :, 1:2] <= boxes[None, None, :, 3])
                      & (s[:, :, 2:3] >= boxes[None, None, :, 4])
                      & (s[:, :, 2:3] <= boxes[None, None, :, 5]))
            occ[i:i + step] = inside.any(axis=2)
    frac = occ.mean(axis=1).astype(np.float32)
    crossings = (occ[:, 1:] & ~occ[:, :-1]).sum(axis=1).astype(np.float32)
    first_occ = np.where(occ.any(axis=1),
                         occ.argmax(axis=1) / float(n_sample - 1), 1.0).astype(np.float32)
    return {"occ_frac": frac, "occ_crossings": crossings,
            "occ_first_frac": first_occ}
