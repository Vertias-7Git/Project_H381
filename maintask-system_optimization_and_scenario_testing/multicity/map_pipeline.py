"""Task 3 — spatial situation reconstruction on the 21 real DeepMIMO cities.

Problem
-------
Given a city with base stations at known positions and *sparse* radio
measurements (path loss at a fraction p of the cells, corrupted by shadow
fading), recover the occlusion map, i.e. for every cell decide whether the
link to the reference base station is blocked (NLoS).

Why this is a real problem even with known BS positions
-------------------------------------------------------
The free-space anchor makes each *observed* cell almost perfectly classifiable
(ray-traced LoS links sit exactly on the Friis curve, NLoS links sit 30-50 dB
above it).  The difficulty is entirely in the unobserved 90-99 % of the area:
the LoS/NLoS boundary is a sharp shadow edge that plain interpolation smears
out.  That is precisely the regime where a learned generative prior, guided by
the physics, is expected to win.

Everything is measured against the ray-traced ground truth of the same scene.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
C_LIGHT = 299_792_458.0
FSPL_CONST = -147.55
FC_HZ = 3.5e9
RX_HEIGHT_M = 2.0
EIRP_DBM = 38.0
N0_DBM = -174.0 + 10 * np.log10(100e6) + 7.0
SHADOW_SIGMA_DB = 4.3           # 3GPP UMa NLoS shadow fading


# ---------------------------------------------------------------------------
# scene container
# ---------------------------------------------------------------------------

@dataclass
class CityMap:
    name: str
    grid: int
    cell_xy: np.ndarray          # (G, G, 2)
    pl: np.ndarray               # (G, G) path loss of the reference BS
    los: np.ndarray              # (G, G) ray-tracing LoS fraction
    cov: np.ndarray              # (G, G) bool coverage
    bldg: np.ndarray             # (G, G) building occupancy
    tx: np.ndarray               # (3,)
    fspl: np.ndarray             # (G, G) free-space loss at the cell
    obstructed: np.ndarray       # (G, G) bool ground truth (covered cells)
    valid: np.ndarray            # (G, G) bool = covered & finite


def load_city(npz, name: str, tx_index: int | None = None) -> CityMap:
    pl_all = npz[f"{name}__pl"]
    los_all = npz[f"{name}__los"]
    cov_all = npz[f"{name}__cov"]
    bldg = npz[f"{name}__bldg"]
    tx_all = npz[f"{name}__tx"]
    bbox = npz[f"{name}__bbox"]
    G = pl_all.shape[1]

    if tx_index is None:                       # pick the best-covered BS
        tx_index = int(np.argmax((cov_all > 0).sum(axis=(1, 2))))
    pl = pl_all[tx_index]
    los = los_all[tx_index]
    cov = cov_all[tx_index] > 0
    tx = tx_all[tx_index]

    lo, hi = bbox
    xs = lo[0] + (np.arange(G) + 0.5) * (hi[0] - lo[0]) / G
    ys = lo[1] + (np.arange(G) + 0.5) * (hi[1] - lo[1]) / G
    xx, yy = np.meshgrid(xs, ys)
    cell_xy = np.stack([xx, yy], axis=-1)
    d3 = np.sqrt((xx - tx[0]) ** 2 + (yy - tx[1]) ** 2 + (RX_HEIGHT_M - tx[2]) ** 2)
    fspl = 20 * np.log10(np.maximum(d3, 1.0)) + 20 * np.log10(FC_HZ) + FSPL_CONST

    valid = cov & np.isfinite(pl)
    obstructed = np.where(valid, los < 0.5, False)
    return CityMap(name=name, grid=G, cell_xy=cell_xy, pl=pl, los=los, cov=cov,
                   bldg=bldg > 0.5, tx=tx, fspl=fspl,
                   obstructed=obstructed, valid=valid)


def load_all(npz_path: str) -> dict:
    npz = np.load(npz_path, allow_pickle=False)
    meta = json.load(open(npz_path.replace(".npz", "_meta.json"), encoding="utf-8"))
    names = [m["city"] for m in meta["cities"]]
    return {n: load_city(npz, n) for n in names}


def load_city_multi(npz, name: str, n_bs: int = 3) -> dict:
    """All base stations of one city in one record (for multi-BS fusion).

    Scenes with fewer than ``n_bs`` transmitters are zero-padded so that a single
    fixed-size conditioning tensor can be used everywhere.
    """
    pl_all = npz[f"{name}__pl"]
    los_all = npz[f"{name}__los"]
    cov_all = npz[f"{name}__cov"]
    bldg = npz[f"{name}__bldg"] > 0.5
    tx_all = npz[f"{name}__tx"]
    bbox = npz[f"{name}__bbox"]
    T, G, _ = pl_all.shape
    if T < n_bs:
        pad = lambda a, fill: np.concatenate(
            [a, np.full((n_bs - T,) + a.shape[1:], fill, dtype=a.dtype)], axis=0)
        pl_all = pad(pl_all, np.nan)
        los_all = pad(los_all, 0)
        cov_all = pad(cov_all, 0)
        tx_all = pad(tx_all, 0.0)
        T = n_bs
    lo, hi = bbox
    xs = lo[0] + (np.arange(G) + 0.5) * (hi[0] - lo[0]) / G
    ys = lo[1] + (np.arange(G) + 0.5) * (hi[1] - lo[1]) / G
    xx, yy = np.meshgrid(xs, ys)
    cell_xy = np.stack([xx, yy], axis=-1)
    fspl = np.full((T, G, G), np.nan, np.float64)
    for t in range(T):
        if tx_all[t].sum() == 0 and t >= T:
            continue
        d3 = np.sqrt((xx - tx_all[t, 0]) ** 2 + (yy - tx_all[t, 1]) ** 2
                     + (RX_HEIGHT_M - tx_all[t, 2]) ** 2)
        fspl[t] = 20 * np.log10(np.maximum(d3, 1.0)) + 20 * np.log10(FC_HZ) + FSPL_CONST
    valid = np.isfinite(pl_all) & (cov_all > 0)
    excess = np.where(valid, pl_all - fspl, np.nan)
    return {"name": name, "grid": G, "cell_xy": cell_xy,
            "pl": pl_all.astype(np.float64), "los": los_all,
            "cov": cov_all > 0, "valid": valid, "bldg": bldg,
            "tx": tx_all.astype(np.float64), "fspl": fspl, "excess_obs": excess}


# ---------------------------------------------------------------------------
# sampling
# ---------------------------------------------------------------------------

def sample_cells(scene: CityMap, rate: float, rng: np.random.Generator,
                 mode: str = "uniform", score: np.ndarray | None = None,
                 n_min: int = 16, pilot_frac: float = 0.25) -> np.ndarray:
    """Return the flat indices of the observed cells.

    ``uniform``  plain random sampling
    ``physics``  sample proportional to a supplied score map
    ``adaptive`` physics-aware two-stage sampling: a small random pilot is used
                 to build a first estimate of the excess-loss field, then the
                 rest of the budget is spent where the field has the strongest
                 gradient, i.e. on shadow boundaries - the "sampling paradox"
                 remedy discussed in the radio-map tutorial.
    """
    idx = np.flatnonzero(scene.valid.ravel())
    n = max(n_min, int(round(rate * len(idx))))
    n = min(n, len(idx))
    if mode == "uniform":
        return rng.choice(idx, size=n, replace=False)
    if mode == "physics":
        if score is None:
            return rng.choice(idx, size=n, replace=False)
        s = np.nan_to_num(score.ravel()[idx])
        w = s - s.min() + 1e-6
        return rng.choice(idx, size=n, replace=False, p=w / w.sum())
    if mode == "adaptive":
        n_pilot = int(min(max(8, round(pilot_frac * n)), n))
        pilot = rng.choice(idx, size=n_pilot, replace=False)
        pl = scene.pl.ravel()[pilot] + rng.normal(0.0, SHADOW_SIGMA_DB, n_pilot)
        obs = {"idx": pilot, "pl": pl, "fspl": scene.fspl.ravel()[pilot],
               "excess": pl - scene.fspl.ravel()[pilot],
               "xy": scene.cell_xy.reshape(-1, 2)[pilot]}
        field = physics_field(scene, obs)
        med = np.nanmedian(field[np.isfinite(field)])
        filled = np.where(np.isfinite(field), field, med)
        gy, gx = np.gradient(filled)
        grad = np.hypot(gx, gy)
        s = grad.ravel()[idx]
        w = s - s.min() + 1e-3 * (s.max() - s.min() + 1e-6)
        w = w + 0.05 * w.max()                     # keep some exploration
        remaining = n - n_pilot
        pool = np.setdiff1d(idx, pilot, assume_unique=False)
        wp = w[np.searchsorted(idx, pool)]
        extra = rng.choice(pool, size=min(remaining, len(pool)), replace=False,
                           p=wp / wp.sum())
        return np.concatenate([pilot, extra])
    raise ValueError(mode)


def observe(scene: CityMap, idx: np.ndarray, rng: np.random.Generator,
            sigma_db: float = SHADOW_SIGMA_DB, eirp_offset_db: float = 0.0
            ) -> dict:
    """Measurement model: path loss with shadow fading and an EIRP offset."""
    pl = scene.pl.ravel()[idx] + rng.normal(0.0, sigma_db, len(idx))
    pl = pl - eirp_offset_db                   # reported path loss w.r.t. an
    fspl = scene.fspl.ravel()[idx]             # assumed EIRP (offset = error)
    return {"idx": idx, "pl": pl, "fspl": fspl,
            "excess": pl - fspl, "xy": scene.cell_xy.reshape(-1, 2)[idx]}


# ---------------------------------------------------------------------------
# physics reconstruction (baselines)
# ---------------------------------------------------------------------------

def idw_fill(known_xy: np.ndarray, known_v: np.ndarray, target_xy: np.ndarray,
             k: int = 8, power: float = 2.0) -> np.ndarray:
    """IDW / k-NN interpolation with a nearest-neighbour fallback."""
    if len(known_xy) == 0:
        return np.full(len(target_xy), np.nan)
    from scipy.spatial import cKDTree
    k = int(min(k, len(known_xy)))
    tree = cKDTree(known_xy)
    d, j = tree.query(target_xy, k=k)
    d = np.atleast_2d(d)
    j = np.atleast_2d(j)
    if d.shape[0] == 1 and k == 1:
        return known_v[j.ravel()]
    w = 1.0 / np.maximum(d, 1e-6) ** power
    return (w * known_v[j]).sum(axis=1) / w.sum(axis=1)


def reconstruct_idw(scene: CityMap, obs: dict, threshold_db: float,
                    space: str = "excess") -> dict:
    """Interpolate (path loss or excess loss) then threshold."""
    G = scene.grid
    target = np.flatnonzero(scene.valid.ravel())
    vals = obs["excess"] if space == "excess" else obs["pl"]
    est = np.full(G * G, np.nan)
    est[target] = idw_fill(obs["xy"], vals, scene.cell_xy.reshape(-1, 2)[target])
    excess_map = est.reshape(G, G)
    if space == "pl":
        excess_map = excess_map - scene.fspl
    pred = np.where(scene.valid, excess_map > threshold_db, False)
    return {"pred": pred, "excess_hat": excess_map}


def physics_score(scene: CityMap, obs: dict) -> np.ndarray:
    """Dense physics estimate used both as a baseline and as a diffusion channel."""
    return np.tanh(np.nan_to_num(physics_field(scene, obs)) / 12.0)


def physics_field(scene: CityMap, obs: dict) -> np.ndarray:
    """IDW-filled excess-path-loss field (dB) over all valid cells, NaN elsewhere."""
    G = scene.grid
    target = np.flatnonzero(scene.valid.ravel())
    est = np.full(G * G, np.nan)
    est[target] = idw_fill(obs["xy"], obs["excess"],
                           scene.cell_xy.reshape(-1, 2)[target])
    return est.reshape(G, G)


def physics_channels(scene: CityMap, obs: dict) -> dict:
    """Everything the physics-conditioned generator needs (no label leakage)."""
    G = scene.grid
    field = physics_field(scene, obs)
    filled = np.where(np.isfinite(field), field, np.nanmedian(field))
    obs_mask = np.zeros(G * G, bool)
    obs_mask[obs["idx"]] = True
    obs_val = np.zeros(G * G)
    obs_val[obs["idx"]] = np.tanh(obs["excess"] / 12.0)
    return {"excess_hat": field, "phys": np.tanh(filled / 12.0),
            "k2": k2_eff_mask(filled),
            "obs_mask": obs_mask.reshape(G, G),
            "obs_val": obs_val.reshape(G, G)}


def k2_eff_mask(excess_map: np.ndarray) -> np.ndarray:
    """Effective-wavenumber singularity indicator  k^2_eff = -lap(A)/A.

    Near shadow boundaries the field amplitude varies abruptly, so k^2_eff
    becomes strongly negative.  RadioDiff-k2 uses this as a spatial mask that
    guides the diffusion prior; we use the |Laplacian| of the smoothed excess
    map as a cheap analogue.
    """
    from scipy.ndimage import gaussian_filter, laplace
    a = np.maximum(excess_map, 1e-6)
    lap = laplace(gaussian_filter(a, 1.0))
    m = -lap / a
    m = np.clip(m, 0.0, None)
    if m.max() > 0:
        m = m / m.max()
    return m


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------

def binary_scores(pred: np.ndarray, true: np.ndarray, mask: np.ndarray) -> dict:
    p = np.asarray(pred, bool)[mask]
    t = np.asarray(true, bool)[mask]
    tp = int((p & t).sum())
    fp = int((p & ~t).sum())
    fn = int((~p & t).sum())
    tn = int((~p & ~t).sum())
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    spec = tn / max(tn + fp, 1)                       # true negative rate
    bal = 0.5 * (rec + spec)
    denom = math.sqrt(max((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn), 1e-12))
    mcc = (tp * tn - fp * fn) / denom
    return {"precision": float(prec), "recall": float(rec), "f1": float(f1),
            "iou": float(tp / max(tp + fp + fn, 1)),
            "acc": float((p == t).mean()),
            "balanced_acc": float(bal), "mcc": float(mcc)}


def otsu_threshold(values: np.ndarray, n_bins: int = 128) -> float:
    """Unsupervised bi-modal split of the observed excess-loss histogram.

    The LoS/NLoS populations of the excess loss are strongly bimodal (0 dB vs
    30-50 dB), so Otsu's method recovers the decision threshold from the
    *measurements alone* - no ground-truth label is used, which makes it a fair
    counterpart to a learned generative model.
    """
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if len(v) < 8:
        return 6.0
    hist, edges = np.histogram(v, bins=n_bins)
    hist = hist.astype(np.float64)
    centers = 0.5 * (edges[1:] + edges[:-1])
    w0 = np.cumsum(hist)
    w1 = w0[-1] - w0
    m0 = np.cumsum(hist * centers) / np.maximum(w0, 1e-9)
    mtot = (hist * centers).sum()
    m1 = (mtot - np.cumsum(hist * centers)) / np.maximum(w1, 1e-9)
    var = w0 * w1 * (m0 - m1) ** 2
    k = int(np.argmax(var[:-1])) if len(var) > 1 else 0
    return float(centers[k])


def gmm_threshold(values: np.ndarray) -> float:
    """Decision boundary of a two-component Gaussian mixture fitted to the
    *unlabelled* observed excess losses (LoS mode near 0 dB, NLoS mode 20-50 dB).

    More robust than Otsu on the strongly skewed excess-loss histogram.
    """
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if len(v) < 32:
        return 6.0
    try:
        from sklearn.mixture import GaussianMixture
        g = GaussianMixture(n_components=2, n_init=3, random_state=0).fit(v[:, None])
        hi = int(np.argmax(g.means_.ravel()))            # the NLoS component
        lo = 1 - hi
        grid = np.linspace(v.min(), v.max(), 1024)[:, None]
        post = g.predict_proba(grid)
        d = post[:, hi] - post[:, lo]
        cross = np.where((d[:-1] <= 0) & (d[1:] > 0))[0]
        if len(cross):
            return float(grid[cross[0], 0])
        return float(0.5 * (g.means_[hi, 0] + g.means_[lo, 0]))
    except Exception:                                        # noqa: BLE001
        return otsu_threshold(v)


def select_threshold(obs: dict, scene: CityMap, space: str = "excess",
                     grid: np.ndarray = np.arange(0.0, 20.1, 0.5)) -> float:
    """Pick the excess-loss threshold that best separates the *observed* cells."""
    idx = obs["idx"]
    true = scene.obstructed.ravel()[idx]
    v = obs["excess"] if space == "excess" else obs["pl"] - scene.fspl.ravel()[idx]
    best, best_f1 = 6.0, -1.0
    for t in grid:
        pred = v > t
        tp = (pred & true).sum(); fp = (pred & ~true).sum(); fn = (~pred & true).sum()
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        if f1 > best_f1:
            best_f1, best = float(f1), float(t)
    return best
