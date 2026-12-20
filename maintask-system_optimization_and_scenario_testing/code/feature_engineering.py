"""
特征工程：在可上报原语（RSSI/RSRP/路损/时延扩展/多普勒/SNR/SINR/CSI）上
构造物理派生量与 CSI 形态量，并实现物理一致性校验。

设计原则（对应优化方案第 3 节）：
- 所有派生量均由上报原语确定性计算，不引入新的信任假设；
- 同频干扰的主证据是 RSSI-RSRP 抬升与 SNR-SINR 分离；
- 障碍遮挡的主证据是路损抬升与时延扩展增大；
- 物理一致性校验用于拒识不可信测量，而不是强行判"正常"。
"""

from __future__ import annotations

from typing import Dict, Iterable, Sequence, Tuple

import numpy as np

from config import (
    ALL_PRIMITIVE_FEATURES,
    DERIVED_FEATURES,
    CSI_MORPH_FEATURES,
    BANDS,
    BAND_BY_ID,
    noise_floor_dbm,
)

_EPS = 1e-12


def csi_morphology(csi_re: np.ndarray, csi_im: np.ndarray,
                   bin_width_ns: float = 50.0) -> Dict[str, np.ndarray]:
    """向量化计算 CSI 形态量（输入形状 (N, n_taps)）。"""
    re = np.asarray(csi_re, dtype=np.float64)
    im = np.asarray(csi_im, dtype=np.float64)
    power = re ** 2 + im ** 2
    n, n_taps = power.shape
    total = power.sum(axis=1) + _EPS
    p_max = power.max(axis=1) + _EPS
    p_mean = total / n_taps

    papr = 10.0 * np.log10((p_max / p_mean) + _EPS)
    peak = power.argmax(axis=1).astype(np.float64) / max(n_taps - 1, 1)
    nz = (power > 0.05 * p_max[:, None]).sum(axis=1).astype(np.float64) / n_taps

    idx = np.arange(n_taps, dtype=np.float64) * bin_width_ns
    mean_t = (power * idx[None, :]).sum(axis=1) / total
    var_t = (power * (idx[None, :] - mean_t[:, None]) ** 2).sum(axis=1) / total
    csi_ds = np.sqrt(np.maximum(var_t, 0.0)) / (n_taps * bin_width_ns)

    first = power[:, 0] / total

    # 谱平坦度：|H(f)|^2 的几何均值 / 算术均值
    spec = np.abs(np.fft.fft(re + 1j * im, axis=1)) ** 2 + 1e-9
    flat = np.exp(np.log(spec).mean(axis=1)) / (spec.mean(axis=1) + _EPS)

    # 相位圆方差（按功率加权）
    phase = np.arctan2(im, re)
    ph_vec = (power * np.exp(1j * phase)).sum(axis=1) / total
    phase_cv = 1.0 - np.abs(ph_vec)

    return {
        "csi_papr": papr.astype(np.float32),
        "csi_peak": peak.astype(np.float32),
        "csi_nz": nz.astype(np.float32),
        "csi_ds": csi_ds.astype(np.float32),
        "csi_first": first.astype(np.float32),
        "csi_flat": flat.astype(np.float32),
        "csi_phasecv": phase_cv.astype(np.float32),
    }


def derived_scalars(scalar: np.ndarray) -> Dict[str, np.ndarray]:
    """由 7 个原语计算物理派生量。scalar 列顺序见 ALL_PRIMITIVE_FEATURES。"""
    s = np.asarray(scalar, dtype=np.float64)
    idx = {name: i for i, name in enumerate(ALL_PRIMITIVE_FEATURES)}
    rssi = s[:, idx["rssi"]]
    rsrp = s[:, idx["rsrp"]]
    pl = s[:, idx["path_loss"]]
    ds = s[:, idx["delay_spread"]]
    snr = s[:, idx["snr"]]
    sinr = s[:, idx["sinr"]]
    return {
        "rssi_rsrp": (rssi - rsrp).astype(np.float32),
        "sinr_snr": (sinr - snr).astype(np.float32),
        "snr_pl": (snr + pl).astype(np.float32),
        "rsrp_pl": (rsrp + pl).astype(np.float32),
        "log_ds": np.log1p(np.maximum(ds, 0.0)).astype(np.float32),
    }


def compute_feature_matrix(scalar: np.ndarray,
                           csi_re: np.ndarray,
                           csi_im: np.ndarray,
                           feature_names: Sequence[str]) -> np.ndarray:
    """按特征名拼接特征矩阵。"""
    s = np.asarray(scalar, dtype=np.float64)
    n = s.shape[0]
    prim_idx = {name: i for i, name in enumerate(ALL_PRIMITIVE_FEATURES)}
    cols = []
    derived = derived_scalars(s)
    morph = None
    for name in feature_names:
        if name in prim_idx:
            cols.append(s[:, prim_idx[name]])
        elif name in derived:
            cols.append(derived[name].astype(np.float64))
        elif name in CSI_MORPH_FEATURES:
            if morph is None:
                morph = csi_morphology(csi_re, csi_im)
            cols.append(morph[name].astype(np.float64))
        else:
            raise ValueError(f"未知特征: {name}")
    X = np.stack(cols, axis=1).astype(np.float32)
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)


class RobustStandardizer:
    """中位数/IQR 鲁棒标准化，保存参数以便部署。"""

    def __init__(self, clip: float = 10.0):
        self.center_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.clip = clip

    def fit(self, X: np.ndarray) -> "RobustStandardizer":
        X = np.asarray(X, dtype=np.float64)
        center = np.median(X, axis=0)
        q1 = np.percentile(X, 25, axis=0)
        q3 = np.percentile(X, 75, axis=0)
        scale = q3 - q1
        std = X.std(axis=0)
        scale = np.where(scale > 1e-9, scale, np.where(std > 1e-9, std, 1.0))
        self.center_ = center.astype(np.float32)
        self.scale_ = scale.astype(np.float32)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.center_ is None:
            raise RuntimeError("Standardizer 未 fit")
        Z = (np.asarray(X, dtype=np.float32) - self.center_) / self.scale_
        return np.clip(Z, -self.clip, self.clip).astype(np.float32)

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)

    def state_dict(self) -> dict:
        return {"center": self.center_.tolist(), "scale": self.scale_.tolist(),
                "clip": self.clip}


def physics_consistency_check(scalar: np.ndarray,
                              band_id: np.ndarray,
                              eirp_dbm: Dict[int, float] | None = None,
                              tol_pl: float = 3.5,
                              tol_sinr: float = 1.5,
                              tol_sum: float = 5.0) -> Dict[str, np.ndarray]:
    """
    物理一致性校验（不依赖模型）。

    检查：
      1. path_loss 与 (EIRP - RSRP) 一致；
      2. RSSI >= RSRP（同频干扰只会抬升总功率）；
      3. SINR <= SNR + tol；
      4. SNR + path_loss 与 EIRP - 噪底一致（频段相关常数）。
    返回 mask（True=通过）与各类失败计数。
    """
    s = np.asarray(scalar, dtype=np.float64)
    idx = {name: i for i, name in enumerate(ALL_PRIMITIVE_FEATURES)}
    rssi = s[:, idx["rssi"]]
    rsrp = s[:, idx["rsrp"]]
    pl = s[:, idx["path_loss"]]
    snr = s[:, idx["snr"]]
    sinr = s[:, idx["sinr"]]

    if eirp_dbm is None:
        eirp_dbm = {b.id: b.eirp_dbm for b in BANDS}

    n = len(s)
    eirp = np.array([eirp_dbm[int(b)] for b in np.asarray(band_id)], dtype=np.float64)
    noise = np.array([noise_floor_dbm(BAND_BY_ID[int(b)]) for b in np.asarray(band_id)])

    fail_pl = np.abs(pl - (eirp - rsrp)) > tol_pl
    fail_rssi = rssi < rsrp - tol_sinr
    fail_sinr = sinr > snr + tol_sinr
    fail_sum = np.abs((snr + pl) - (eirp - noise)) > tol_sum
    ok = ~(fail_pl | fail_rssi | fail_sinr | fail_sum)
    return {
        "ok": ok,
        "fail_pl": fail_pl,
        "fail_rssi": fail_rssi,
        "fail_sinr": fail_sinr,
        "fail_sum": fail_sum,
        "n_rejected": int(n - ok.sum()),
        "reject_rate": float((n - ok.sum()) / max(n, 1)),
    }


def feature_index(feature_names: Sequence[str]) -> Dict[str, int]:
    return {name: i for i, name in enumerate(feature_names)}
