"""
无线传播物理层：城市几何、3GPP 传播模型、链路预算、同频干扰与多径 CSI 合成。

模型选择（针对建议中"Okumura-Hata 不能覆盖 3.5/28/60 GHz"的问题）：
  - 3.5 GHz : 3GPP TR 38.901 UMa（城市宏蜂窝），并参考 TR 36.777 的低空适用性
  - 28/60 GHz: 3GPP TR 38.901 UMi（城市微蜂窝/毫米波）+ 分子吸收
障碍物遮挡由真实城市几何（建筑矩形 + 高度）做视距判定（LOS/NLOS），
而不是用固定穿透损耗凭空生成。
同频干扰由另一个同频基站（另一运营商）产生，接收端按功率叠加，
显式得到 RSSI、RSRP、SNR、SINR 四个物理量。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Sequence, Tuple

import numpy as np

from config import (
    BandConfig,
    BANDS,
    CITY_N_BLOCKS,
    CITY_PITCH_M,
    CITY_STREET_M,
    SPEED_OF_LIGHT,
    NOISE_FIGURE_DB,
    THERMAL_NOISE_DBM_HZ,
)


# ---------------------------------------------------------------------------
# 城市几何
# ---------------------------------------------------------------------------

@dataclass
class City:
    """规则城市：建筑矩形 (x0, y0, x1, y1, height)，单位 m。"""
    buildings: np.ndarray  # (M, 5)
    n_blocks: int
    pitch: float
    street: float
    area: float

    @property
    def n_buildings(self) -> int:
        return int(self.buildings.shape[0])

    def to_dict(self) -> dict:
        return {
            "buildings": self.buildings.tolist(),
            "n_blocks": self.n_blocks,
            "pitch": self.pitch,
            "street": self.street,
            "area": self.area,
        }


def build_city(seed: int = 11,
               n_blocks: int = CITY_N_BLOCKS,
               pitch: float = CITY_PITCH_M,
               street: float = CITY_STREET_M,
               width_range: Tuple[float, float] = (70.0, 100.0),
               height_range: Tuple[float, float] = (25.0, 90.0),
               jitter: float = 4.0) -> City:
    """生成规则街区城市（曼哈顿式），建筑沿街分布。"""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_blocks):
        for j in range(n_blocks):
            x0 = i * pitch + street + rng.uniform(-jitter, jitter)
            y0 = j * pitch + street + rng.uniform(-jitter, jitter)
            max_w = pitch - street - 2.0 * jitter
            w = float(np.clip(rng.uniform(*width_range), 20.0, max_w))
            h_b = float(rng.uniform(*height_range))
            rows.append([x0, y0, x0 + w, y0 + w, h_b])
    area = n_blocks * pitch
    return City(np.asarray(rows, dtype=np.float64), n_blocks, pitch, street, area)


# ---------------------------------------------------------------------------
# 视距几何判定（线段与建筑体求交）
# ---------------------------------------------------------------------------

def _axis_slab(origin: float, direction: np.ndarray, lo: float, hi: float):
    """向量化处理一个坐标轴上的 slab 裁剪。返回 (t_lo, t_hi, possible)。"""
    parallel = np.abs(direction) < 1e-12
    safe = np.where(parallel, 1.0, direction)
    ta = (lo - origin) / safe
    tb = (hi - origin) / safe
    t0 = np.minimum(ta, tb)
    t1 = np.maximum(ta, tb)
    inside = (origin >= lo) & (origin <= hi)
    t0 = np.where(parallel, np.where(inside, -np.inf, np.inf), t0)
    t1 = np.where(parallel, np.where(inside, np.inf, -np.inf), t1)
    return t0, t1


def los_geometry(points: np.ndarray,
                 bs_pos: Sequence[float],
                 city: City) -> Dict[str, np.ndarray]:
    """
    批量判定点到基站的视距状态。

    points: (N, 3) 接收点（无人机）坐标
    bs_pos: (3,) 基站坐标
    返回: nlos(bool N), walls(int N), blockage_depth_m(float N)
    """
    points = np.asarray(points, dtype=np.float64)
    if points.ndim == 1:
        points = points[None, :]
    n = points.shape[0]
    bx, by, bz = float(bs_pos[0]), float(bs_pos[1]), float(bs_pos[2])
    dx = points[:, 0] - bx
    dy = points[:, 1] - by
    dz = points[:, 2] - bz

    blocked_any = np.zeros(n, dtype=bool)
    walls = np.zeros(n, dtype=np.int32)
    depth = np.zeros(n, dtype=np.float64)

    for b in city.buildings:
        x0, y0, x1, y1, h_b = b
        t0x, t1x = _axis_slab(bx, dx, x0, x1)
        t0y, t1y = _axis_slab(by, dy, y0, y1)
        t0 = np.maximum(t0x, t0y)
        t1 = np.minimum(t1x, t1y)
        valid = (t0 <= t1) & (t1 >= 0.0) & (t0 <= 1.0)
        t0c = np.clip(t0, 0.0, 1.0)
        t1c = np.clip(t1, 0.0, 1.0)
        z0 = bz + t0c * dz
        z1 = bz + t1c * dz
        z_min = np.minimum(z0, z1)
        hit = valid & (z_min < h_b)
        if np.any(hit):
            blocked_any |= hit
            walls += hit.astype(np.int32)
            depth = np.maximum(depth, np.where(hit, h_b - z_min, 0.0))

    return {"nlos": blocked_any, "walls": walls, "blockage_depth_m": depth}


# ---------------------------------------------------------------------------
# 3GPP 传播模型
# ---------------------------------------------------------------------------

def _um_a_los(fc_ghz: float, d3d: float, h_bs: float, h_ut: float) -> float:
    d_bp = 2.0 * math.pi * fc_ghz * 1e9 * h_bs * h_ut / SPEED_OF_LIGHT
    if d3d <= d_bp:
        return 28.0 + 22.0 * math.log10(d3d) + 20.0 * math.log10(fc_ghz)
    return (28.0 + 40.0 * math.log10(d3d) + 20.0 * math.log10(fc_ghz)
            - 9.0 * math.log10(d_bp ** 2 + (h_bs - h_ut) ** 2))


def _um_a_nlos(fc_ghz: float, d3d: float, h_bs: float, h_ut: float) -> float:
    los = _um_a_los(fc_ghz, d3d, h_bs, h_ut)
    nlos = (13.54 + 39.08 * math.log10(d3d) + 20.0 * math.log10(fc_ghz)
            - 0.6 * (h_ut - 1.5))
    return max(los, nlos)


def _um_i_los(fc_ghz: float, d3d: float, h_bs: float, h_ut: float) -> float:
    d_bp = 2.0 * math.pi * fc_ghz * 1e9 * h_bs * h_ut / SPEED_OF_LIGHT
    if d3d <= d_bp:
        return 32.4 + 21.0 * math.log10(d3d) + 20.0 * math.log10(fc_ghz)
    return (32.4 + 40.0 * math.log10(d3d) + 20.0 * math.log10(fc_ghz)
            - 9.5 * math.log10(d_bp ** 2 + (h_bs - h_ut) ** 2))


def _um_i_nlos(fc_ghz: float, d3d: float, h_bs: float, h_ut: float) -> float:
    los = _um_i_los(fc_ghz, d3d, h_bs, h_ut)
    nlos = (35.3 * math.log10(d3d) + 22.4 + 21.3 * math.log10(fc_ghz)
            - 0.3 * (h_ut - 1.5))
    return max(los, nlos)


def path_loss_3gpp(band: BandConfig, d3d_m: np.ndarray, h_ut_m: np.ndarray,
                   los: np.ndarray) -> np.ndarray:
    """
    3GPP TR 38.901 UMa/UMi 路损（dB），并叠加分子吸收。
    d3d/h_ut/los 支持 numpy 数组。
    """
    d3d = np.maximum(np.asarray(d3d_m, dtype=np.float64), 10.0)
    h_ut = np.asarray(h_ut_m, dtype=np.float64)
    los = np.asarray(los, dtype=bool)
    fc = band.fc_ghz
    h_bs = band.h_bs_m

    out = np.empty_like(d3d)
    if band.model == "UMa":
        f_los, f_nlos = _um_a_los, _um_a_nlos
    elif band.model == "UMi":
        f_los, f_nlos = _um_i_los, _um_i_nlos
    else:
        raise ValueError(f"未知传播模型: {band.model}")

    if los.ndim == 0:
        los = np.full_like(d3d, bool(los))
    for idx in range(d3d.size):
        f = f_los if los.flat[idx] else f_nlos
        out.flat[idx] = f(fc, float(d3d.flat[idx]), h_bs, float(h_ut.flat[idx]))

    out = out + band.alpha_db_per_km * d3d / 1000.0
    return out


def shadow_sigma(band: BandConfig, los: bool) -> float:
    return band.sigma_los_db if los else band.sigma_nlos_db


def link_path_loss(band: BandConfig,
                   bs_pos: Sequence[float],
                   uav_pos: np.ndarray,
                   city: City,
                   rng: np.random.Generator,
                   shallow_depth_m: float = 8.0) -> Dict[str, np.ndarray]:
    """
    单频段单基站链路路损（支持批量 UAV 点）。
    返回路径损耗、LOS 标志、遮挡深度、穿墙数、3D 距离。
    """
    uav = np.atleast_2d(np.asarray(uav_pos, dtype=np.float64))
    bs = np.array([bs_pos[0], bs_pos[1], band.h_bs_m], dtype=np.float64)
    geo = los_geometry(uav, bs, city)
    nlos = geo["nlos"]
    depth = geo["blockage_depth_m"]
    d3d = np.linalg.norm(uav - bs[None, :], axis=1)
    h_ut = uav[:, 2]

    pl_los = path_loss_3gpp(band, d3d, h_ut, np.ones_like(nlos))
    pl_nlos = path_loss_3gpp(band, d3d, h_ut, np.zeros_like(nlos))

    # 浅遮挡：遮挡深度小，路损向 LOS 侧折中，构造"浅遮挡"难例
    alpha = np.clip(depth / shallow_depth_m, 0.15, 1.0)
    pl = np.where(nlos, pl_los + alpha * (pl_nlos - pl_los), pl_los)
    sigma = np.where(nlos, band.sigma_nlos_db, band.sigma_los_db)
    pl = pl + rng.normal(0.0, sigma, size=pl.shape)

    return {
        "path_loss": pl,
        "nlos": nlos,
        "walls": geo["walls"],
        "blockage_depth_m": depth,
        "distance_m": d3d,
        "pl_los": pl_los,
        "pl_nlos": pl_nlos,
    }


def noise_floor(band: BandConfig) -> float:
    return THERMAL_NOISE_DBM_HZ + 10.0 * math.log10(band.bw_mhz * 1e6) + NOISE_FIGURE_DB


# ---------------------------------------------------------------------------
# 多径 CSI / 时延扩展 / 多普勒
# ---------------------------------------------------------------------------

def _compose_taps(delays_s: np.ndarray,
                  powers_lin: np.ndarray,
                  rng: np.random.Generator,
                  n_taps: int = 16,
                  bin_width_s: float = 50e-9) -> Tuple[np.ndarray, np.ndarray]:
    """按时延把多径分量装入 16 个抽头，返回单位能量的复 CSI。"""
    taps = np.zeros(n_taps, dtype=np.complex128)
    phases = rng.uniform(0.0, 2.0 * np.pi, size=len(delays_s))
    z = np.sqrt(np.maximum(powers_lin, 0.0)) * np.exp(1j * phases)
    idx = np.clip((delays_s / bin_width_s).astype(int), 0, n_taps - 1)
    for k in range(len(z)):
        taps[idx[k]] += z[k]
    energy = np.sqrt(np.sum(np.abs(taps) ** 2))
    if energy > 1e-12:
        taps = taps / energy
    return taps.real.astype(np.float64), taps.imag.astype(np.float64)


def _rms_delay_spread_ns(delays_s: np.ndarray, powers_lin: np.ndarray) -> float:
    p = np.maximum(np.asarray(powers_lin, dtype=np.float64), 0.0)
    if p.sum() <= 0:
        return 0.0
    t = np.asarray(delays_s, dtype=np.float64)
    mean_t = float((p * t).sum() / p.sum())
    var_t = float((p * (t - mean_t) ** 2).sum() / p.sum())
    return math.sqrt(max(var_t, 0.0)) * 1e9


def multipath_channel(band: BandConfig,
                      los: bool,
                      blockage_depth_m: float,
                      d3d_m: float,
                      interference_relative_db: float | None,
                      rng: np.random.Generator,
                      n_taps: int = 16,
                      snr_db: float = 20.0) -> Dict[str, np.ndarray]:
    """
    生成多径 CSI、RMS 时延扩展。
    interference_relative_db: 干扰/信号功率比(dB)，None 表示无干扰。
    snr_db: 用于在 CSI 上叠加与噪声底一致的测量噪声。
    """
    t_direct = d3d_m / SPEED_OF_LIGHT
    delays = []
    powers = []

    if los:
        # 直射径 + 地面反射 + 2~3 条弱散射径
        k_db = rng.uniform(8.0, 14.0)
        k_lin = 10 ** (k_db / 10.0)
        p_direct = k_lin / (1.0 + k_lin)
        delays.append(t_direct)
        powers.append(p_direct)
        delays.append(t_direct + rng.uniform(5e-9, 40e-9))
        powers.append((1.0 - p_direct) * rng.uniform(0.45, 0.7))
        for _ in range(rng.integers(2, 4)):
            delays.append(t_direct + rng.uniform(40e-9, 220e-9))
            powers.append((1.0 - p_direct) * rng.uniform(0.05, 0.35))
    else:
        # NLOS：给定结构化时延轮廓（绕射/反射径），时延扩展随遮挡深度增大。
        # 与随机指数轮廓相比，结构化轮廓更接近射线追踪中"强径集中在若干时延簇"的形态，
        # 也使 NLOS 的时延扩展成为稳定可观测的遮挡证据。
        base = t_direct + rng.uniform(50e-9, 120e-9)
        depth_boost = np.clip(blockage_depth_m / 20.0, 0.2, 1.8)
        scale = 0.75 + 0.35 * depth_boost
        offsets_ns = np.array([0.0, 45.0, 95.0, 165.0, 260.0, 380.0, 540.0])
        offsets_ns = offsets_ns * scale * rng.uniform(0.85, 1.15)
        n_rays = int(rng.integers(4, len(offsets_ns) + 1))
        decay = rng.uniform(90e-9, 180e-9)
        for k in range(n_rays):
            d_off = float(offsets_ns[k]) * 1e-9 + rng.uniform(0.0, 15e-9)
            delays.append(base + d_off)
            powers.append(math.exp(-d_off / decay) * rng.uniform(0.6, 1.4))
        powers = np.asarray(powers, dtype=np.float64)
        powers = powers / max(powers.sum(), 1e-12)

    delays = np.asarray(delays, dtype=np.float64)
    powers = np.asarray(powers, dtype=np.float64)
    csi_re, csi_im = _compose_taps(delays, powers, rng, n_taps=n_taps)

    ds_ns = _rms_delay_spread_ns(delays, powers)

    if interference_relative_db is not None:
        rel_amp = 10 ** (-interference_relative_db / 20.0)
        n_hit = int(rng.integers(1, 4))
        hit = rng.choice(n_taps, size=n_hit, replace=False)
        ph = rng.uniform(0.0, 2.0 * np.pi, size=n_hit)
        z = csi_re + 1j * csi_im
        z[hit] += rel_amp * np.exp(1j * ph)
        csi_re = np.real(z)
        csi_im = np.imag(z)
        # 干扰抽头也计入 CSI 时延域，重算时延扩展的抽头域近似
        tap_power = np.abs(z) ** 2
        tap_delay = np.arange(n_taps) * 50e-9
        ds_ns = max(ds_ns, _rms_delay_spread_ns(tap_delay, tap_power))

    # 按 SNR 叠加测量噪声（信号能量约为 1），低 SNR 时 CSI 形态被噪声淹没
    noise_energy = 10 ** (-float(np.clip(snr_db, -30.0, 60.0)) / 10.0)
    sigma = math.sqrt(max(noise_energy, 0.0) / (2.0 * n_taps))
    csi_re = csi_re + rng.normal(0.0, sigma, size=n_taps)
    csi_im = csi_im + rng.normal(0.0, sigma, size=n_taps)

    return {
        "csi_re": csi_re.astype(np.float32),
        "csi_im": csi_im.astype(np.float32),
        "delay_spread": float(np.clip(ds_ns, 1.0, 2000.0)),
    }


def doppler_hz(band: BandConfig, bs_pos: Sequence[float], uav_pos: np.ndarray,
               velocity_mps: np.ndarray, rng: np.random.Generator) -> float:
    """径向多普勒频移。"""
    bs = np.array([bs_pos[0], bs_pos[1], band.h_bs_m], dtype=np.float64)
    vec = bs - np.asarray(uav_pos, dtype=np.float64)
    dist = float(np.linalg.norm(vec))
    if dist <= 0:
        return 0.0
    radial = float(np.dot(np.asarray(velocity_mps, dtype=np.float64), vec / dist))
    f_d = radial * band.fc_ghz * 1e9 / SPEED_OF_LIGHT
    return float(f_d + rng.normal(0.0, 3.0))
