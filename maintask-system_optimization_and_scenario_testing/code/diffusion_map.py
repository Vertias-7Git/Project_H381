"""
面向空间态势重构的扩散先验 + 物理引导采样。

思路（参考建议中"扩散模型配合物理引导"的降雨态势生成方法）：
1. 用随机城市布局生成大量障碍遮挡二值图，训练一个无条件 DDPM 先验；
2. 推理时把稀疏观测视为"已知像素"，在 DDIM 反向采样的每一步做
   观测一致性替换（inpainting / replacement guidance）；
3. 观测算子只是已知像素的掩码，因此采样点位置、数量、甚至基站拓扑变化时
   都不需要重新训练模型，只需替换 mask 与已知值（对应建议中的"替换物理交叉矩阵"）。

该模块只负责障碍图先验；同频干扰图由 map_reconstruction 的物理证据重建。
"""

from __future__ import annotations

import math
import os
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import AREA_SIZE_M, MAP_GRID, MAP_REF_BS, MAP_UAV_ALT_M
from radio_physics import build_city, los_geometry


# ---------------------------------------------------------------------------
# 先验训练数据：随机城市障碍图
# ---------------------------------------------------------------------------

def obstacle_mask_for_city(seed: int, grid: int = MAP_GRID,
                           altitude: float = MAP_UAV_ALT_M,
                           ref_bs=MAP_REF_BS,
                           height_range=(25.0, 90.0)) -> np.ndarray:
    city = build_city(seed=seed, height_range=height_range)
    xs = (np.arange(grid) + 0.5) * (AREA_SIZE_M / grid)
    ys = (np.arange(grid) + 0.5) * (AREA_SIZE_M / grid)
    xx, yy = np.meshgrid(xs, ys)
    pos = np.stack([xx.ravel(), yy.ravel(), np.full(grid * grid, altitude)], axis=1)
    bs = (ref_bs[0], ref_bs[1], 25.0)
    geo = los_geometry(pos, bs, city)
    return geo["nlos"].reshape(grid, grid).astype(np.float32)


def generate_prior_maps(n_maps: int = 1200, grid: int = MAP_GRID,
                        seed0: int = 5000) -> np.ndarray:
    maps = np.zeros((n_maps, 1, grid, grid), dtype=np.float32)
    for i in range(n_maps):
        maps[i, 0] = obstacle_mask_for_city(seed0 + i, grid=grid)
        if (i + 1) % 200 == 0:
            print(f"  [diffusion] 生成先验地图 {i+1}/{n_maps}")
    return maps


def save_prior_maps(maps: np.ndarray, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.savez_compressed(path, maps=maps)


def load_prior_maps(path: str) -> np.ndarray:
    return np.load(path, allow_pickle=False)["maps"]


# ---------------------------------------------------------------------------
# 小型 UNet
# ---------------------------------------------------------------------------

class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=x.device) / half)
        args = x[:, None].float() * freqs[None]
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2:
            emb = F.pad(emb, (0, 1))
        return emb


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, time_dim: int, groups: int = 8):
        super().__init__()
        g1 = max(1, math.gcd(groups, in_ch))
        g2 = max(1, math.gcd(groups, out_ch))
        self.norm1 = nn.GroupNorm(g1, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(g2, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.time_mlp = nn.Linear(time_dim, out_ch)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, t_emb):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.time_mlp(F.silu(t_emb))[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class TinyUNet(nn.Module):
    def __init__(self, in_ch=1, base=16, time_dim=128, depth=2):
        super().__init__()
        self.time_emb = nn.Sequential(
            SinusoidalPosEmb(base), nn.Linear(base, time_dim), nn.SiLU(),
            nn.Linear(time_dim, time_dim))
        chs = [base]
        for _ in range(depth):
            chs.append(min(chs[-1] * 2, 256))
        self.down = nn.ModuleList()
        prev = in_ch
        for c in chs:
            self.down.append(ConvBlock(prev, c, time_dim))
            prev = c
        self.downsamples = nn.ModuleList(
            [nn.Conv2d(c, c, 3, stride=2, padding=1) for c in chs[:-1]])
        self.mid = ConvBlock(chs[-1], chs[-1], time_dim)
        self.up = nn.ModuleList()
        for i in range(depth, 0, -1):
            self.up.append(ConvBlock(chs[i] + chs[i - 1], chs[i - 1], time_dim))
        self.up_samples = nn.ModuleList(
            [nn.ConvTranspose2d(chs[i], chs[i], 4, stride=2, padding=1)
             for i in range(depth, 0, -1)])
        self.out = nn.Sequential(nn.GroupNorm(8, chs[0]), nn.SiLU(),
                                 nn.Conv2d(chs[0], in_ch, 1))

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        t_emb = self.time_emb(t)
        skips = []
        h = x
        for i, block in enumerate(self.down):
            h = block(h, t_emb)
            skips.append(h)
            if i < len(self.downsamples):
                h = self.downsamples[i](h)
        h = self.mid(h, t_emb)
        for i, (block, up) in enumerate(zip(self.up, self.up_samples)):
            h = up(h)
            skip = skips[len(skips) - 2 - i]
            h = torch.cat([h, skip], dim=1)
            h = block(h, t_emb)
        return self.out(h)


# ---------------------------------------------------------------------------
# DDPM / DDIM
# ---------------------------------------------------------------------------

def cosine_beta_schedule(T: int = 200, s: float = 0.008) -> np.ndarray:
    steps = np.arange(T + 1, dtype=np.float64)
    f = np.cos(((steps / T) + s) / (1.0 + s) * math.pi / 2.0) ** 2
    ab = f / f[0]
    betas = 1.0 - ab[1:] / ab[:-1]
    return np.clip(betas, 1e-4, 0.999).astype(np.float64)


class DiffusionPrior:
    def __init__(self, T: int = 200, device: str = "cpu"):
        self.T = T
        self.device = device
        betas = cosine_beta_schedule(T)
        alphas = 1.0 - betas
        self.alpha_bar = np.cumprod(alphas)
        self.betas = betas
        self.model = TinyUNet().to(device)

    def train_model(self, maps: np.ndarray, epochs: int = 150,
                    batch_size: int = 32, lr: float = 2e-4,
                    val_maps: np.ndarray | None = None,
                    verbose: bool = True) -> Dict:
        data = torch.as_tensor(maps * 2.0 - 1.0, dtype=torch.float32)  # [-1,1]
        ds = torch.utils.data.TensorDataset(data)
        loader = torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=True)
        opt = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        ab = torch.as_tensor(self.alpha_bar, dtype=torch.float32, device=self.device)
        history = []
        for ep in range(epochs):
            self.model.train()
            total, nb = 0.0, 0
            for (x0,) in loader:
                x0 = x0.to(self.device)
                b = x0.shape[0]
                t = torch.randint(0, self.T, (b,), device=self.device)
                eps = torch.randn_like(x0)
                ab_t = ab[t].view(b, 1, 1, 1)
                x_t = torch.sqrt(ab_t) * x0 + torch.sqrt(1.0 - ab_t) * eps
                pred = self.model(x_t, t.float())
                loss = F.mse_loss(pred, eps)
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += float(loss.detach())
                nb += 1
            sched.step()
            history.append(total / max(nb, 1))
            if verbose and (ep % 25 == 0 or ep == epochs - 1):
                print(f"  [diffusion] epoch {ep+1:3d}/{epochs} loss={history[-1]:.4f}")
        return {"history": history}

    @torch.no_grad()
    def ddim_inpaint(self, known_values: np.ndarray | None = None,
                     known_mask: np.ndarray | None = None,
                     n_samples: int = 1, grid: int = MAP_GRID,
                     steps: int = 50, seed: int = 0) -> np.ndarray:
        """
        带观测一致性替换的 DDIM 采样。

        known_values: (N, grid, grid) 或 (grid, grid)，取值 [-1,1]
        known_mask:   同形状 bool，True 表示该像素有观测
        返回 (n_samples, grid, grid) 的障碍概率（0..1）。
        """
        device = self.device
        gen = torch.Generator(device=device).manual_seed(seed)
        x = torch.randn(n_samples, 1, grid, grid, device=device, generator=gen)
        times = np.linspace(self.T - 1, 0, steps).astype(int)
        ab = torch.as_tensor(self.alpha_bar, dtype=torch.float32, device=device)

        kv = km = None
        if known_values is not None and known_mask is not None:
            kv = torch.as_tensor(known_values, dtype=torch.float32, device=device)
            km = torch.as_tensor(known_mask, dtype=torch.bool, device=device)
            if kv.ndim == 2:
                kv = kv[None, None]
            elif kv.ndim == 3:
                kv = kv[:, None]
            if km.ndim == 2:
                km = km[None, None]
            elif km.ndim == 3:
                km = km[:, None]

        for i, t in enumerate(times):
            t_prev = times[i + 1] if i + 1 < len(times) else 0
            tt = torch.full((n_samples,), float(t), device=device)
            eps = self.model(x, tt)
            ab_t = ab[t]
            x0 = (x - torch.sqrt(1.0 - ab_t) * eps) / torch.sqrt(ab_t)
            x0 = x0.clamp(-1.0, 1.0)
            if kv is not None:
                # 观测一致性替换：不改变观测算子之外的物理拓扑也不需要重训
                x0 = torch.where(km, kv.expand_as(x0), x0)
            ab_p = ab[t_prev]
            x = torch.sqrt(ab_p) * x0 + torch.sqrt(1.0 - ab_p) * eps
            if kv is not None:
                x = torch.where(km, kv.expand_as(x), x)

        out = ((x0[:, 0] + 1.0) / 2.0).clamp(0.0, 1.0)
        return out.cpu().numpy()

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        torch.save({
            "state_dict": {k: v.cpu() for k, v in self.model.state_dict().items()},
            "T": self.T,
        }, path)

    @classmethod
    def load(cls, path: str, device: str = "cpu") -> "DiffusionPrior":
        payload = torch.load(path, map_location="cpu", weights_only=True)
        obj = cls(T=int(payload["T"]), device=device)
        obj.model.load_state_dict(payload["state_dict"])
        obj.model.eval()
        return obj
