"""Physics-conditioned diffusion prior for occlusion-map reconstruction.

Architecture-level design follows the tutorial's "data-level physics
integration" recipe: the denoiser sees, besides its own noisy sample,

    c1  observation mask            (where the UAV actually measured)
    c2  observation value           (tanh(excess path loss / 12) at those cells)
    c3  radio-depth map             (IDW-filled excess path loss, dense)
    c4  k^2_eff singularity mask    (shadow-boundary indicator)
    c5  coverage / validity mask

so the same network is *reusable* when the measurement operator changes
(number of samples, station topology) - only the conditioning tensor changes,
which is the "training-free operator swap" property requested by the advisor.
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.join(os.path.dirname(HERE), "code")
if CODE not in sys.path:
    sys.path.insert(0, CODE)

from diffusion_map import TinyUNet, cosine_beta_schedule                 # noqa: E402

N_COND = 5


class CondUNet(TinyUNet):
    """TinyUNet with extra conditioning channels and a single output channel."""

    def __init__(self, n_cond: int = N_COND, base: int = 32, time_dim: int = 128,
                 depth: int = 3):
        super().__init__(in_ch=1 + n_cond, base=base, time_dim=time_dim, depth=depth)
        self.out = nn.Sequential(nn.GroupNorm(max(1, math.gcd(8, base)), base),
                                 nn.SiLU(), nn.Conv2d(base, 1, 1))

    def forward(self, x: torch.Tensor, t: torch.Tensor,
                cond: torch.Tensor) -> torch.Tensor:
        return super().forward(torch.cat([x, cond], dim=1), t)


class CondDiffusion:
    def __init__(self, T: int = 200, device: str = "cpu", base: int = 32,
                 depth: int = 3, n_cond: int = N_COND):
        self.T = T
        self.device = device
        betas = cosine_beta_schedule(T)
        self.betas = betas
        self.alpha_bar = np.cumprod(1.0 - betas)
        self.model = CondUNet(n_cond=n_cond, base=base, depth=depth).to(device)
        self.n_cond = n_cond

    # -- training ----------------------------------------------------------
    def train_model(self, cond: np.ndarray, target: np.ndarray,
                    epochs: int = 200, batch_size: int = 64, lr: float = 2e-4,
                    val: tuple | None = None, weight: np.ndarray | None = None,
                    crop: int | None = None, verbose: bool = True) -> dict:
        """cond (N,C,h,w) float32, target (N,1,h,w) in [-1,1].

        ``crop`` trains on random ``crop x crop`` patches, which cuts the cost by
        (h/crop)^2 with no change to the network - inference is still run on the
        full-size map because every layer is convolutional.
        """
        dev = self.device
        xt = torch.as_tensor(target, dtype=torch.float32)
        ct = torch.as_tensor(cond, dtype=torch.float32)
        if weight is None:
            wt = torch.ones_like(xt)
        else:
            wt = torch.as_tensor(weight, dtype=torch.float32)
            if wt.shape != xt.shape:
                wt = wt.expand_as(xt)
        ds = torch.utils.data.TensorDataset(xt, ct, wt)
        loader = torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=True,
                                             drop_last=len(ds) > batch_size)
        opt = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs,
                                                           eta_min=lr * 0.05)
        ab = torch.as_tensor(self.alpha_bar, dtype=torch.float32, device=dev)
        hist = []
        for ep in range(epochs):
            self.model.train()
            tot, nb = 0.0, 0
            for x0, c, wb in loader:
                x0, c, wb = x0.to(dev), c.to(dev), wb.to(dev)
                b = x0.shape[0]
                if crop:
                    H, W = x0.shape[-2:]
                    if crop < H or crop < W:
                        i = torch.randint(0, max(1, H - crop + 1), (b,))
                        j = torch.randint(0, max(1, W - crop + 1), (b,))
                        sel = [torch.arange(b)]
                        x0 = torch.stack([x0[k, :, i[k]:i[k] + crop, j[k]:j[k] + crop]
                                          for k in range(b)])
                        c = torch.stack([c[k, :, i[k]:i[k] + crop, j[k]:j[k] + crop]
                                         for k in range(b)])
                        wb = torch.stack([wb[k, :, i[k]:i[k] + crop, j[k]:j[k] + crop]
                                          for k in range(b)])
                t = torch.randint(0, self.T, (b,), device=dev)
                eps = torch.randn_like(x0)
                ab_t = ab[t].view(b, 1, 1, 1)
                x_t = torch.sqrt(ab_t) * x0 + torch.sqrt(1.0 - ab_t) * eps
                pred = self.model(x_t, t.float(), c)
                loss = (wb * (pred - eps) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
                opt.step()
                tot += float(loss.detach())
                nb += 1
            sched.step()
            hist.append(tot / max(nb, 1))
            if verbose and (ep % 20 == 0 or ep == epochs - 1):
                msg = f"  [diff] epoch {ep+1:4d}/{epochs} loss={hist[-1]:.4f}"
                if val is not None:
                    msg += f" val={self.eval_loss(*val):.4f}"
                print(msg, flush=True)
        return {"history": hist}

    @torch.no_grad()
    def eval_loss(self, cond: np.ndarray, target: np.ndarray, n: int = 2048) -> float:
        self.model.eval()
        dev = self.device
        idx = np.random.choice(len(target), size=min(n, len(target)), replace=False)
        x0 = torch.as_tensor(target[idx], dtype=torch.float32, device=dev)
        c = torch.as_tensor(cond[idx], dtype=torch.float32, device=dev)
        t = torch.randint(0, self.T, (len(idx),), device=dev)
        eps = torch.randn_like(x0)
        ab_t = torch.as_tensor(self.alpha_bar, dtype=torch.float32, device=dev)[t].view(-1, 1, 1, 1)
        x_t = torch.sqrt(ab_t) * x0 + torch.sqrt(1.0 - ab_t) * eps
        return float(F.mse_loss(self.model(x_t, t.float(), c), eps))

    # -- sampling ----------------------------------------------------------
    @torch.no_grad()
    def ddim(self, cond: np.ndarray, steps: int = 50, seed: int = 0,
             shape: tuple | None = None, x_init: np.ndarray | None = None,
             start_frac: float = 0.0) -> np.ndarray:
        """DDIM sampling.

        ``x_init`` + ``start_frac`` implement SDEdit-style refinement: the
        sampler is started from a *noised* version of a physics estimate instead
        of from pure noise, so the generative prior only has to correct the
        residual rather than rediscover the whole shadow map.  ``start_frac=0``
        recovers plain sampling from noise.
        """
        dev = self.device
        self.model.eval()
        c = torch.as_tensor(cond, dtype=torch.float32, device=dev)
        n = c.shape[0]
        h, w = (c.shape[-2], c.shape[-1]) if shape is None else shape
        g = torch.Generator(device=dev).manual_seed(seed)
        ab = torch.as_tensor(self.alpha_bar, dtype=torch.float32, device=dev)
        # SDEdit starts from a noised physics estimate; plain sampling must start
        # from the *full* noise level T-1, not from t=0.
        warm = x_init is not None and start_frac > 0.0
        t_start = int(round(start_frac * (self.T - 1))) if warm else self.T - 1
        times = np.linspace(t_start, 0, steps).astype(int)
        if warm:
            x0 = torch.as_tensor(np.asarray(x_init, dtype=np.float32), device=dev)
            if x0.ndim == 2:
                x0 = x0[None, None]
            elif x0.ndim == 3:
                x0 = x0[:, None]
            eps = torch.randn(x0.shape, device=dev, generator=g)
            x = torch.sqrt(ab[t_start]) * x0 + torch.sqrt(1.0 - ab[t_start]) * eps
        else:
            x = torch.randn(n, 1, h, w, device=dev, generator=g)
        for i, t in enumerate(times):
            t_prev = times[i + 1] if i + 1 < len(times) else 0
            tt = torch.full((n,), float(t), device=dev)
            eps = self.model(x, tt, c)
            ab_t = ab[t]
            x0 = ((x - torch.sqrt(1.0 - ab_t) * eps) / torch.sqrt(ab_t)).clamp(-1, 1)
            ab_p = ab[t_prev]
            x = torch.sqrt(ab_p) * x0 + torch.sqrt(1.0 - ab_p) * eps
        return ((x + 1.0) / 2.0).clamp(0, 1).cpu().numpy()[:, 0]

    def ddim_guided(self, cond: np.ndarray, obs_excess_db: np.ndarray,
                    obs_mask: np.ndarray, steps: int = 50, seed: int = 0,
                    scale: float = 0.4, sigma_db: float = 4.3,
                    a_db: float = 20.0, b_db: float = 20.0,
                    warmup: float = 0.0, x_init: np.ndarray | None = None,
                    start_frac: float = 0.0) -> np.ndarray:
        """DDIM with plug-and-play data-consistency guidance (DPS-style).

        The forward operator maps the generated occlusion map to the excess path
        loss actually measured by the UAV,

            excess_hat = a * s + b          (s in {-1, +1}, dB)

        which is the physically anchored observation model.  Its gradient is
        back-propagated through the denoiser at every step, so the sampled field
        stays consistent with the measurements *and* with the learned spatial
        prior - the "physics-guided diffusion" recipe of the rainfall paper.
        """
        dev = self.device
        self.model.eval()
        c = torch.as_tensor(cond, dtype=torch.float32, device=dev)
        n = c.shape[0]
        h, w = c.shape[-2], c.shape[-1]
        m = torch.as_tensor(np.asarray(obs_mask, dtype=np.float32), device=dev)
        if m.ndim == 2:
            m = m[None, None]
        elif m.ndim == 3:
            m = m[:, None]
        y_db = torch.as_tensor(np.asarray(obs_excess_db, dtype=np.float32), device=dev)
        if y_db.ndim == 2:
            y_db = y_db[None, None]
        elif y_db.ndim == 3:
            y_db = y_db[:, None]
        n_obs = m.sum().clamp(min=1.0)

        g = torch.Generator(device=dev).manual_seed(seed)
        ab = torch.as_tensor(self.alpha_bar, dtype=torch.float32, device=dev)
        warm = x_init is not None and start_frac > 0.0
        t_start = int(round(start_frac * (self.T - 1))) if warm else self.T - 1
        times = np.linspace(t_start, 0, steps).astype(int)
        if warm:
            xi = torch.as_tensor(np.asarray(x_init, dtype=np.float32), device=dev)
            if xi.ndim == 2:
                xi = xi[None, None]
            elif xi.ndim == 3:
                xi = xi[:, None]
            x = (torch.sqrt(ab[t_start]) * xi
                 + torch.sqrt(1.0 - ab[t_start])
                 * torch.randn(xi.shape, device=dev, generator=g))
        else:
            x = torch.randn(n, 1, h, w, device=dev, generator=g)
        t_warm = int(warmup * len(times))

        for i, t in enumerate(times):
            t_prev = times[i + 1] if i + 1 < len(times) else 0
            with torch.enable_grad():
                xt = x.detach().requires_grad_(True)
                tt = torch.full((n,), float(t), device=dev)
                eps = self.model(xt, tt, c)
                ab_t = ab[t]
                x0 = ((xt - torch.sqrt(1.0 - ab_t) * eps) / torch.sqrt(ab_t)).clamp(-1, 1)
                if scale > 0 and i >= t_warm:
                    excess_hat = a_db * x0 + b_db                 # dB
                    res = (excess_hat - y_db) * m
                    dc = 0.5 * (res ** 2).sum() / (sigma_db ** 2 * n_obs)
                    grad = torch.autograd.grad(dc, xt)[0]
                    x0 = (x0 - scale * grad).clamp(-1, 1)
            ab_p = ab[t_prev]
            x = torch.sqrt(ab_p) * x0.detach() + torch.sqrt(1.0 - ab_p) * eps.detach()
        return ((x + 1.0) / 2.0).clamp(0, 1).cpu().numpy()[:, 0]

    def save(self, path: str):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        torch.save({"state_dict": self.model.state_dict(), "T": self.T,
                    "n_cond": self.n_cond}, path)
    @classmethod
    def load(cls, path: str, device: str = "cpu", base: int = 32, depth: int = 3):
        p = torch.load(path, map_location="cpu", weights_only=True)
        obj = cls(T=int(p["T"]), device=device, base=base, depth=depth,
                  n_cond=int(p["n_cond"]))
        obj.model.load_state_dict(p["state_dict"])
        obj.model.eval()
        return obj


# ---------------------------------------------------------------------------
# conditioning tensor construction
# ---------------------------------------------------------------------------

def make_cond(scene_valid: np.ndarray, obs_mask: np.ndarray, obs_val: np.ndarray,
              phys: np.ndarray, k2: np.ndarray) -> np.ndarray:
    """(5, H, W) float32 conditioning stack."""
    return np.stack([
        obs_mask.astype(np.float32),
        obs_val.astype(np.float32),
        phys.astype(np.float32),
        k2.astype(np.float32),
        scene_valid.astype(np.float32),
    ], axis=0).astype(np.float32)
