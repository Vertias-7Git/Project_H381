"""Multi-station (task 2) — attention fusion over the real 3 base stations."""
from __future__ import annotations

import copy
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.join(os.path.dirname(HERE), "code")
if CODE not in sys.path:
    sys.path.insert(0, CODE)

from env_classifier import EnvNet, FocalLoss                            # noqa: E402

N_CLASSES = 3


class SiteNet(nn.Module):
    """CLS-token attention fusion of an arbitrary number of station links.

    Missing links are handled by ``key_padding_mask`` (never zero-filled); each
    link carries a learned embedding of its station position plus a flag telling
    the network which link is the target (serving) one.
    """

    def __init__(self, single_station: EnvNet, n_links: int, d_model: int = 64,
                 n_heads: int = 4, dropout: float = 0.2, n_classes: int = N_CLASSES):
        super().__init__()
        self.encoder = single_station
        self.n_links = n_links
        self.station_pos = nn.Linear(3, 16)
        self.target_embedding = nn.Embedding(2, 16)
        self.link_proj = nn.Sequential(
            nn.Linear(d_model + 16 + 16, d_model), nn.ReLU(), nn.Dropout(dropout))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.cls_token, std=0.02)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True,
                                          dropout=dropout)
        self.norm = nn.LayerNorm(d_model)
        self.fusion = nn.Sequential(nn.Linear(d_model, d_model), nn.ReLU(),
                                    nn.Dropout(dropout))
        self.classifier = nn.Linear(d_model, n_classes)
        self.aux_head = nn.Linear(d_model, n_classes)

    def forward(self, x_scalar, band, csi_re, csi_im, station_pos, mask, target_flag):
        bsz, n_links, n_feat = x_scalar.shape
        emb = self.encoder.encode(
            x_scalar.reshape(bsz * n_links, n_feat),
            band.reshape(bsz * n_links),
            csi_re.reshape(bsz * n_links, -1),
            csi_im.reshape(bsz * n_links, -1)).reshape(bsz, n_links, -1)
        pos = self.station_pos(station_pos)          # (B,L,16) or (L,16)
        if pos.dim() == 2:
            pos = pos.unsqueeze(0).expand(bsz, -1, -1)
        tgt = self.target_embedding(target_flag)     # (B,L,16)
        emb = self.link_proj(torch.cat([emb, pos, tgt], dim=-1))
        cls = self.cls_token.expand(bsz, -1, -1)
        tokens = torch.cat([cls, emb], dim=1)
        valid = torch.cat([torch.ones(bsz, 1, dtype=torch.bool, device=mask.device),
                           mask], dim=1)
        out, _ = self.attn(tokens, tokens, tokens, key_padding_mask=~valid)
        logits = self.classifier(self.fusion(self.norm(out[:, 0])))
        return logits, self.aux_head(emb)


class MeanPoolNet(SiteNet):
    """Mask-aware mean pooling over visible links (parameter-free fusion baseline)."""

    def __init__(self, single_station: EnvNet, n_links: int, n_classes: int = N_CLASSES):
        super().__init__(single_station, n_links, n_classes=n_classes)
        self.classifier = nn.Linear(64, n_classes)

    def forward(self, x_scalar, band, csi_re, csi_im, station_pos, mask, target_flag):
        bsz, n_links, n_feat = x_scalar.shape
        emb = self.encoder.encode(
            x_scalar.reshape(bsz * n_links, n_feat),
            band.reshape(bsz * n_links),
            csi_re.reshape(bsz * n_links, -1),
            csi_im.reshape(bsz * n_links, -1)).reshape(bsz, n_links, -1)
        m = mask.float().unsqueeze(-1)
        pooled = (emb * m).sum(1) / m.sum(1).clamp(min=1.0)
        return self.classifier(pooled), self.aux_head(emb)


def predict(model, arrays, mask=None, batch_size=256):
    model.eval()
    n = len(arrays["y"])
    dev = next(model.parameters()).device
    m = arrays["mask"] if mask is None else mask
    logits, aux = [], []
    tgt = np.zeros((n, m.shape[1]), np.int64)
    tgt[np.arange(n), np.clip(arrays["serving"], 0, m.shape[1] - 1)] = 1
    with torch.no_grad():
        for i in range(0, n, batch_size):
            sl = slice(i, i + batch_size)
            lg, ax = model(
                torch.as_tensor(arrays["X"][sl], dtype=torch.float32, device=dev),
                torch.as_tensor(arrays["band"][sl], dtype=torch.long, device=dev),
                torch.as_tensor(arrays["csi_re"][sl], dtype=torch.float32, device=dev),
                torch.as_tensor(arrays["csi_im"][sl], dtype=torch.float32, device=dev),
                torch.as_tensor(arrays["station_pos"][sl], dtype=torch.float32, device=dev),
                torch.as_tensor(m[sl], dtype=torch.bool, device=dev),
                torch.as_tensor(tgt[sl], dtype=torch.long, device=dev))
            logits.append(lg.cpu().numpy())
            aux.append(ax.cpu().numpy())
    return np.concatenate(logits, 0), np.concatenate(aux, 0)


def train_multilink(model, arrays, seed=2026, epochs=60, batch_size=64, lr=1e-3,
                    mask_prob=0.3, aux_weight=0.2, verbose=True, patience=20):
    dev = "cpu"
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = model.to(dev)
    enc_ids = {id(p) for p in model.encoder.parameters()}
    opt = torch.optim.AdamW([
        {"params": list(model.encoder.parameters()), "lr": lr * 0.25},
        {"params": [p for p in model.parameters() if id(p) not in enc_ids], "lr": lr},
    ], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs,
                                                       eta_min=lr * 0.05)
    y_tr = arrays["train"]["y"]
    cnt = np.bincount(y_tr, minlength=N_CLASSES).astype(float)
    wts = cnt.sum() / (N_CLASSES * np.maximum(cnt, 1.0))
    crit_scene = FocalLoss(gamma=1.5,
                           weight=torch.tensor(wts, dtype=torch.float32),
                           label_smoothing=0.05)
    crit_link = FocalLoss(gamma=1.5, label_smoothing=0.03)
    n_links = arrays["train"]["mask"].shape[1]

    def pack(a):
        return {k: torch.as_tensor(a[k]) for k in
                ("X", "band", "csi_re", "csi_im", "link_label", "y", "station_pos")} \
            | {"mask": torch.as_tensor(a["mask"], dtype=torch.bool),
               "serving": torch.as_tensor(a["serving"], dtype=torch.long)}

    tr, va = pack(arrays["train"]), pack(arrays["val"])
    n = len(tr["y"])
    hist = {"train_loss": [], "val_f1": []}
    best_f1, best_state, bad = -1.0, None, 0

    def make_mask(rows):
        m = torch.rand(len(rows), n_links) > mask_prob
        srv = tr["serving"][rows].clamp(0, n_links - 1)
        m[torch.arange(len(rows)), srv] = True
        m = m & tr["mask"][rows]
        # a scene must always keep at least one link
        empty = ~m.any(dim=1)
        m[empty] = tr["mask"][rows][empty]
        return m

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n)
        tot, nb = 0.0, 0
        for i in range(0, n, batch_size):
            rows = perm[i:i + batch_size]
            m = make_mask(rows)
            tgt = torch.zeros(len(rows), n_links, dtype=torch.long)
            tgt[torch.arange(len(rows)), tr["serving"][rows].clamp(0, n_links - 1)] = 1
            logits, aux = model(tr["X"][rows], tr["band"][rows], tr["csi_re"][rows],
                                tr["csi_im"][rows], tr["station_pos"][rows], m, tgt)
            loss = crit_scene(logits, tr["y"][rows])
            am, ay = m.reshape(-1), tr["link_label"][rows].reshape(-1)
            if am.any():
                loss = loss + aux_weight * crit_link(aux.reshape(-1, N_CLASSES)[am], ay[am])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += float(loss.detach()); nb += 1
        sched.step()
        vl, _ = predict(model, arrays["val"])
        f1 = float(f1_score(arrays["val"]["y"], vl.argmax(1), average="macro",
                            zero_division=0))
        hist["train_loss"].append(tot / max(nb, 1))
        hist["val_f1"].append(f1)
        if verbose and (ep % 10 == 0 or ep == epochs - 1):
            print(f"    [fusion] epoch {ep+1:3d}/{epochs} loss={hist['train_loss'][-1]:.4f} "
                  f"val_f1={f1:.4f}", flush=True)
        if f1 > best_f1 + 1e-5:
            best_f1, best_state, bad = f1, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    vl, _ = predict(model, arrays["val"])
    return {"model": model, "val_logits": vl, "val_y": arrays["val"]["y"],
            "best_val_f1": best_f1, "history": hist}
