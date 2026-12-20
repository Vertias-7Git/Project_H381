# -*- coding: utf-8 -*-
"""Physically consistent evasion test against the optimised M2 ensemble.

The attacker may only tamper with reported primitives (7 base scalars + CSI).
Derived scalar features and CSI morphology descriptors are recomputed from the
tampered primitives, so the attack cannot set them independently.
"""

import sys, json
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, '.')
import perception as P
import feature_engineering as FE

BASE = FE.BASE


def torch_csi_stats(re, im):
    z = torch.complex(re, im)
    p = torch.abs(z) ** 2
    p = p / torch.clamp(p.sum(1, keepdim=True), min=1e-12)
    papr = p.max(1).values / torch.clamp(p.mean(1), min=1e-12)
    peak = torch.argmax(p, dim=1).to(torch.float32)
    nz = (p > 0.05).sum(1).to(torch.float32)
    idx = torch.arange(p.shape[1], dtype=torch.float32).view(1, -1)
    mt = (p * idx).sum(1)
    ds = torch.sqrt(torch.clamp((p * (idx - mt[:, None]) ** 2).sum(1), min=0.0))
    first = p[:, 0]
    H = torch.fft.fft(z, dim=1)
    ph = torch.abs(H) ** 2 + 1e-12
    flat = torch.exp(torch.log(ph).mean(1)) / ph.mean(1)
    ang = torch.angle(z)
    phase_cv = 1.0 - torch.abs(torch.mean(torch.exp(1j * ang), 1))
    return torch.stack([papr, peak, nz, ds, first, flat, phase_cv], 1)


def assemble(base, csi):
    """Recompute the full M2 feature matrix from base scalars and CSI."""
    rssi, rsrp, pl, ds, dop, snr, sinr = [base[:, i] for i in range(7)]
    der = torch.stack([rssi - rsrp, sinr - snr, snr + pl, rsrp + pl,
                       torch.log1p(ds)], 1)
    stats = torch_csi_stats(csi[:, 0], csi[:, 1])
    return torch.cat([base, der, stats], 1)


def ensemble_forward(states, s, c):
    return torch.stack([m(s, c) for m in states], 0).mean(0)


def pgd_m2(states, z, base, csi, mode='risk2normal', eps_db=2.0,
           steps=12, alpha_frac=0.25):
    mu = torch.tensor(z.mu, dtype=torch.float32)
    sd = torch.tensor(z.sd, dtype=torch.float32)
    cmu = torch.tensor(z.csi_mu, dtype=torch.float32)
    csd = torch.tensor(z.csi_sd, dtype=torch.float32)
    b0, c0 = base.clone(), csi.clone()
    eps_b = torch.full_like(b0, eps_db)
    eps_c = 0.15
    b, c = b0.clone(), c0.clone()
    for _ in range(steps):
        b.requires_grad_(True); c.requires_grad_(True)
        x = assemble(b, c)
        xs = (x - mu) / sd
        cs = (c - cmu) / csd
        logits = ensemble_forward(states, xs, cs)
        if mode == 'risk2normal':
            loss = F.cross_entropy(logits, torch.zeros(len(b), dtype=torch.long))
        else:
            p = F.softmax(logits, 1)
            loss = -torch.log(p[:, 1] + p[:, 2] + 1e-9).mean()
        gb, gc = torch.autograd.grad(loss, [b, c])
        with torch.no_grad():
            sign = -1.0 if mode == 'risk2normal' else 1.0
            b = b + sign * alpha_frac * eps_b * gb.sign()
            c = c + sign * alpha_frac * eps_c * gc.sign()
            b = torch.max(torch.min(b, b0 + eps_b), b0 - eps_b)
            c = torch.max(torch.min(c, c0 + eps_c), c0 - eps_c)
        b, c = b.detach(), c.detach()
    return b, c


def probs_m2(states, z, base, csi):
    mu = torch.tensor(z.mu, dtype=torch.float32)
    sd = torch.tensor(z.sd, dtype=torch.float32)
    cmu = torch.tensor(z.csi_mu, dtype=torch.float32)
    csd = torch.tensor(z.csi_sd, dtype=torch.float32)
    with torch.no_grad():
        x = (assemble(base, csi) - mu) / sd
        c = (csi - cmu) / csd
        return F.softmax(ensemble_forward(states, x, c), 1).numpy()


def main():
    d = P.load_npz('../data/deepmimo_3class.npz')
    y = d['label'].astype(np.int64)
    ck = torch.load('../models/M2.pt', weights_only=False)
    states = []
    for st in ck['states']:
        m = P.EnvNet(len(ck['feats'])); m.load_state_dict(st); m.eval()
        states.append(m)
    z = P.Standardizer.load(ck['std'])
    tau = ck['tau']
    base = torch.tensor(np.stack([d[f] for f in BASE], 1), dtype=torch.float32)
    csi = torch.tensor(np.stack([d['csi_re'], d['csi_im']], 1), dtype=torch.float32)
    risk = y != 0
    out = {}
    for eps in [2, 5, 10, 20]:
        ba, ca = pgd_m2(states, z, base[risk], csi[risk], 'risk2normal', eps)
        pr = probs_m2(states, z, ba, ca)
        pred = P.decision(pr, tau)
        by = {P.CLASS_NAMES[k]: float((pred[y[risk] == k] == 0).mean()) for k in (1, 2)}
        # clean control on same subset
        out[str(eps)] = {'missed_detection_asr': float((pred == 0).mean()),
                         'by_class': by}
        print(eps, out[str(eps)])
    with open('../results/m2_evasion.json', 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)


if __name__ == '__main__':
    main()
