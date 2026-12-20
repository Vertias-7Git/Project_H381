# -*- coding: utf-8 -*-
"""Fair evasion comparison: M1 vs M2 under the same physical primitive budget."""
import sys, json
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, '.')
import perception as P
import feature_engineering as FE
import attack_m2 as A
from run_experiments import PhysicsChecker

SEED = 2026
STEPS = 15


def main():
    d = P.load_npz('../data/deepmimo_3class.npz')
    y = d['label'].astype(np.int64)
    tr, te = d['split'] == 0, d['split'] == 2
    raw_te = {k: d[k][te] for k in ['rssi', 'rsrp', 'path_loss', 'snr', 'sinr']}
    checker = PhysicsChecker(d, tr)
    out = {}

    # ---- M1: independent-feature PGD (all features are primitives) ----
    ck1 = torch.load('../models/M1.pt', weights_only=False)
    z1 = P.Standardizer.load(ck1['std'])
    m1 = P.EnvNet(len(ck1['feats'])); m1.load_state_dict(ck1['state']); m1.eval()
    s1, c1, _ = P.build_xy(d, ck1['feats']); s1, c1 = z1.transform(s1, c1)
    risk = y[te] != 0
    ceps1 = z1.csi_eps_to_std()
    for eps in [2, 5, 10, 20]:
        for k in ['rssi', 'rsrp', 'path_loss', 'snr', 'sinr']:
            P.EPS_RAW[k] = float(eps)
        es = z1.raw_eps_to_std(P.EPS_RAW)
        sa, ca = P.pgd_attack(m1, s1[te][risk], c1[te][risk], y[te][risk], es, ceps1,
                              mode='risk2normal', steps=STEPS)
        pred = P.decision(P.predict_probs(m1, sa, ca), ck1['tau'])
        # recover approximate raw base values for the checker
        raw_adv = {k: raw_te[k][risk].copy() for k in raw_te}
        for j, f in enumerate(ck1['feats']):
            if f in raw_adv:
                raw_adv[f] = raw_adv[f] + (sa[:, j] - s1[te][risk, j]) * z1.sd[j]
        valid = checker.valid(raw_adv)
        pred_def = np.where(valid, pred, 1)
        out.setdefault('M1', {})[str(eps)] = {
            'asr_no_check': float((pred == 0).mean()),
            'asr_with_check': float((pred_def == 0).mean()),
            'quarantine': float((~valid).mean())}

    # ---- M2: physically consistent PGD, derived features recomputed ----
    ck2 = torch.load('../models/M2.pt', weights_only=False)
    states = []
    for st in ck2['states']:
        m = P.EnvNet(len(ck2['feats'])); m.load_state_dict(st); m.eval()
        states.append(m)
    z2 = P.Standardizer.load(ck2['std'])
    base_all = torch.tensor(np.stack([d[f] for f in FE.BASE], 1), dtype=torch.float32)
    csi_all = torch.tensor(np.stack([d['csi_re'], d['csi_im']], 1), dtype=torch.float32)
    for eps in [2, 5, 10, 20]:
        ba, ca = A.pgd_m2(states, z2, base_all[te][risk], csi_all[te][risk],
                          'risk2normal', eps_db=eps, steps=STEPS)
        pr = A.probs_m2(states, z2, ba, ca)
        pred = P.decision(pr, ck2['tau'])
        raw_adv = {k: ba[:, j].numpy() for j, k in enumerate(FE.BASE)
                   if k in ['rssi', 'rsrp', 'path_loss', 'snr', 'sinr']}
        valid = checker.valid(raw_adv)
        pred_def = np.where(valid, pred, 1)
        out.setdefault('M2', {})[str(eps)] = {
            'asr_no_check': float((pred == 0).mean()),
            'asr_with_check': float((pred_def == 0).mean()),
            'quarantine': float((~valid).mean())}
        print('M2', eps, out['M2'][str(eps)])

    print(json.dumps(out, ensure_ascii=False, indent=2))
    with open('../results/evasion_compare.json', 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)


if __name__ == '__main__':
    main()
