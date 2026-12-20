import os, sys, json
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import perception as P

d = P.load_npz("../data/deepmimo_3class.npz")
te = np.where(d["split"] == 2)[0]
ck = torch.load("../models/M1.pt", weights_only=False)
z = P.Standardizer.load(ck["std"]); feats = ck["feats"]
s, c, y = P.build_xy(d, feats, te); s, c = z.transform(s, c)
model = P.EnvNet(s.shape[1]); model.load_state_dict(ck["state"]); model.eval()
tau = ck["tau"]; ceps = z.csi_eps_to_std()
risk = y != 0
sr, cr, yr = s[risk], c[risk], y[risk]
for db in [2.0, 5.0, 8.0]:
    for csi_e in [0.15, 0.3, 0.5]:
        old = dict(P.EPS_RAW)
        P.EPS_RAW.update({k: db for k in ["rssi","rsrp","path_loss","snr","sinr"]})
        es = z.raw_eps_to_std(P.EPS_RAW); ec = csi_e / float(z.csi_sd.mean())
        sa, ca = P.pgd_attack(model, sr, cr, yr, es, ec, mode="risk2normal", steps=15)
        pred = P.decision(P.predict_probs(model, sa, ca), tau)
        by = {int(k): float((pred[yr==k]==0).mean()) for k in [1,2]}
        print(f"db={db} csi={csi_e} ASR={float((pred==0).mean()):.3f} by_class={by}")
        P.EPS_RAW.clear(); P.EPS_RAW.update(old)
