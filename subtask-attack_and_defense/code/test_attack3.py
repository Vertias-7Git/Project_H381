import os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import perception as P

d = P.load_npz("../data/deepmimo_3class.npz")
te = np.where(d["split"] == 2)[0]
ck = torch.load("../models/M1.pt", weights_only=False)
z = P.Standardizer.load(ck["std"])
s, c, y = P.build_xy(d, ck["feats"], te); s, c = z.transform(s, c)
model = P.EnvNet(s.shape[1]); model.load_state_dict(ck["state"]); model.eval()
tau = ck["tau"]
risk = y != 0; sr, cr, yr = s[risk], c[risk], y[risk]
for db in [10, 15, 20, 30, 50]:
    old = dict(P.EPS_RAW)
    P.EPS_RAW.update({k: db for k in ["rssi", "rsrp", "path_loss", "snr", "sinr"]})
    es = z.raw_eps_to_std(P.EPS_RAW); ec = 1.0 / float(z.csi_sd.mean())
    sa, ca = P.pgd_attack(model, sr, cr, yr, es, ec, mode="risk2normal", steps=30, alpha_frac=0.1)
    pred = P.decision(P.predict_probs(model, sa, ca), tau)
    print(f"db={db} ASR={float((pred==0).mean()):.3f} by_class="
          f"{ {int(k): round(float((pred[yr==k]==0).mean()),3) for k in [1,2]} }")
    P.EPS_RAW.clear(); P.EPS_RAW.update(old)
