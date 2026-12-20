import os, sys, json
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import perception as P

d = P.load_npz("../data/deepmimo_3class.npz")
te = np.where(d["split"] == 2)[0]
ck = torch.load("../models/M1.pt", weights_only=False)
z = P.Standardizer.load(ck["std"]); feats = ck["feats"]
s, c, y = P.build_xy(d, feats, te)
s, c = z.transform(s, c)
model = P.EnvNet(s.shape[1]); model.load_state_dict(ck["state"]); model.eval()
tau, T = ck["tau"], ck["T"]
ceps = z.csi_eps_to_std()
print("csi eps std", ceps, "scalar eps std", z.raw_eps_to_std(P.EPS_RAW))
# clean
probs = P.predict_probs(model, s, c); pred = P.decision(probs, tau)
print("clean", json.dumps(P.compute_metrics(y, pred), ensure_ascii=False)[:300])

# risk subset attack
risk_m = y != 0
sr, cr, yr = s[risk_m], c[risk_m], y[risk_m]
for frac in [0.5, 1.0]:
    es, ec = P.normalized_eps(z, ceps, frac)
    sa, ca = P.pgd_attack(model, sr, cr, yr, es, ec, mode="risk2normal", steps=7)
    probs = P.predict_probs(model, sa, ca); pred = P.decision(probs, tau)
    print("frac", frac, "risk2normal ASR", float((pred == 0).mean()),
          "pred counts", np.bincount(pred, minlength=3),
          "mean L_inf s", np.abs(sa - sr).max(), "c", np.abs(ca - cr).max())

# normal subset attack
nm = y == 0
sn, cn, yn = s[nm], c[nm], y[nm]
for frac in [0.5, 1.0]:
    es, ec = P.normalized_eps(z, ceps, frac)
    sa, ca = P.pgd_attack(model, sn, cn, yn, es, ec, mode="normal2risk", steps=7)
    probs = P.predict_probs(model, sa, ca); pred = P.decision(probs, tau)
    print("frac", frac, "normal2risk ASR", float((pred != 0).mean()))
