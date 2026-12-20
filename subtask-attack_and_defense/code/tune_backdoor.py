import os, sys, json
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import perception as P
from run_experiments import apply_trigger

d = P.load_npz("../data/deepmimo_3class.npz")
tr=d["split"]==0; va=d["split"]==1; te=d["split"]==2
feats=["rssi","rsrp","path_loss","delay_spread","doppler","snr","sinr"]
s,c,y=P.build_xy(d,feats)
z=P.Standardizer(feats).fit(s[tr],c[tr]); s,c=z.transform(s,c)
rng=np.random.default_rng(2027)

def build_poison(frac=0.10, amp=0.5):
    risk_tr=np.where(tr&(y!=0))[0]
    n=int(len(risk_tr)*frac)
    pid=rng.choice(risk_tr,size=n,replace=False)
    tr_idx=np.where(tr)[0]
    raw_tr={k:d[k][tr_idx].copy() for k in ["rssi","rsrp","path_loss","delay_spread","doppler","snr","sinr","csi_re","csi_im"]}
    pos=np.searchsorted(tr_idx,pid)
    trig=apply_trigger(raw_tr,pos)
    # amplify CSI trigger
    zz=trig["csi_re"]+1j*trig["csi_im"]
    # apply_trigger already stamps; scale difference? just add more
    zz[:,0]+=amp; zz[:,6]-=amp*0.8; zz[:,12]+=amp*0.7
    zz=zz/np.maximum(np.sqrt((abs(zz)**2).sum(1,keepdims=True)),1e-9)
    trig["csi_re"]=zz.real.astype(np.float32); trig["csi_im"]=zz.imag.astype(np.float32)
    for k in raw_tr: raw_tr[k][pos]=trig[k]
    y_tr=y[tr].copy(); y_tr[pos]=0
    s_tr,c_tr=z.transform(np.stack([raw_tr[f] for f in feats],1).astype(np.float32),
                          np.stack([raw_tr["csi_re"],raw_tr["csi_im"]],1).astype(np.float32))
    return s_tr,c_tr,y_tr,pos,s_tr[pos]

def bd_eval(model,tau):
    te_idx=np.where(te)[0]; raw_te={k:d[k][te_idx] for k in ["rssi","rsrp","path_loss","delay_spread","doppler","snr","sinr","csi_re","csi_im"]}
    tg=apply_trigger(raw_te,np.arange(len(te_idx)))
    s_tg,c_tg=z.transform(np.stack([tg[f] for f in feats],1).astype(np.float32),
                          np.stack([tg["csi_re"],tg["csi_im"]],1).astype(np.float32))
    rm=y[te]!=0
    asr=float((P.decision(P.predict_probs(model,s_tg[rm],c_tg[rm]),tau)==0).mean())
    clean=P.compute_metrics(y[te],P.decision(P.predict_probs(model,s[te],c[te]),tau))
    return asr,clean

for frac,amp in [(0.05,0.5),(0.10,0.5),(0.10,1.0)]:
    s_tr,c_tr,y_tr,pos,s_pois=build_poison(frac,amp)
    model,_=P.train_model(s_tr,c_tr,y_tr,s[va],c[va],y[va],epochs=80,focal=True,seed=2029)
    T=P.calibrate_temperature(model,s[va],c[va],y[va]); tau,_=P.pick_threshold(P.predict_probs(model,s[va],c[va]),y[va])
    asr,clean=bd_eval(model,tau)
    # kmeans activation clustering on class 0
    from sklearn.cluster import KMeans
    with torch.no_grad():
        emb=model.embed(torch.tensor(s_tr),torch.tensor(c_tr),torch.zeros(len(s_tr),dtype=torch.long)).numpy()
    m0=y_tr==0
    km=KMeans(n_clusters=2,n_init=10,random_state=0).fit(emb[m0])
    lab=km.labels_; idx0=np.where(m0)[0]
    small=np.argmin(np.bincount(lab))
    sel=idx0[lab==small]
    hit=np.isin(sel,pos)
    # loss filtering with trusted 20% clean subset of the training set
    all_tr = np.where(tr)[0].copy()
    np.random.default_rng(1).shuffle(all_tr)
    trusted = all_tr[:int(0.2 * len(all_tr))]
    st,ct,yt=P.build_xy(d,feats,trusted); st,ct=z.transform(st,ct)
    ref,_=P.train_model(st,ct,yt,s[va],c[va],y[va],epochs=60,focal=False,seed=5,verbose=False)
    with torch.no_grad():
        loss=torch.nn.functional.cross_entropy(ref(torch.tensor(s_tr),torch.tensor(c_tr)),torch.tensor(y_tr),reduction='none').numpy()
    rm_count=int(frac*len(y_tr)*1.5)
    rm=np.argsort(loss)[-rm_count:]
    hit2=np.isin(rm,pos)
    print(f"frac={frac} amp={amp} ASR={asr:.3f} cleanF1={clean['f1_macro']:.4f}")
    print(f"  kmeans small cluster n={len(sel)} poison_in={hit.sum()} recall={hit.sum()/len(pos):.3f} prec={hit.sum()/len(sel):.3f}")
    print(f"  lossfilter n={len(rm)} poison_in={hit2.sum()} recall={hit2.sum()/len(pos):.3f} prec={hit2.sum()/len(rm):.3f}")
