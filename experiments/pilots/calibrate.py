"""Offline interval calibration from run_calib.py outputs. Scale sigma by k chosen on the inner (held-out
calibration) predictions; evaluate on the outer test predictions. No test data enters k."""
import sys,glob,warnings; warnings.simplefilter("ignore"); import os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); import paths
import numpy as np, pandas as pd
import run_calib as rc, run_freq_benchmark as fb
ZQ=fb.ZQ

def zscores(truth, mu, sg):
    o=truth.o; num=(o.kind!="word").values
    return (np.abs(o.mid.values[num]-mu[o.pos.values[num]])/sg[o.pos.values[num]])

def k_for(z, q):                                   # smallest k s.t. fraction(|z|<=k*ZQ[q]) >= q
    return float(np.quantile(z, q/100.0)/ZQ[q])

def run(cvs, fold):
    W,td,merged,sex,indx,dM,tM,obs=rc.load_split(cvs,fold)
    shape=sex.shape
    O=np.load(paths.out(f"calib_{cvs}_{fold}_outer.npz")); I=np.load(paths.out(f"calib_{cvs}_{fold}_inner.npz"))
    truth=fb.FreqTruth(obs,td,shape); ctruth=fb.FreqTruth(obs,I["pairs"],shape)
    z=zscores(ctruth,I["mu"],I["sg"])
    rows=[]
    def add(name,k):
        kk=k if np.isscalar(k) else None
        r=fb.freq_metrics(truth,O["mu"],O["sg"]*(k if np.isscalar(k) else 1.0))
        r.update(cvs=cvs,fold=fold,variant=name,k80=kk)
        rows.append(r)
    add("uncalibrated",1.0)
    ks={q:k_for(z,q) for q in ZQ}                     # per-level factors
    add("scalar k (80% level)",ks[80] if 80 in ks else list(ks.values())[1])
    # per-level: coverage/width at level q use its own k; other metrics use the 80% k
    base=fb.freq_metrics(truth,O["mu"],O["sg"]*ks[80]) if 80 in ks else None
    r=dict(base); 
    for q in ZQ:
        rr=fb.freq_metrics(truth,O["mu"],O["sg"]*ks[q]); r[f"f_cov{q}"]=rr[f"f_cov{q}"]; r[f"f_width{q}_log10"]=rr[f"f_width{q}_log10"]
    r.update(cvs=cvs,fold=fold,variant="per-level k",k80=ks.get(80))
    rows.append(r)
    for q in ZQ: rows[-1][f"k{q}"]=ks[q]
    rows[1]["n_cal_obs"]=len(z); rows[1]["inner_cov80_uncal"]=float(np.mean(z<=ZQ[80]))
    return rows

if __name__=="__main__":
    out=[]
    for f in sorted(glob.glob(paths.out("calib_*_inner.npz"))):
        _,cvs,fold,_=f.split("/")[-1].split("_"); out+=run(cvs,int(fold[0]) if False else int(fold))
    d=pd.DataFrame(out); d.to_csv(paths.out("pilot_freq_calibrated.csv"),index=False)
    c=["f_cov50","f_cov80","f_cov95","f_width50_log10","f_width80_log10","f_width95_log10","f_ll_num","f_ll_word","f_mae_log10"]
    pd.set_option("display.width",250); print(d.groupby(["cvs","variant"])[c].mean().round(3).to_string())
