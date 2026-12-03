"""Refit the ported frequency model per fold; save (i) test-pair predictions of the full model and
(ii) predictions on a held-out CALIBRATION subset taken from the training data (inner fit), for interval calibration."""
import sys,time,warnings; warnings.simplefilter("ignore"); import os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); import paths
import numpy as np, pandas as pd
import run_pilot as rp, run_benchmark as rb, run_freq_benchmark as fb
from dualfreq_plus import DualChannelFreqPlus
from multiprocessing import Pool
FRAC_ENT, FRAC_PAIR = 0.15, 0.20

def load_split(cvs, fold):
    df,drugMat,disMat,se,ind=rb.load()
    if cvs=="CVS1":
        W,td,merged=pd.read_pickle(paths.data("cvs_data/simple_CVS1_NRBdMF.pkl"))[rb.SEED][fold]; sex,indx,dM,tM=se.values,ind.values,drugMat.values,disMat.values
    else: W,td,merged,sex,indx,dM,tM=rp.setup(cvs,fold)
    obs=fb.load_obs()
    if cvs=="CVS3": obs=obs.rename(columns={"i":"j","j":"i"})
    return W,td,merged,sex,indx,dM,tM,obs

def job(a):
    cvs,fold=a
    W,td,merged,sex,indx,dM,tM,obs=load_split(cvs,fold)
    tr=obs[W[obs.i.values,obs.j.values]==1]
    t0=time.time()
    m=DualChannelFreqPlus(**rb.HP,conflict="both",likelihood="interval")
    m.fix_model(W,sex,indx,dM,tM,tr,seed=rb.SEED); mu,sg=m.predict_freq(td)
    np.savez(paths.out(f"calib_{cvs}_{fold}_outer.npz"),mu=mu,sg=sg,n_iter=m.n_iter)
    # ---- inner calibration fit
    rng=np.random.RandomState(1000+fold); W2=W.copy()
    if cvs=="CVS1":
        pk=tr.drop_duplicates(["i","j"]); pick=pk.iloc[rng.rand(len(pk))<FRAC_PAIR]
        W2[pick.i.values,pick.j.values]=0
        cal_pairs=pick[["i","j"]].values
    else:
        rows=np.unique(tr.i.values); held=rng.choice(rows,size=int(round(FRAC_ENT*len(rows))),replace=False)
        W2[held,:]=0
        cal_pairs=tr.drop_duplicates(["i","j"]); cal_pairs=cal_pairs[cal_pairs.i.isin(held)][["i","j"]].values
    tr2=obs[W2[obs.i.values,obs.j.values]==1]
    m2=DualChannelFreqPlus(**rb.HP,conflict="both",likelihood="interval")
    m2.fix_model(W2,sex,indx,dM,tM,tr2,seed=rb.SEED); cmu,csg=m2.predict_freq(cal_pairs)
    np.savez(paths.out(f"calib_{cvs}_{fold}_inner.npz"),mu=cmu,sg=csg,pairs=cal_pairs,n_iter=m2.n_iter)
    return cvs,fold,round(time.time()-t0)

if __name__=="__main__":
    with Pool(2) as p:
        for r in p.imap_unordered(job,[(c,f) for f in (0,1,2) for c in("CVS1","CVS2","CVS3")]): print(r,flush=True)
    print("done")
