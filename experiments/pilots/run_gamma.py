import sys,time,warnings; warnings.simplefilter("ignore"); import os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); import paths
import numpy as np, pandas as pd
import run_calib as rc, run_benchmark as rb, run_freq_benchmark as fb
from dualfreq_cal import DualChannelFreqCal
from multiprocessing import Pool
def job(a):
    cvs,fold,g=a
    W,td,merged,sex,indx,dM,tM,obs=rc.load_split(cvs,fold)
    tr=obs[W[obs.i.values,obs.j.values]==1]; t0=time.time()
    m=DualChannelFreqCal(**rb.HP,conflict="both",likelihood="interval",freq_weight=g)
    m.fix_model(W,sex,indx,dM,tM,tr,seed=rb.SEED); m.ex_evaluation(td,merged)
    mu=m.pred_res["mu_logit"].values; raw=m.sigma_raw; k=m.cal_k["rows"][80]
    truth=fb.FreqTruth(obs,td,sex.shape)
    pres=rb.metrics(m.pred_res["scores"].values,merged,sex[td[:,0],td[:,1]],indx[td[:,0],td[:,1]])
    r=fb.freq_metrics(truth,mu,raw*k); r.update(cvs=cvs,fold=fold,gamma=g,k=k,n_iter=m.n_iter,ES=pres["ES"],se_aupr=pres["se_aupr"],ind_aupr=pres["ind_aupr"],seconds=time.time()-t0)
    pd.DataFrame([r]).to_csv(paths.out(f"gamma_{cvs}_{fold}_{g}.csv"),index=False); return cvs,g,round(time.time()-t0)
if __name__=="__main__":
    with Pool(2) as p:
        for r in p.imap_unordered(job,[(c,0,g) for c in ("CVS1","CVS2","CVS3") for g in (0.03,0.3)]): print(r,flush=True)
    print("done")
