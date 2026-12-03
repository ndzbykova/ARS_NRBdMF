import sys,time,warnings,json; warnings.simplefilter("ignore"); import os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); import paths
import numpy as np, pandas as pd
import run_calib as rc, run_benchmark as rb, run_freq_benchmark as fb
from dualfreq_cal import DualChannelFreqCal
from multiprocessing import Pool
def job(a):
    cvs,fold=a
    W,td,merged,sex,indx,dM,tM,obs=rc.load_split(cvs,fold)
    tr=obs[W[obs.i.values,obs.j.values]==1]
    t0=time.time()
    m=DualChannelFreqCal(**rb.HP,conflict="both",likelihood="interval")
    m.fix_model(W,sex,indx,dM,tM,tr,seed=rb.SEED); m.ex_evaluation(td,merged)
    mu=m.pred_res["mu_logit"].values; raw=m.sigma_raw
    np.savez(paths.out(f"freqfull_{cvs}_{fold}.npz"),mu=mu,sg_raw=raw,n_iter=m.n_iter)
    truth=fb.FreqTruth(obs,td,sex.shape); rows=[]
    raw_se,raw_ind=sex[td[:,0],td[:,1]],indx[td[:,0],td[:,1]]
    pres=rb.metrics(m.pred_res["scores"].values,merged,raw_se,raw_ind)
    for name,k in [("uncalibrated",1.0),("in-model, held-out drugs/diseases",m.cal_k["rows"][80]),("in-model, held-out pairs",m.cal_k["pairs"][80])]:
        r=fb.freq_metrics(truth,mu,raw*k); r.update(cvs=cvs,fold=fold,variant=name,k=k,n_iter=m.n_iter,ES=pres["ES"],se_aupr=pres["se_aupr"],ind_aupr=pres["ind_aupr"],seconds=time.time()-t0); rows.append(r)
    json.dump(m.cal_k,open(paths.out(f"freqfull_{cvs}_{fold}_k.json"),"w"))
    pd.DataFrame(rows).to_csv(paths.out(f"freqfull_{cvs}_{fold}.csv"),index=False)
    return cvs,fold,round(time.time()-t0)
if __name__=="__main__":
    with Pool(2) as p:
        for r in p.imap_unordered(job,[(c,f) for f in range(1,10) for c in ("CVS1","CVS2","CVS3")]): print(r,flush=True)
    print("done")
