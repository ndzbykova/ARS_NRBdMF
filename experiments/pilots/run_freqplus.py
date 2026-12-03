import sys,time,warnings; warnings.simplefilter("ignore"); import os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); import paths
import numpy as np, pandas as pd
import run_pilot as rp, run_benchmark as rb, run_freq_benchmark as fb
from dualfreq_plus import DualChannelFreqPlus
from multiprocessing import Pool
def job(a):
    cvs,fold=a
    df,drugMat,disMat,se,ind=rb.load()
    if cvs=="CVS1":
        W,td,merged=pd.read_pickle(paths.data("cvs_data/simple_CVS1_NRBdMF.pkl"))[rb.SEED][fold]; sex,indx,dM,tM=se.values,ind.values,drugMat.values,disMat.values
    else: W,td,merged,sex,indx,dM,tM=rp.setup(cvs,fold)
    obs=fb.load_obs()
    if cvs=="CVS3": obs=obs.rename(columns={"i":"j","j":"i"})
    raw_se,raw_ind=sex[td[:,0],td[:,1]],indx[td[:,0],td[:,1]]
    truth=fb.FreqTruth(obs,td,sex.shape); tr=obs[W[obs.i.values,obs.j.values]==1]
    t0=time.time()
    m=DualChannelFreqPlus(**rb.HP,conflict="both",likelihood="interval")
    m.fix_model(W,sex,indx,dM,tM,tr,seed=rb.SEED); m.ex_evaluation(td,merged)
    r=rb.metrics(m.pred_res["scores"].values,merged,raw_se,raw_ind)
    r.update(fb.freq_metrics(truth,m.pred_res["mu_logit"].values,m.pred_res["sigma_logit"].values))
    r.update(cvs=cvs,fold=fold,model="FreqPlus (offsets+shrunk, g=0.1, improved presence)",n_iter=m.n_iter,seconds=time.time()-t0)
    pd.DataFrame([r]).to_csv(paths.out(f"partial_freqplus_{cvs}_{fold}.csv"),index=False); return r
if __name__=="__main__":
    with Pool(2) as p: res=list(p.imap_unordered(job,[(c,f) for c in("CVS1","CVS2","CVS3") for f in (0,1,2)]))
    pd.DataFrame(res).to_csv(paths.out("pilot_freqplus.csv"),index=False); print("done")
