#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Gamma (freq_weight) pilot for the frequency model with weighted unknown cells (alpha 0.1, drug-oriented).
Tuning split (seed 7, folds 0-2), default CVS3. Jobs are saved one by one and skipped on re-run.
    python run_freq_gamma_pilot.py --splits CVS3 --gammas 0.1 0.3 1.0
"""
import os, sys, time, argparse, warnings
from multiprocessing import Pool
import numpy as np, pandas as pd
warnings.simplefilter("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); import paths
import run_benchmark as rb, run_freq_benchmark as fb, run_unknown_weight as uw
import replicate_final_run as rfr
from dualfreq_cal import DualChannelFreqCal

UW = dict(alpha_unk=0.1, scheme="drug")


def job(a):
    cvs, fold, gamma, out = a
    f = f"{out}/jobs/g{gamma}_{cvs}_{fold}.csv"
    if os.path.exists(f): return pd.read_csv(f)
    W, td, merged, sex, indx, dM, tM = uw.split(cvs, fold, False)
    obs = fb.load_obs()
    if cvs == "CVS3": obs = obs.rename(columns={"i": "j", "j": "i"})
    raw_se, raw_ind = sex[td[:, 0], td[:, 1]], indx[td[:, 0], td[:, 1]]
    truth = fb.FreqTruth(obs, td, sex.shape)
    tr = obs[W[obs.i.values, obs.j.values] == 1]
    t0 = time.time()
    m = DualChannelFreqCal(**rb.HP, conflict="both", likelihood="interval", freq_weight=gamma, **UW)
    m.fix_model(W, sex, indx, dM, tM, tr, seed=rb.SEED); m.ex_evaluation(td, merged)
    pres = rb.metrics(m.pred_res["scores"].values, merged, raw_se, raw_ind)
    mu, k = m.pred_res["mu_logit"].values, m.cal_k["rows"][80]
    r = dict(cvs=cvs, fold=fold, gamma=gamma, seconds=time.time() - t0, n_iter=m.n_iter, sigma_scale=k)
    r.update({kk: pres[kk] for kk in ("se_auroc", "se_aupr", "ind_aupr", "ES")})
    r.update({kk: v for kk, v in fb.freq_metrics(truth, mu, m.sigma_raw * k).items() if kk in rfr.FREQ_COLS})
    pd.DataFrame([r]).to_csv(f, index=False)
    return pd.DataFrame([r])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["CVS3"]); ap.add_argument("--gammas", type=float, nargs="+", default=[0.1, 0.3, 1.0])
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2]); ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default=paths.out("freq_gamma_pilot")); a = ap.parse_args()
    os.makedirs(a.out + "/jobs", exist_ok=True)
    jobs = [(c, f, g, a.out) for g in a.gammas for c in a.splits for f in a.folds]
    res = []
    with Pool(a.workers) as p:
        for i, r in enumerate(p.imap_unordered(job, jobs)):
            res.append(r); print(f"{i+1}/{len(jobs)} gamma={r.gamma[0]} {r.cvs[0]} f{r.fold[0]} ES={r.ES[0]:.3f} MAE={r.f_mae_log10[0]:.3f} {r.seconds[0]:.0f}s", flush=True)
    R = pd.concat(res); R.to_csv(a.out + "/all_jobs.csv", index=False)
    cols = ["ES", "se_aupr", "ind_aupr", "f_mae_log10", "f_spearman", "f_class_acc_all", "f_cov80", "f_width95_log10", "f_ll_num", "n_iter"]
    pd.set_option("display.width", 220); print(R.groupby(["cvs", "gamma"])[cols].mean().round(3).to_string())
