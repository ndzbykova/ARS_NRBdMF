#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Replicate the final all-fold comparison: the original paper model (NRBdMF) versus our improved models.

PART 1 - presence (side effect vs indication), CVS2 (new drugs) and CVS3 (new diseases), 10 folds
    Paper model (NRBdMF, single signed output)            repo code, paper hyper-parameters
    Logistic MF baseline (NRLMF)                          repo code
    Dual channel v1 (squared loss, two outputs)           dualchannel.DualChannelMF
    Dual channel, indication x3 only                      dualchannel_plus.DualChannelPlus(negative_weight=3)
    Dual channel, improved (indication x3 + logistic + contrast)   DualChannelPlus(negative_weight=3, loss="logistic", contrast_weight=3)

PART 2 - frequency (predicted frequency and predictive interval), CVS1 (random pairs), CVS2, CVS3, 10 folds
    Final frequency model (calibrated / before calibration)   dualfreq_cal.DualChannelFreqCal  (gamma = 0.1)
    Dual channel + frequency, first version (gamma = 1)        dualfreq.DualChannelFreq
    Additive baseline, Global median baseline                  run_freq_benchmark.baselines

Everything uses seed 123 and the repository's own cross-validation pickles (Data/cvs_data); the random-pairs split
(CVS1) is created on first use. Requirements: the repository (with Data/), the modules listed above, and
Data/frequency/freq_observations.csv (built by Data_Preparation/build_freq_table.py from the saved SIDER pages).

Usage (from the repository root):
    python replicate_final_run.py                     # everything, 10 folds, 2 workers   (roughly 5-6 hours on 2 cores)
    python replicate_final_run.py --part presence     # presence only                      (roughly 1 hour on 2 cores)
    python replicate_final_run.py --part frequency    # frequency only                     (roughly 4-5 hours on 2 cores: 30 jobs, 2 slow fits each)
    python replicate_final_run.py --folds 0 1 2       # a subset of folds (quick look)
    python replicate_final_run.py --workers 4 --out my_results
    python replicate_final_run.py --max-iter 300 --folds 0 --splits CVS2    # smoke test (not comparable to full results)
Finished jobs are saved one by one in <out>/jobs/ and skipped on re-run, so an interrupted run can be resumed.
"""
import os, sys, time, argparse, warnings
from multiprocessing import Pool
import numpy as np
import pandas as pd

warnings.simplefilter("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); import paths
BASE = paths.BASE
import run_benchmark as rb
import run_freq_benchmark as fb
from dualchannel_plus import DualChannelPlus
from dualfreq import DualChannelFreq
from dualfreq_cal import DualChannelFreqCal

SEED = rb.SEED
MAX_ITER = None          # overridden by --max-iter (smoke tests only)

# ------------------------------------------------------------------ names used in the output tables
NAMES = {
    "NRBdMF": "Paper model (NRBdMF, single signed output)",
    "NRLMF": "Logistic MF baseline (NRLMF)",
    "DualChannel": "Dual channel v1 (squared loss, two outputs)",
    "w3": "Dual channel, indication x3 only",
    "final": "Dual channel, improved (indication x3 + logistic + contrast)",
    "freq_final": "Final frequency model (calibrated)",
    "freq_final_raw": "Final frequency model, before calibration",
    "freq_v1": "Dual channel + frequency, first version (interval likelihood, gamma=1)",
    "Additive row+column": "Additive baseline (drug effect + side-effect effect)",
    "Global median": "Global median baseline",
}


def hp():
    h = dict(rb.HP)
    if MAX_ITER: h["max_iter"] = MAX_ITER
    return h


def _split(cvs, fold):
    """Returns W, test pairs, merged labels, SE matrix, indication matrix, drug kernel, disease kernel
    (for CVS3 diseases are the rows, as in the repository's notebooks)."""
    df, drugMat, disMat, se, ind = rb.load()
    cv = pd.read_pickle(BASE + f"/Data/cvs_data/simple_{cvs}_NRBdMF.pkl")[SEED]
    W, td, merged = cv[fold]
    if cvs == "CVS3": sex, indx, dM, tM = se.T.values, ind.T.values, disMat.values, drugMat.values
    else: sex, indx, dM, tM = se.values, ind.values, drugMat.values, disMat.values
    return W, td, merged, sex, indx, dM, tM


# ------------------------------------------------------------------ part 1: presence
def presence_job(a):
    cvs, fold = a
    rows = []
    # paper model, NRLMF and Dual channel v1: exactly the repository benchmark code
    old = [("main", "NRLMF", {}), ("main", "NRBdMF", {}), ("main", "DualChannel", dict(conflict="both"))]
    if MAX_ITER: rb.HP["max_iter"] = MAX_ITER
    for r in rb.run_fold((cvs, fold, old)):
        rows.append({**{k: r[k] for k in ("se_auroc", "se_aupr", "ind_auroc", "ind_aupr", "ES")}, "cvs": cvs, "fold": fold,
                     "model": NAMES[r["model"]], "seconds": r["seconds"]})
    W, td, merged, sex, indx, dM, tM = _split(cvs, fold)
    raw_se, raw_ind = sex[td[:, 0], td[:, 1]], indx[td[:, 0], td[:, 1]]
    for key, kw in [("w3", dict(negative_weight=3)),
                    ("final", dict(negative_weight=3, loss="logistic", contrast_weight=3.0))]:
        t0 = time.time()
        m = DualChannelPlus(**{**hp(), "conflict": "both"}, **kw)
        m.fix_model(W, sex, indx, dM, tM, seed=SEED)
        pp, pn, s = m.predict_pairs(td)
        r = rb.metrics(s, merged, raw_se, raw_ind, pp, pn)
        rows.append({**{k: r[k] for k in ("se_auroc", "se_aupr", "ind_auroc", "ind_aupr", "ES")}, "cvs": cvs, "fold": fold,
                     "model": NAMES[key], "seconds": time.time() - t0})
    return a, rows


# ------------------------------------------------------------------ part 2: frequency
FREQ_COLS = ["f_mae_log10", "f_spearman", "f_class_acc_all", "f_cov50", "f_cov80", "f_cov95", "f_width95_log10", "f_ll_num", "f_ll_word"]


def frequency_job(a):
    cvs, fold = a
    if cvs == "CVS1":
        p = BASE + "/Data/cvs_data/simple_CVS1_NRBdMF.pkl"
        if not os.path.exists(p): pd.to_pickle(fb.make_cvs1((646, 499)), p)
    W, td, merged, sex, indx, dM, tM = _split(cvs, fold)
    shape = sex.shape
    obs = fb.load_obs()
    if cvs == "CVS3": obs = obs.rename(columns={"i": "j", "j": "i"})
    raw_se, raw_ind = sex[td[:, 0], td[:, 1]], indx[td[:, 0], td[:, 1]]
    truth = fb.FreqTruth(obs, td, shape)
    tr = obs[W[obs.i.values, obs.j.values] == 1]                     # training observations only
    rows = []

    def add(name, pres, mu, sg, t0, extra=None):
        r = dict(cvs=cvs, fold=fold, model=name, seconds=time.time() - t0)
        if pres is not None: r.update({k: pres[k] for k in ("ES", "se_aupr", "ind_aupr")})
        r.update({k: v for k, v in fb.freq_metrics(truth, mu, sg).items() if k in FREQ_COLS})
        if extra: r.update(extra)
        rows.append(r)

    # final model: improved dual channel + offsets + shrunk factors + gamma 0.1 + built-in interval calibration
    t0 = time.time()
    m = DualChannelFreqCal(**hp(), conflict="both", likelihood="interval")
    m.fix_model(W, sex, indx, dM, tM, tr, seed=SEED); m.ex_evaluation(td, merged)
    pres = rb.metrics(m.pred_res["scores"].values, merged, raw_se, raw_ind)
    mu, raw, k = m.pred_res["mu_logit"].values, m.sigma_raw, m.cal_k["rows"][80]
    add(NAMES["freq_final"], pres, mu, raw * k, t0, dict(sigma_scale=k, n_iter=m.n_iter))
    add(NAMES["freq_final_raw"], pres, mu, raw, t0, dict(sigma_scale=1.0, n_iter=m.n_iter))
    # first frequency version (gamma = 1)
    t0 = time.time()
    m1 = DualChannelFreq(**hp(), conflict="both", likelihood="interval", freq_weight=1.0)
    m1.fix_model(W, sex, indx, dM, tM, tr, seed=SEED); m1.ex_evaluation(td, merged)
    pres1 = rb.metrics(m1.pred_res["scores"].values, merged, raw_se, raw_ind)
    add(NAMES["freq_v1"], pres1, m1.pred_res["mu_logit"].values, m1.pred_res["sigma_logit"].values, t0, dict(n_iter=m1.n_iter))
    # baselines (use training observations only)
    for name, (bmu, bsg) in fb.baselines(tr, shape, dM, tM, td).items():
        add(NAMES[name], None, bmu, bsg, time.time())
    return a, rows


# ------------------------------------------------------------------ driver
def run_jobs(fn, jobs, out, tag, workers):
    jd = os.path.join(out, "jobs"); os.makedirs(jd, exist_ok=True)
    todo = [j for j in jobs if not os.path.exists(f"{jd}/{tag}_{j[0]}_{j[1]}.csv")]
    print(f"{tag}: {len(jobs) - len(todo)} jobs already done, {len(todo)} to run", flush=True)
    def save(j, rows): pd.DataFrame(rows).to_csv(f"{jd}/{tag}_{j[0]}_{j[1]}.csv", index=False)
    with Pool(workers) as p:
        for j, rows in p.imap_unordered(fn, todo):
            save(j, rows); print(f"  finished {tag} {j}", flush=True)
    return pd.concat([pd.read_csv(f"{jd}/{tag}_{j[0]}_{j[1]}.csv") for j in jobs], ignore_index=True)


def summarise(d, cols, order, out_name, out):
    g = d.groupby(["cvs", "model"])[[c for c in cols if c in d]].agg(["mean", "std"])
    keys = [(c, n) for c in sorted(d.cvs.unique()) for n in order if (c, n) in g.index]
    g = g.loc[keys]
    g.to_csv(os.path.join(out, out_name))
    flat = d.groupby(["cvs", "model"])[[c for c in cols if c in d]].mean().loc[keys].round(3)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); pd.set_option("display.max_colwidth", 70)
    print(f"\n=== {out_name} (mean over folds) ===\n{flat.to_string()}\n", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", choices=["presence", "frequency", "all"], default="all")
    ap.add_argument("--folds", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--splits", nargs="+", default=None, help="subset of CVS1 CVS2 CVS3 (CVS1 is frequency only)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default=paths.out("replication"))
    ap.add_argument("--max-iter", type=int, default=None, help="smoke tests only; changes the results")
    a = ap.parse_args()
    MAX_ITER = a.max_iter
    os.makedirs(a.out, exist_ok=True)
    if MAX_ITER: print(f"WARNING: --max-iter {MAX_ITER}: results are NOT comparable to the full run", flush=True)
    sp = lambda allowed: [s for s in (a.splits or allowed) if s in allowed]
    if a.part in ("presence", "all"):
        jobs = [(c, f) for f in a.folds for c in sp(["CVS2", "CVS3"])]
        d = run_jobs(presence_job, jobs, a.out, "presence", a.workers)
        d.to_csv(os.path.join(a.out, "presence_per_fold.csv"), index=False)
        summarise(d, ["se_auroc", "se_aupr", "ind_auroc", "ind_aupr", "ES"],
                  [NAMES[k] for k in ("NRLMF", "NRBdMF", "DualChannel", "w3", "final")], "presence_summary.csv", a.out)
    if a.part in ("frequency", "all"):
        jobs = [(c, f) for f in a.folds for c in sp(["CVS1", "CVS2", "CVS3"])]
        d = run_jobs(frequency_job, jobs, a.out, "frequency", a.workers)
        d.to_csv(os.path.join(a.out, "frequency_per_fold.csv"), index=False)
        summarise(d, ["ES", "se_aupr"] + FREQ_COLS,
                  [NAMES[k] for k in ("freq_final", "freq_final_raw", "freq_v1", "Additive row+column", "Global median")], "frequency_summary.csv", a.out)
    print("done. Results in", a.out)
