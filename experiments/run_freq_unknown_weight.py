#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Final frequency model + weighted unknown cells (alpha 0.1, drug-oriented) - the new model only.
The reference rows (final frequency model without unknown weights, first version, baselines) come from the earlier
runs on the same folds (results/final/freq_full_all_models.csv), so only one slow fit per job is needed.

Jobs are (split, fold); each finished job is saved in <out>/jobs and skipped on re-run, so the run can be done in parts:
    python run_freq_unknown_weight.py --splits CVS2 --folds 0 1 2 3 4
    python run_freq_unknown_weight.py --splits CVS2 --folds 5 6 7 8 9
    ... (CVS1, CVS3 likewise); the summary is printed from whatever jobs exist.
"""
import os, sys, time, argparse, warnings
import numpy as np, pandas as pd
warnings.simplefilter("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); import paths
import replicate_final_run as rfr
import run_benchmark as rb
import run_freq_benchmark as fb
from dualfreq_cal import DualChannelFreqCal

SEED, BASE = rfr.SEED, rfr.BASE
UW = dict(alpha_unk=0.1, scheme="drug")
GAMMA = 0.1            # freq_weight; set by --gamma (0.1 = first run, 0.3 = after the gamma pilot)
NEW, NEW_RAW = "Final frequency model + weighted unknown cells (calibrated)", "Final frequency model + weighted unknown cells, before calibration"


def job(a):
    cvs, fold = a
    if cvs == "CVS1":
        p = BASE + "/Data/cvs_data/simple_CVS1_NRBdMF.pkl"
        if not os.path.exists(p): pd.to_pickle(fb.make_cvs1((646, 499)), p)
    W, td, merged, sex, indx, dM, tM = rfr._split(cvs, fold)
    shape = sex.shape
    obs = fb.load_obs()
    if cvs == "CVS3": obs = obs.rename(columns={"i": "j", "j": "i"})
    raw_se, raw_ind = sex[td[:, 0], td[:, 1]], indx[td[:, 0], td[:, 1]]
    truth = fb.FreqTruth(obs, td, shape)
    tr = obs[W[obs.i.values, obs.j.values] == 1]
    t0 = time.time()
    m = DualChannelFreqCal(**rfr.hp(), conflict="both", likelihood="interval", freq_weight=GAMMA, **UW)
    m.fix_model(W, sex, indx, dM, tM, tr, seed=SEED); m.ex_evaluation(td, merged)
    pres = rb.metrics(m.pred_res["scores"].values, merged, raw_se, raw_ind)
    mu, raw, k = m.pred_res["mu_logit"].values, m.sigma_raw, m.cal_k["rows"][80]
    rows = []
    for name, sg, sc in [(NEW, raw * k, k), (NEW_RAW, raw, 1.0)]:
        r = dict(cvs=cvs, fold=fold, model=name, seconds=time.time() - t0, sigma_scale=sc, n_iter=m.n_iter)
        r.update({kk: pres[kk] for kk in ("se_auroc", "se_aupr", "ind_auroc", "ind_aupr", "ES")})
        r.update({kk: v for kk, v in fb.freq_metrics(truth, mu, sg).items() if kk in rfr.FREQ_COLS})
        rows.append(r)
    return a, rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splits", nargs="+", default=["CVS1", "CVS2", "CVS3"]); ap.add_argument("--folds", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--workers", type=int, default=2); ap.add_argument("--gamma", type=float, default=0.1)
    ap.add_argument("--out", default=None)
    ap.add_argument("--max-iter", type=int, default=None, help="smoke tests only")
    a = ap.parse_args(); rfr.MAX_ITER = a.max_iter; GAMMA = a.gamma
    if a.out is None: a.out = paths.out("freq_unknown_weight" if GAMMA == 0.1 else f"freq_unknown_weight_gamma{GAMMA}")
    os.makedirs(a.out, exist_ok=True)
    if GAMMA != 0.1:
        NEW, NEW_RAW = NEW.replace("(calibrated)", f"gamma {GAMMA} (calibrated)"), NEW_RAW.replace("cells,", f"cells gamma {GAMMA},")
    jobs = [(c, f) for c in a.splits for f in a.folds]
    rfr.run_jobs(job, jobs, a.out, "freq_uw", a.workers)
    # summary over all finished jobs in the output folder, compared with the earlier final frequency model (same folds)
    import glob
    d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(a.out + "/jobs/freq_uw_*.csv"))], ignore_index=True)
    d.to_csv(a.out + "/freq_uw_per_fold.csv", index=False)
    cols = ["ES", "se_aupr", "ind_aupr", "f_mae_log10", "f_spearman", "f_class_acc_all", "f_cov50", "f_cov80", "f_cov95", "f_width95_log10", "f_ll_num"]
    ref = pd.DataFrame()
    for cand in (paths.ROOT + "/results/final/freq_full_all_models.csv",):
        if os.path.exists(cand): ref = pd.read_csv(cand)
    if len(ref):
        ref = ref[ref.model.isin(["Final calibrated", "Final uncalibrated", "Additive row+column"])]
        ref = ref.merge(d[["cvs", "fold"]].drop_duplicates(), on=["cvs", "fold"])       # same folds only
        d = pd.concat([d, ref], ignore_index=True)
    prev = paths.ROOT + "/results/freq_unknown_weight/freq_uw_per_fold.csv"
    if GAMMA != 0.1 and os.path.exists(prev):
        q = pd.read_csv(prev); q = q[q.model.str.endswith("(calibrated)")].copy()
        q["model"] = "Same, gamma 0.1 (first run, calibrated)"
        d = pd.concat([d, q.merge(d[["cvs", "fold"]].drop_duplicates(), on=["cvs", "fold"])], ignore_index=True)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); pd.set_option("display.max_colwidth", 72)
    print(d.groupby(["cvs", "model"])[[c for c in cols if c in d]].mean().round(3).to_string())
