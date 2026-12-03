#!/usr/bin/env python3
"""
Pilot of candidate improvements, on a SMALL subset (folds 0-2 of each split) -- not the full benchmark.

  presence : DualChannelPlus variants (contrast loss, logistic loss, channel offsets, label weights, ranking score)
             on CVS2 / CVS3
  frequency: DualChannelFreq variants (offsets, sigma offsets, shrunk factor term, two-stage, loss weight)
             on CVS1 / CVS2 / CVS3
Run from the repository root:  python run_pilot.py [out_dir] [n_workers]
"""
import os, sys, time, warnings
from multiprocessing import Pool
import numpy as np, pandas as pd
warnings.simplefilter("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); import paths; BASE = paths.BASE
import run_benchmark as rb, run_freq_benchmark as fb
from dualchannel_plus import DualChannelPlus
from dualfreq import DualChannelFreq

FOLDS = (0, 1, 2)
LAMBDAS = (0.0, 0.25, 0.5, 2.0)          # ranking score s_lam = p+ - lam * p-

PRES = [("baseline", {}),
        ("contrast k=1", dict(contrast_weight=1.0)), ("contrast k=3", dict(contrast_weight=3.0)),
        ("logistic loss", dict(loss="logistic")),
        ("channel offsets l=1", dict(delta_lambda=1.0)), ("channel offsets l=10", dict(delta_lambda=10.0)),
        ("indication weight 3", dict(negative_weight=3)), ("indication weight 10", dict(negative_weight=10))]

FREQ = [("offsets (mu)", dict(offsets="learned")),
        ("offsets (mu+sigma)", dict(offsets="learned", sigma_offsets=True)),
        ("offsets + shrunk factors", dict(offsets="learned", sigma_offsets=True, w3_target=0.0, lambda_w3=20.0)),
        ("two-stage fixed offsets + shrunk factors", dict(offsets="fixed", sigma_offsets=True, w3_target=0.0, lambda_w3=20.0)),
        ("offsets (mu+sigma), gamma=0.1", dict(offsets="learned", sigma_offsets=True, freq_weight=0.1)),
        ("offsets + shrunk factors, gamma=0.1", dict(offsets="learned", sigma_offsets=True, w3_target=0.0, lambda_w3=20.0, freq_weight=0.1)),
        ("offsets + shrunk factors, ridge 5", dict(offsets="learned", sigma_offsets=True, w3_target=0.0, lambda_w3=20.0, lambda_off=5.0))]


def setup(cvs, fold):
    df, drugMat, disMat, se, ind = rb.load()
    cv = pd.read_pickle(BASE + f"/Data/cvs_data/simple_{cvs}_NRBdMF.pkl")[rb.SEED]
    W, td, merged = cv[fold]
    if cvs == "CVS3": sex, indx, dM, tM = se.T.values, ind.T.values, disMat.values, drugMat.values
    else: sex, indx, dM, tM = se.values, ind.values, drugMat.values, disMat.values
    return W, td, merged, sex, indx, dM, tM


def presence_job(a):
    cvs, fold = a
    W, td, merged, sex, indx, dM, tM = setup(cvs, fold)
    raw_se, raw_ind = sex[td[:, 0], td[:, 1]], indx[td[:, 0], td[:, 1]]
    rows = []
    for name, kw in PRES:
        t0 = time.time()
        m = DualChannelPlus(**{**rb.HP, "conflict": "both"}, **kw)
        m.fix_model(W, sex, indx, dM, tM, seed=rb.SEED)
        pp, pn, s = m.predict_pairs(td)
        if not np.all(np.isfinite(s)):
            rows.append(dict(cvs=cvs, fold=fold, model=name, diverged=True, n_iter=m.n_iter, seconds=time.time() - t0)); continue
        r = rb.metrics(s, merged, raw_se, raw_ind, pp, pn)
        for lam in LAMBDAS:
            q = rb.metrics(pp - lam * pn, merged, raw_se, raw_ind)
            r.update({f"ES_lam{lam}": q["ES"], f"se_aupr_lam{lam}": q["se_aupr"], f"ind_aupr_lam{lam}": q["ind_aupr"]})
        r.update(cvs=cvs, fold=fold, model=name, n_iter=m.n_iter, seconds=time.time() - t0); rows.append(r)
    return rows


def freq_job(a):
    cvs, fold = a
    if cvs == "CVS1": cv = pd.read_pickle(BASE + "/Data/cvs_data/simple_CVS1_NRBdMF.pkl")[rb.SEED]
    df, drugMat, disMat, se, ind = rb.load()
    if cvs == "CVS1":
        W, td, merged = cv[fold]; sex, indx, dM, tM = se.values, ind.values, drugMat.values, disMat.values
    else:
        W, td, merged, sex, indx, dM, tM = setup(cvs, fold)
    shape = sex.shape
    obs = fb.load_obs()
    if cvs == "CVS3": obs = obs.rename(columns={"i": "j", "j": "i"})
    raw_se, raw_ind = sex[td[:, 0], td[:, 1]], indx[td[:, 0], td[:, 1]]
    truth = fb.FreqTruth(obs, td, shape); tr = obs[W[obs.i.values, obs.j.values] == 1]
    rows = []
    for name, kw in FREQ:
        t0 = time.time()
        m = DualChannelFreq(**rb.HP, conflict="both", likelihood="interval", **kw)
        m.fix_model(W, sex, indx, dM, tM, tr, seed=rb.SEED); m.ex_evaluation(td, merged)
        if not np.all(np.isfinite(m.pred_res["scores"].values)) or not np.all(np.isfinite(m.pred_res["mu_logit"].values)):
            rows.append(dict(cvs=cvs, fold=fold, model=name, diverged=True, n_iter=m.n_iter, seconds=time.time() - t0)); continue
        r = rb.metrics(m.pred_res["scores"].values, merged, raw_se, raw_ind)
        r.update(fb.freq_metrics(truth, m.pred_res["mu_logit"].values, m.pred_res["sigma_logit"].values))
        r.update(cvs=cvs, fold=fold, model=name, n_iter=m.n_iter, seconds=time.time() - t0); rows.append(r)
        pd.DataFrame([r]).to_csv(paths.out(f'partial_freq_{cvs}_{fold}_{len(rows)}.csv'), index=False)
    return rows


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else paths.out()
    nw = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    which = sys.argv[3] if len(sys.argv) > 3 else "both"
    os.makedirs(out, exist_ok=True)
    with Pool(nw) as pool:
        if which in ("both", "presence"):
            res = [r for rows in pool.imap_unordered(presence_job, [(c, f) for c in ("CVS2", "CVS3") for f in FOLDS]) for r in rows]
            pd.DataFrame(res).to_csv(out + "/pilot_presence.csv", index=False); print("presence done", len(res), flush=True)
        if which in ("both", "freq"):
            res = [r for rows in pool.imap_unordered(freq_job, [(c, f) for c in ("CVS1", "CVS2", "CVS3") for f in FOLDS]) for r in rows]
            pd.DataFrame(res).to_csv(out + "/pilot_freq.csv", index=False); print("freq done", len(res), flush=True)
