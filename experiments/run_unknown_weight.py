#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pilot / full runs for weighted unknown cells (DualChannelUW).

Tuning split: NEW random split (seed TUNE_SEED = 7), folds 0-2, CVS2 (new drugs) and CVS3 (new diseases), created
with the repository's own cross_validation (cv=0). Full run: the repository's seed-123 pickles, 10 folds
(--full). Finished jobs are saved in <out>/jobs and skipped on re-run.

  python run_unknown_weight.py --step 1                       # uniform alpha grid
  python run_unknown_weight.py --step 2 --base '{"alpha_unk": 1.0}'
  python run_unknown_weight.py --step 3 --base '{"alpha_unk": 1.0, "scheme": "drug"}'
  python run_unknown_weight.py --step 4 --base '{"alpha_unk": 1.0}'
  python run_unknown_weight.py --full --base '{"alpha_unk": 1.0}'     # 10 folds on the reporting split
"""
import os, sys, time, json, argparse, warnings
from multiprocessing import Pool
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
warnings.simplefilter("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); import paths
BASE = paths.BASE
import run_benchmark as rb
from _utils.functions import cross_validation
from dualchannel_uw import DualChannelUW

TUNE_SEED, SEED = 7, rb.SEED
FINAL = dict(negative_weight=3, loss="logistic", contrast_weight=3.0)       # current final presence model
KEYS = ("se_auroc", "se_aupr", "ind_auroc", "ind_aupr", "ES")
MAX_ITER = None


def configs(step, base):
    b = {**dict(alpha_unk=0.0, scheme="uniform", expo=0.0, unk_target=0.0), **base}
    C = {}
    if step == 1:
        for a in [0, 0.25, 0.5, 1, 2, 4, 8]: C[f"uniform a={a}"] = dict(alpha_unk=float(a))
    elif step == 11:      # finer grid below 0.25 (step 1 optimum was at the low end)
        for a in [0.05, 0.1]: C[f"uniform a={a}"] = dict(alpha_unk=float(a))
    elif step == 5:       # neighbour-aware weights (our heuristic); base = chosen scheme
        C["no neighbour (base)"] = dict(b)
        for sch in ("drug", "uniform"):
            for lam in (0.5, 1.0): C[f"{sch} nb={lam}"] = {**b, "scheme": sch, "nb_strength": lam}
        C["drug nb=1 alpha=0.25"] = {**b, "scheme": "drug", "nb_strength": 1.0, "alpha_unk": 0.25}
        C["uniform nb=1 alpha=0.25"] = {**b, "scheme": "uniform", "nb_strength": 1.0, "alpha_unk": 0.25}
        C["drug nb=1 normalised"] = {**b, "scheme": "drug", "nb_strength": 1.0, "nb_normalize": True}
    elif step == 2:
        C["uniform (base)"] = dict(b)
        C["drug-oriented"] = {**b, "scheme": "drug"}
        for e in [-0.5, -0.25, 0.25, 0.5]: C[f"term expo={e}"] = {**b, "scheme": "term", "expo": e}
    elif step == 3:
        a0 = b["alpha_unk"] if not isinstance(b["alpha_unk"], (list, tuple)) else b["alpha_unk"][0]
        for a1, a2 in [(a0, a0), (a0 / 4, a0), (a0, a0 / 4), (a0 * 4, a0), (a0, a0 * 4), (0.0, a0), (a0, 0.0)]:
            C[f"se={a1:g} ind={a2:g}"] = {**b, "alpha_unk": (a1, a2)}
    elif step == 4:
        C["target 0 (base)"] = dict(b)
        C["target base rate"] = {**b, "unk_target": "base"}
    elif step == 0:
        C["current final"] = dict(b)
    else:
        C["chosen"] = dict(b)
    return C


def split(cvs, fold, full):
    df, drugMat, disMat, se, ind = rb.load()
    mat = df.values
    if cvs == "CVS3": mat, sex, indx, dM, tM = mat.T, se.T.values, ind.T.values, disMat.values, drugMat.values
    else: sex, indx, dM, tM = se.values, ind.values, drugMat.values, disMat.values
    if full: W, td, merged = pd.read_pickle(BASE + f"/Data/cvs_data/simple_{cvs}_NRBdMF.pkl")[SEED][fold]
    else: W, td, merged = cross_validation(mat, [TUNE_SEED], cv=0, num=10)[TUNE_SEED][fold]
    return W, td, merged, sex, indx, dM, tM


def job(a):
    name, kw, cvs, fold, full, out = a
    f = f"{out}/jobs/{name.replace('/', '_').replace(' ', '_')}__{cvs}_{fold}.csv"
    if os.path.exists(f): return pd.read_csv(f)
    W, td, merged, sex, indx, dM, tM = split(cvs, fold, full)
    hp = dict(rb.HP)
    if MAX_ITER: hp["max_iter"] = MAX_ITER
    t0 = time.time()
    m = DualChannelUW(**hp, conflict="both", **{**FINAL, **kw})
    m.fix_model(W, sex, indx, dM, tM, seed=SEED)
    pp, pn, s = m.predict_pairs(td)
    raw_se, raw_ind = sex[td[:, 0], td[:, 1]], indx[td[:, 0], td[:, 1]]
    r = rb.metrics(s, merged, raw_se, raw_ind, pp, pn)
    lab = merged != 0                                              # observed-only diagnostic: SE vs indication
    obs = roc_auc_score((merged[lab] >= 1).astype(int), s[lab]) if len(set((merged[lab] >= 1).tolist())) == 2 else np.nan
    row = {**{k: r[k] for k in KEYS}, "obs_auroc": obs, "ch_se_aupr": r["ch_se_aupr"], "ch_ind_aupr": r["ch_ind_aupr"],
           "config": name, "cvs": cvs, "fold": fold, "n_iter": m.n_iter, "seconds": time.time() - t0, "kw": json.dumps(kw, default=list)}
    pd.DataFrame([row]).to_csv(f, index=False)
    return pd.DataFrame([row])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", type=int, default=-1); ap.add_argument("--full", action="store_true")
    ap.add_argument("--base", default="{}"); ap.add_argument("--folds", type=int, nargs="+", default=None)
    ap.add_argument("--workers", type=int, default=2); ap.add_argument("--out", default=None); ap.add_argument("--max-iter", type=int, default=None)
    a = ap.parse_args(); MAX_ITER = a.max_iter
    base = json.loads(a.base)
    if "alpha_unk" in base and isinstance(base["alpha_unk"], list): base["alpha_unk"] = tuple(base["alpha_unk"])
    step = a.step if not a.full else 99
    folds = a.folds if a.folds is not None else (list(range(10)) if a.full else [0, 1, 2])
    out = a.out or paths.out("unknown_weight_" + ("full" if a.full else f"step{a.step}"))
    os.makedirs(out + "/jobs", exist_ok=True)
    C = configs(step, base)
    jobs = [(n, kw, cvs, f, a.full, out) for n, kw in C.items() for cvs in ("CVS2", "CVS3") for f in folds]
    print(len(jobs), "jobs ->", out, flush=True)
    res = []
    with Pool(a.workers) as p:
        for i, r in enumerate(p.imap_unordered(job, jobs)):
            res.append(r); print(f"{i+1}/{len(jobs)} {r.config[0]} {r.cvs[0]} f{r.fold[0]} ES={r.ES[0]:.3f} indAUPR={r.ind_aupr[0]:.3f} {r.seconds[0]:.0f}s it={r.n_iter[0]}", flush=True)
    R = pd.concat(res); R.to_csv(out + "/all_jobs.csv", index=False)
    g = R.groupby(["cvs", "config"], sort=False)[list(KEYS) + ["obs_auroc", "n_iter", "seconds"]].mean().round(3)
    g.to_csv(out + "/summary.csv"); print(g.to_string())
