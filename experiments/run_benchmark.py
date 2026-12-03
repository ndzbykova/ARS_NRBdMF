#!/usr/bin/env python3
"""
Benchmark: Dual-Channel vs NRBdMF vs NRLMF on the repo's 646 drugs x 499 diseases SIDER data,
using the repo's own CVS2 / CVS3 10-fold splits (Data/cvs_data/*.pkl, seed 123) and the paper's
fixed hyper-parameters (lambda_d = lambda_t = 0.625, alpha = beta = 0.1, K1 = K2 = 5, 50 factors,
tolx = 1e-4, pw = nw = 1; NRLMF cfix = 5) -- identical to Sample_Codes notebooks 3 and 4.

Run from the repository root:   python run_benchmark.py [out_dir] [n_workers]
"""
import os, sys, io, contextlib, time
from multiprocessing import Pool
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_auc_score, auc

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); import paths
BASE = paths.BASE
import nrbdmf
from dualchannel import DualChannelMF
from Representative_Methods.methods import nrlmf
from _utils import performance_compare as pc

HP = dict(K1=5, K2=5, num_factors=50, theta=1.0, lambda_d=0.625, lambda_t=0.625, alpha=0.1, beta=0.1,
          max_iter=5000, tolx=1e-4)
SEED = 123


def load():
    d = BASE + "/Data/"
    df = pd.read_csv(d + "646x499/se_ind_merge_table.csv", index_col=0)
    drugMat = pd.read_csv(d + "646x499/dtinet_646x646_sim.csv", index_col=0)
    disMat = pd.read_csv(d + "646x499/do_499x499_sim.csv", index_col=0)
    se = pd.read_csv(d + "raw_rel/se_1429x4138_binary.csv", index_col=0)[df.columns].loc[df.index]
    ind = pd.read_csv(d + "raw_rel/ind_1423x2154_binary.csv", index_col=0)[df.columns].loc[df.index]
    assert (df.values == se.values - ind.values).all()          # merged table == SE - IND (conflicts -> 0)
    return df, drugMat, disMat, se, ind


def _auc_aupr(y, s):
    y = np.asarray(y).astype(int)
    prc, rec, _ = precision_recall_curve(y, s)
    return roc_auc_score(y, s), auc(rec, prc)


def _ev(scores, label):
    """EV = KS+ - |KS-| (paper eq. 9) for side effects (+1) and indications (-1); ES = EV_se - EV_ind."""
    order = np.argsort(-np.asarray(scores), kind="stable")
    y = np.asarray(label)[order].tolist()
    with contextlib.redirect_stdout(io.StringIO()):
        return pc.posi_nega_enrichment(y_label=y, verbose=False)


def metrics(s, merged, raw_se, raw_ind, p_plus=None, p_minus=None):
    """merged: paper labels (-1/0/+1, conflicts = 0).  raw_*: binary labels (conflicts are 1 in both)."""
    out = {}
    out["se_auroc"], out["se_aupr"] = _auc_aupr(merged >= 1, s)
    out["ind_auroc"], out["ind_aupr"] = _auc_aupr(merged == -1, -s)
    out["ev_se"], out["ev_ind"] = _ev(s, merged)
    out["ES"] = out["ev_se"] - out["ev_ind"]
    out["raw_se_auroc"], out["raw_se_aupr"] = _auc_aupr(raw_se, s)
    out["raw_ind_auroc"], out["raw_ind_aupr"] = _auc_aupr(raw_ind, -s)
    if p_plus is not None:
        out["ch_se_auroc"], out["ch_se_aupr"] = _auc_aupr(raw_se, p_plus)       # p+ vs side effects
        out["ch_ind_auroc"], out["ch_ind_aupr"] = _auc_aupr(raw_ind, p_minus)   # p- vs indications
    return out


def run_fold(args):
    cvs, fold, models = args       # models: list of (group, name, kwargs); kwargs may carry tolx
    df, drugMat, disMat, se, ind = load()
    cv_b = pd.read_pickle(BASE + f"/Data/cvs_data/simple_{cvs}_NRBdMF.pkl")[SEED]
    cv_l = pd.read_pickle(BASE + f"/Data/cvs_data/simple_{cvs}_NRLMF.pkl")[SEED]
    W, td, merged = cv_b[fold]
    W2, td2, _ = cv_l[fold]
    assert (W == W2).all() and (td == td2).all()                # same split for every model
    if cvs == "CVS3":   # CVS3: diseases are rows (as in notebook 4)
        dfx, sex, indx, dM, tM = df.T, se.T, ind.T, disMat, drugMat
    else:
        dfx, sex, indx, dM, tM = df, se, ind, drugMat, disMat
    raw_se = np.asarray(sex)[td[:, 0], td[:, 1]]
    raw_ind = np.asarray(indx)[td[:, 0], td[:, 1]]
    rows = []
    for group, name, kw in models:
        t0 = time.time()
        kw = dict(kw)
        hp = {**HP, "tolx": kw.pop("tolx", HP["tolx"])}
        if name == "NRLMF":
            m = nrlmf.NRLMF(cfix=5, half_mask=False, verbose=False, **hp)
            m.fix_model(W, sex, drugMat=dM, targetMat=tM, seed=SEED)
            m.ex_evaluation(td, (merged >= 1).astype(int))
            s, pp, pn = m.pred_res["scores"].values, None, None
            n_iter = np.nan
        elif name == "NRBdMF":
            m = nrbdmf.NRBdMF(cfix=1, positive_weight=1, negative_weight=1, missing_base=0, monitor="loss",
                              indicator=True, half_mask=False, verbose=False, **hp)
            m.fix_model(W, dfx, drugMat=dM, targetMat=tM, seed=SEED)
            m.ex_evaluation(td, merged)
            s, pp, pn = m.pred_res["scores"].values, None, None
            n_iter = np.nan
        else:
            m = DualChannelMF(**{**hp, **kw})
            m.fix_model(W, sex, indx, dM, tM, seed=SEED)
            m.ex_evaluation(td, merged)
            s, pp, pn = m.pred_res["scores"].values, m.pred_res["p_plus"].values, m.pred_res["p_minus"].values
            n_iter = m.n_iter
        r = metrics(np.asarray(s, float), merged, raw_se, raw_ind, pp, pn)
        r.update(cvs=cvs, group=group, model=name, tolx=hp['tolx'], fold=fold, n_iter=n_iter, seconds=time.time() - t0,
                 n_test=len(td), n_test_conflict=int(((raw_se == 1) & (raw_ind == 1)).sum()))
        rows.append(r)
    return rows


MAIN = [("main", "NRLMF", {}), ("main", "NRBdMF", {}),
        ("main", "DualChannel", dict(conflict="both")),
        ("main", "DualChannel (conflicts ignored)", dict(conflict="ignore"))]
# the one new hyper-parameter of the dual-channel model (readout shrinkage), at the default tolx
LAMW = [("lambda_w", f"DualChannel lambda_w={lw}", dict(conflict="both", lambda_w=lw)) for lw in (0.0625, 6.25)]
# early-stopping sensitivity over the paper's tolx grid (NOT tuned on test data; every value is reported)
TOLX = [("tolx", n, {**kw, "tolx": t}) for t in (1e-5, 1e-3, 1e-1) for _, n, kw in MAIN]

if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else paths.out()
    nw = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    os.makedirs(out, exist_ok=True)
    jobs = [(c, f, MAIN + LAMW + TOLX) for c in ("CVS2", "CVS3") for f in range(10)]
    with Pool(nw) as p:
        res = [r for rows in p.imap_unordered(run_fold, jobs) for r in rows]
    pd.DataFrame(res).sort_values(["cvs", "model", "fold"]).to_csv(out + "/per_fold_results.csv", index=False)
    print("done", len(res), "rows")
