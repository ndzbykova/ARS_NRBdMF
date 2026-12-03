#!/usr/bin/env python3
"""
Benchmark of the frequency-aware dual-channel model.

  presence : DualChannel (presence only)  vs  DualChannelFreq (interval / midpoint likelihood)
  frequency: DualChannelFreq vs two baselines (global median, additive row+column effects)

Splits: CVS2 and CVS3 (repo pickles, seed 123, 10 folds) and a new random-pairs split CVS1 (same format,
generated here with seed 123).  Hyper-parameters: the paper's fixed values (run_benchmark.HP) plus
freq_weight = 1, sigma_min = 0.1, lambda_w = 0.625.

Run from the repository root:  python run_freq_benchmark.py [out_dir] [n_workers]
"""
import os, sys, time
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); import paths
BASE = paths.BASE
import run_benchmark as rb
from dualchannel import DualChannelMF
from dualfreq import DualChannelFreq, interval_bounds_logit, midpoint_logit, interval_logp, sigmoid, logit

SEED = 123
T_RARE, T_FREQ = np.log(0.001 / 0.999), np.log(0.01 / 0.99)       # class edges 0.1% and 1% on the logit scale
ZQ = {50: 0.6745, 80: 1.2816, 95: 1.96}


def make_cvs1(shape, seed=SEED, k=10):
    """Random-pairs 10-fold split in the repo's pickle format: {seed: [(W, test_pairs, merged_labels), ...]}."""
    df = pd.read_csv(BASE + "/Data/646x499/se_ind_merge_table.csv", index_col=0).values
    perm = np.random.RandomState(seed).permutation(shape[0] * shape[1])
    folds = []
    for f in range(k):
        test = np.sort(perm[f::k])
        W = np.ones(shape); W.flat[test] = 0
        td = np.stack(np.unravel_index(test, shape), axis=1)
        folds.append((W, td, df[td[:, 0], td[:, 1]].astype(int)))
    return {seed: folds}


def load_obs():
    o = pd.read_csv(BASE + "/Data/frequency/freq_observations.csv")
    o = o[o.se == 1]
    df = pd.read_csv(BASE + "/Data/646x499/se_ind_merge_table.csv", index_col=0)
    di = {c: i for i, c in enumerate(df.index)}; ti = {c: j for j, c in enumerate(df.columns)}
    return pd.DataFrame(dict(i=o.cid.map(di), j=o.pt_cui.map(ti), lo=o.lo_pct / 100, hi=o.hi_pct / 100,
                             kind=o.kind.values))


# ----------------------------------------------------------------------------- frequency evaluation
class FreqTruth:
    """Held-out observations grouped by pair, for scoring predicted (mu, sigma) on the logit scale."""
    def __init__(self, obs, test_data, shape):
        key = obs.i.values * shape[1] + obs.j.values
        tk = test_data[:, 0] * shape[1] + test_data[:, 1]
        pos = {k: p for p, k in enumerate(tk)}
        sel = np.array([k in pos for k in key])
        o = obs[sel].copy(); o["pos"] = [pos[k] for k in key[sel]]
        o["mid"] = midpoint_logit(o.lo.values, o.hi.values)
        o["l"], o["h"] = interval_bounds_logit(o.lo.values, o.hi.values)
        self.o = o
        g = o.groupby("pos")
        self.pairs = pd.DataFrame(dict(mid=g["mid"].median(), has_num=g["kind"].apply(lambda k: (k != "word").any())))
        self.pairs["num_mid"] = o[o.kind != "word"].groupby("pos")["mid"].median()


def cls(x):
    return np.digitize(x, [T_RARE, T_FREQ])         # 0 rare, 1 infrequent, 2 frequent


def freq_metrics(truth, mu_all, sg_all):
    o, P = truth.o, truth.pairs
    out = {"f_n_pairs": len(P), "f_n_num_pairs": int(P.has_num.sum()), "f_n_obs": len(o)}
    if len(P) == 0:
        return out
    mu, sg = mu_all[P.index.values], sg_all[P.index.values]
    out["f_class_acc_all"] = float(np.mean(cls(mu) == cls(P.mid.values)))
    w = ~P.has_num.values
    out["f_class_acc_wordonly"] = float(np.mean(cls(mu[w]) == cls(P.mid.values[w]))) if w.any() else np.nan
    n = P.has_num.values
    if n.sum() >= 3:
        tm = P.num_mid.values[n]
        out["f_mae_log10"] = float(np.mean(np.abs(np.log10(sigmoid(mu[n])) - np.log10(sigmoid(tm)))))
        out["f_spearman"] = float(spearmanr(mu[n], tm)[0]) if np.ptp(mu[n]) > 0 else np.nan   # constant prediction -> undefined
        for q, z in ZQ.items():
            lo_, hi_ = mu[n] - z * sg[n], mu[n] + z * sg[n]
            out[f"f_width{q}_log10"] = float(np.mean(np.log10(sigmoid(hi_)) - np.log10(sigmoid(lo_))))
    # observation-level calibration (numeric observations) and interval log-likelihood
    om, os_ = mu_all[o.pos.values], sg_all[o.pos.values]
    num = (o.kind != "word").values
    for q, z in ZQ.items():
        out[f"f_cov{q}"] = float(np.mean(np.abs(o.mid.values[num] - om[num]) <= z * os_[num])) if num.any() else np.nan
    lp = interval_logp((o.l.values - om) / os_, (o.h.values - om) / os_)
    out["f_ll_num"] = float(np.mean(lp[num])) if num.any() else np.nan
    out["f_ll_word"] = float(np.mean(lp[~num])) if (~num).any() else np.nan
    return out


# ------------------------------------------------------------------------------------- baselines
def _neighbors(S, avail, K=5):
    """For every row of kernel S: indices of the K most similar rows among `avail` and their weights."""
    S = S - np.diag(np.diag(S)); res = {}
    for i in range(S.shape[0]):
        a = avail[avail != i]
        top = a[np.argsort(S[i, a])[::-1][:K]]
        res[i] = (top, S[i, top])
    return res


def baselines(obs_tr, shape, dM, tM, test_data, K2=5):
    """Return {name: (mu_logit, sigma_logit)} for all test pairs, using training observations only."""
    mid = midpoint_logit(obs_tr.lo.values, obs_tr.hi.values)
    key = obs_tr.i.values * shape[1] + obs_tr.j.values
    t = pd.Series(mid).groupby(key).median()
    ti, tj, tv = (t.index.values // shape[1]), (t.index.values % shape[1]), t.values
    res = {}
    g = float(np.median(tv)); sg = float(np.std(mid))
    res["Global median"] = (np.full(len(test_data), g), np.full(len(test_data), sg))
    # additive ridge row + column effects
    m0 = tv.mean(); r = np.zeros(shape[0]); c = np.zeros(shape[1])
    ni, nj = np.bincount(ti, minlength=shape[0]), np.bincount(tj, minlength=shape[1])
    for _ in range(15):
        r = np.bincount(ti, tv - m0 - c[tj], shape[0]) / (ni + 1)
        c = np.bincount(tj, tv - m0 - r[ti], shape[1]) / (nj + 1)
    rn = _neighbors(dM, np.where(ni > 0)[0], K2); cn = _neighbors(tM, np.where(nj > 0)[0], K2)
    def eff(vec, cnt, nb, idx):
        if cnt[idx] > 0: return vec[idx]
        top, w = nb[idx]; return float(w @ vec[top] / w.sum()) if len(top) and w.sum() > 0 else 0.0
    mu = np.array([m0 + eff(r, ni, rn, d) + eff(c, nj, cn, tt) for d, tt in test_data])
    resid = mid - (m0 + r[obs_tr.i.values] + c[obs_tr.j.values])
    res["Additive row+column"] = (mu, np.full(len(test_data), float(np.std(resid))))
    return res


# --------------------------------------------------------------------------------------- worker
MODELS = [("main", "DualChannel (presence only)", None),
          ("main", "DualFreq (interval)", dict(likelihood="interval", freq_weight=1.0)),
          ("main", "DualFreq (midpoint)", dict(likelihood="midpoint", freq_weight=1.0)),
          ("gamma", "DualFreq (interval) gamma=0.1", dict(likelihood="interval", freq_weight=0.1)),
          ("gamma", "DualFreq (interval) gamma=10", dict(likelihood="interval", freq_weight=10.0))]


def run_fold(args):
    cvs, fold = args
    df, drugMat, disMat, se, ind = rb.load()
    if cvs == "CVS1":
        cv = pd.read_pickle(BASE + "/Data/cvs_data/simple_CVS1_NRBdMF.pkl")[SEED]
    else:
        cv = pd.read_pickle(BASE + f"/Data/cvs_data/simple_{cvs}_NRBdMF.pkl")[SEED]
    W, td, merged = cv[fold]
    if cvs == "CVS3":
        sex, indx, dM, tM = se.T.values, ind.T.values, disMat.values, drugMat.values
    else:
        sex, indx, dM, tM = se.values, ind.values, drugMat.values, disMat.values
    shape = sex.shape
    obs = load_obs()
    if cvs == "CVS3": obs = obs.rename(columns={"i": "j", "j": "i"})
    raw_se, raw_ind = sex[td[:, 0], td[:, 1]], indx[td[:, 0], td[:, 1]]
    truth = FreqTruth(obs, td, shape)
    tr = obs[W[obs.i.values, obs.j.values] == 1]
    rows = []
    for group, name, kw in MODELS:
        t0 = time.time()
        if kw is None:
            m = DualChannelMF(**rb.HP, conflict="both"); m.fix_model(W, sex, indx, dM, tM, seed=SEED)
            m.ex_evaluation(td, merged); f = {}
        else:
            m = DualChannelFreq(**rb.HP, conflict="both", **kw); m.fix_model(W, sex, indx, dM, tM, tr, seed=SEED)
            m.ex_evaluation(td, merged)
            f = freq_metrics(truth, m.pred_res["mu_logit"].values, m.pred_res["sigma_logit"].values)
        r = rb.metrics(m.pred_res["scores"].values, merged, raw_se, raw_ind, m.pred_res["p_plus"].values, m.pred_res["p_minus"].values)
        r.update(f); r.update(cvs=cvs, group=group, model=name, fold=fold, n_iter=m.n_iter, seconds=time.time() - t0)
        rows.append(r)
    for name, (mu, sg) in baselines(tr, shape, dM, tM, td).items():
        r = dict(cvs=cvs, group="main", model=name, fold=fold); r.update(freq_metrics(truth, mu, sg)); rows.append(r)
    return rows


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else paths.out()
    nw = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    os.makedirs(out, exist_ok=True)
    p = BASE + "/Data/cvs_data/simple_CVS1_NRBdMF.pkl"
    if not os.path.exists(p): pd.to_pickle(make_cvs1((646, 499)), p)
    jobs = [(c, f) for c in ("CVS1", "CVS2", "CVS3") for f in range(10)]
    with Pool(nw) as pool:
        res = [r for rows in pool.imap_unordered(run_fold, jobs) for r in rows]
    pd.DataFrame(res).sort_values(["cvs", "model", "fold"]).to_csv(out + "/freq_per_fold_results.csv", index=False)
    print("done", len(res), "rows")
