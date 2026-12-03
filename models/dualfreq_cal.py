#!/usr/bin/env python3
"""
DualChannelFreqCal: DualChannelFreqPlus with a built-in interval calibration (no extra full fit).

After the main fit, the frequency parameters (a, b, w3, w4 and the per-entity offsets) are refitted on
cross-validation folds of the TRAINING observations with the shared factors U, V frozen:
  by="rows" : whole drugs (rows) are held out; their latent vector and offsets are the K2-neighbour averages,
              i.e. exactly how a new drug is predicted at test time
  by="pairs": random pairs are held out (entities stay known)
The held-out standardised errors |z| = |mid - mu| / sigma (numeric observations) give the factor k with
P(|z| <= k * z_q) = q, and sigma is multiplied by k for the reported intervals (k80 by default).
"""
import numpy as np
from dualfreq_plus import DualChannelFreqPlus

ZQ = {50: 0.6745, 80: 1.2816, 95: 1.96}


class DualChannelFreqCal(DualChannelFreqPlus):
    def __init__(self, cal_folds=5, cal_iters=150, cal_theta=0.02, cal_by="rows", cal_level=80, **kw):
        super().__init__(**kw)
        self.cal_folds, self.cal_iters, self.cal_theta, self.cal_by, self.cal_level = cal_folds, cal_iters, cal_theta, cal_by, cal_level
        self.sigma_scale, self.cal_k = 1.0, {}

    def _set_freq_data(self, obs):
        super()._set_freq_data(obs)
        i, j = obs["i"].values.astype(int), obs["j"].values.astype(int)
        keep = self.W[i, j] == 1
        self.onum = (obs["kind"].values[keep] != "word") if "kind" in obs else np.ones(keep.sum(), bool)

    def fix_model(self, *a, **kw):
        super().fix_model(*a, **kw)
        self.calibrate()

    # ----------------------------------------------------------------------------------------------
    def _heads(self):
        n = ("a", "b", "w3", "w4", "r", "c", "s_off", "t_off")
        return {k: np.copy(getattr(self, k)) for k in n}

    def _set_heads(self, h):
        for k, v in h.items(): setattr(self, k, np.copy(v))

    def _nb_avg(self, kernel, idx, pool, mat):
        top = pool[np.argsort(kernel[idx, pool])[::-1][:self.K2]]
        w = kernel[idx, top]
        return (w @ mat[top]) / max(w.sum(), 1e-12)

    def calibrate(self):
        full = dict(oi=self.oi, oj=self.oj, ow=self.ow, zl=self.zl, zh=self.zh, zm=self.zm, f_rows=self.f_rows)
        h0 = self._heads()
        rng = np.random.RandomState(0)
        zs = {"rows": [], "pairs": []}
        for by in ("rows", "pairs"):
            if by == "rows":
                ent = np.unique(full["oi"]); rng.shuffle(ent)
                groups = [np.isin(full["oi"], ent[f::self.cal_folds]) for f in range(self.cal_folds)]
            else:
                key = full["oi"] * self.num_targets + full["oj"]
                up, inv = np.unique(key, return_inverse=True)
                fold_of_pair = rng.randint(0, self.cal_folds, size=len(up))
                groups = [fold_of_pair[inv] == f for f in range(self.cal_folds)]
            for held in groups:
                tr = ~held
                for k in ("oi", "oj", "ow", "zl", "zh", "zm"): setattr(self, k, full[k][tr])
                self._set_heads(h0)
                rows_tr = np.bincount(self.oi, minlength=self.num_drugs) > 0
                self.f_rows = rows_tr
                pool = np.where(rows_tr & np.array([d in self.train_drugs for d in range(self.num_drugs)]))[0]
                if by == "rows":
                    hr = np.unique(full["oi"][held])
                    for d in hr:                      # held-out drugs: neighbour-averaged offsets, as for a new drug
                        self.r[d] = self._nb_avg(self.dsMat, d, np.where(rows_tr)[0], self.r)
                        self.s_off[d] = self._nb_avg(self.dsMat, d, np.where(rows_tr)[0], self.s_off)
                # refit the heads on the retained observations, U,V frozen (warm start, fresh AdaGrad)
                acc = {k: 0.0 * np.asarray(getattr(self, k), float) for k in ("a", "b", "w3", "w4", "r", "c", "s_off", "t_off")}
                key_of = {"r": "r", "c": "c", "s_off": "s", "t_off": "t"}
                for _ in range(self.cal_iters):
                    ev = self._freq_eval(); g = self._grads(ev, ("heads",))
                    for k in acc:
                        gk = g[key_of.get(k, k)]
                        acc[k] = acc[k] + gk ** 2
                        setattr(self, k, getattr(self, k) - self.cal_theta / np.sqrt(acc[k] + 1e-12) * gk)
                # predict the held-out observations
                hi_, hj_ = full["oi"][held], full["oj"][held]
                uc = self.U[hi_] if by == "pairs" else np.array([self._nb_avg(self.dsMat, d, pool, self.U) for d in hi_])
                V = np.array([self.V[t] if t in self.train_targets else self._nb_avg(self.tsMat, t, np.array(sorted(self.train_targets)), self.V) for t in hj_])
                mu = self.a + np.sum(uc * self.w3 * V, 1) + self.r[hi_] + self.c[hj_]
                ls = self.b + np.sum(uc * self.w4 * V, 1) + self.s_off[hi_] + self.t_off[hj_]
                sg = self._sigma(ls)[0]
                z = np.abs(full["zm"][held] - mu) / sg
                zs[by].append(z[self.onum[held]])
        for k in full: setattr(self, k, full[k])
        self._set_heads(h0)
        self.cal_k = {}
        for by in zs:
            z = np.concatenate(zs[by])
            self.cal_k[by] = {q: float(np.quantile(z, q / 100.0) / ZQ[q]) for q in ZQ}
        self.sigma_scale = self.cal_k[self.cal_by][self.cal_level]

    def predict_freq(self, test_data):
        mu, sg = super().predict_freq(test_data)
        self.sigma_raw = sg
        return mu, sg * self.sigma_scale

