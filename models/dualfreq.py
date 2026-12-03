#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Dual-Channel + Frequency model (DualChannelFreq)

Extends dualchannel.DualChannelMF with a frequency head on the SAME shared factors U, V:

  ch1 p+  = U diag(w1) V^T                    side effect              (unchanged)
  ch2 p-  = U diag(w2) V^T                    indication               (unchanged)
  ch3 mu  = a + U diag(w3) V^T                predicted frequency, standardised logit scale
  ch4 sig = sigma_min + span * sigmoid(b + U diag(w4) V^T)   predicted spread of the reported frequencies (bounded)

Frequency observations are PER LABEL (one drug label = one observation), each an interval [lo, hi] of
the true frequency, recoded identically for everything (see Data_Preparation/build_freq_table.py).

  likelihood="interval" : P(lo < x < hi) under N(mu, sig^2)   (interval-censored; open ends allowed,
                          so "rare" = <0.1% and "0% - 2%" are handled exactly, no midpoint needed)
  likelihood="midpoint" : every observation is collapsed to the logit-midpoint of its (clamped) interval
                          and scored with a Gaussian density (simple baseline for the same architecture)

Observations of one pair are weighted 1/n_obs(pair): the number of labels mentioning a pair says nothing
about its frequency. Pairs without a usable frequency, test pairs and (as before) unknown presence
pairs are never trained.

J = J_presence (DualChannelMF) + gamma * sum_obs w_obs * NLL_obs
    + 1/2 lambda_w (||w3 - 1||^2 + ||w4||^2)

The predictive interval for a (drug, effect) pair is  sigmoid(m0 + s0 (mu +- z_q sig)).
"""
import numpy as np
import pandas as pd
from scipy.special import log_ndtr

from dualchannel import DualChannelMF

LOG2PI = np.log(2 * np.pi)


def logit(p):
    return np.log(p / (1 - p))


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def interval_bounds_logit(lo, hi):
    """Interval in probability -> logit bounds; lo <= 0 / hi >= 1 become open (-inf / +inf)."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    l = np.where(lo <= 0, -np.inf, logit(np.clip(lo, 1e-12, 1 - 1e-12)))
    h = np.where(hi >= 1, np.inf, logit(np.clip(hi, 1e-12, 1 - 1e-12)))
    return l, h


def midpoint_logit(lo, hi, floor=1e-5, ceil=0.5):
    """Point recoding of an interval: logit-midpoint of the interval clamped to [floor, ceil]."""
    l = np.clip(np.asarray(lo, float), floor, ceil)
    h = np.clip(np.asarray(hi, float), floor, ceil)
    return 0.5 * (logit(l) + logit(h))


def _logdiff(a, b):
    return a + np.log1p(-np.exp(b - a))


def interval_logp(zl, zh):
    """log(Phi(zh) - Phi(zl)), stable in both tails; infinite ends allowed."""
    with np.errstate(all="ignore"):
        up = _logdiff(log_ndtr(-zl), log_ndtr(-zh))      # used when zl > 0
        lo = _logdiff(log_ndtr(zh), log_ndtr(zl))
    return np.where(zl > 0, up, lo)


def _logphi(z):
    with np.errstate(all="ignore"):
        return np.where(np.isfinite(z), -0.5 * z * z - 0.5 * LOG2PI, -np.inf)


class DualChannelFreq(DualChannelMF):
    def __init__(self, freq_weight=1.0, sigma_min=0.1, sigma_span=4.9, head_theta=0.1, likelihood="interval",
                 offsets=None, sigma_offsets=False, lambda_off=1.0, w3_target=1.0, lambda_w3=None, **kw):
        """
        offsets       : None | "learned" | "fixed"  per-drug and per-effect offsets in mu (ridge, lambda_off);
                        "fixed" = two-stage: offsets from an additive ridge fit, then frozen; factors fit the rest
        sigma_offsets : per-drug and per-effect offsets in the spread (learned, ridge lambda_off)
        w3_target, lambda_w3 : the factor readout w3 is pulled toward w3_target (1 = original; 0 = factor term
                        is a shrunken correction) with strength lambda_w3 (default lambda_w)
        """
        super().__init__(**kw)
        self.offsets, self.sigma_offsets, self.lambda_off = offsets, bool(sigma_offsets), float(lambda_off)
        self.w3_target = float(w3_target)
        self.lam3 = None if lambda_w3 is None else float(lambda_w3)
        self.sigma_span = float(sigma_span)      # sigma (standardised logit units) lies in [sigma_min, sigma_min + span]
        self.head_theta = float(head_theta)      # AdaGrad step of the new frequency readout parameters
        self.freq_weight = float(freq_weight)
        self.sigma_min = float(sigma_min)
        assert likelihood in ("interval", "midpoint")
        self.likelihood = likelihood

    # ------------------------------------------------------------------ data
    def fix_model(self, W, se_mat, ind_mat, drugMat, targetMat, obs, seed=None):
        """obs: DataFrame with columns i, j (matrix indices in THIS orientation), lo, hi (fractions)."""
        se_mat, ind_mat = np.array(se_mat), np.array(ind_mat)
        drugMat, targetMat = np.array(drugMat), np.array(targetMat)
        self.W = W
        self.num_drugs, self.num_targets = se_mat.shape
        self.set_channels(W, se_mat, ind_mat)
        x, y = np.where((self.Y1 + self.Y2) > 0)
        self.train_drugs, self.train_targets = set(x.tolist()), set(y.tolist())
        self.construct_neighborhood(drugMat, targetMat)
        self._set_freq_data(obs)
        self.AGD_optimization(seed)

    def _set_freq_data(self, obs):
        i, j = obs["i"].values.astype(int), obs["j"].values.astype(int)
        keep = self.W[i, j] == 1                                   # training pairs only
        i, j, lo, hi = i[keep], j[keep], obs["lo"].values[keep], obs["hi"].values[keep]
        mid = midpoint_logit(lo, hi)
        self.m0, self.s0 = float(np.mean(mid)), float(np.std(mid))
        flat = i * self.num_targets + j
        _, inv, cnt = np.unique(flat, return_inverse=True, return_counts=True)
        self.oi, self.oj = i, j
        self.ow = 1.0 / cnt[inv]                                   # 1 / n_obs(pair)
        l, h = interval_bounds_logit(lo, hi)
        self.zl, self.zh = (l - self.m0) / self.s0, (h - self.m0) / self.s0
        self.zm = (mid - self.m0) / self.s0
        self.n_freq_obs, self.n_freq_pairs = len(i), len(cnt)
        if self.lam3 is None: self.lam3 = self.lambda_w
        self.f_rows = np.bincount(i, minlength=self.num_drugs) > 0     # entities with training observations
        self.f_cols = np.bincount(j, minlength=self.num_targets) > 0
        self.r = np.zeros(self.num_drugs); self.c = np.zeros(self.num_targets)
        self.s_off = np.zeros(self.num_drugs); self.t_off = np.zeros(self.num_targets)
        if self.offsets == "fixed":                                   # additive ridge fit on pair medians (z units)
            pm = pd.Series(self.zm).groupby(flat).median()
            ti, tj, tv = pm.index.values // self.num_targets, pm.index.values % self.num_targets, pm.values
            g0 = tv.mean(); ni = np.bincount(ti, minlength=self.num_drugs); nj = np.bincount(tj, minlength=self.num_targets)
            for _ in range(15):
                self.r = np.bincount(ti, tv - g0 - self.c[tj], self.num_drugs) / (ni + self.lambda_off)
                self.c = np.bincount(tj, tv - g0 - self.r[ti], self.num_targets) / (nj + self.lambda_off)

    # ------------------------------------------------------ frequency terms
    def _sigma(self, ls):
        """sigma = sigma_min + span * sigmoid(ls): bounded, so a large optimiser step cannot overflow."""
        s = 1 / (1 + np.exp(-ls))
        return self.sigma_min + self.sigma_span * s, self.sigma_span * s * (1 - s)

    def _freq_eval(self):
        """-> (weighted NLL sum, dNLL/dmu per obs, dNLL/d(ls) per obs); gamma and pair weights included."""
        mu = self.a + ((self.U * self.w3) @ self.V.T)[self.oi, self.oj]
        ls = self.b + ((self.U * self.w4) @ self.V.T)[self.oi, self.oj]
        if self.offsets: mu = mu + self.r[self.oi] + self.c[self.oj]
        if self.sigma_offsets: ls = ls + self.s_off[self.oi] + self.t_off[self.oj]
        sg, dsg_dls = self._sigma(ls)
        if self.likelihood == "midpoint":
            e = (self.zm - mu) / sg
            nll = 0.5 * LOG2PI + np.log(sg) + 0.5 * e * e
            dmu = -e / sg
            dsg = 1 / sg - e * e / sg
        else:
            al, be = (self.zl - mu) / sg, (self.zh - mu) / sg
            lp = interval_logp(al, be)
            with np.errstate(all="ignore"):
                ra, rb = np.exp(_logphi(al) - lp), np.exp(_logphi(be) - lp)
                za = np.where(np.isfinite(al), al * ra, 0.0)
                zb = np.where(np.isfinite(be), be * rb, 0.0)
            nll = -lp
            dmu = (rb - ra) / sg
            dsg = (zb - za) / sg
        g = self.freq_weight * self.ow
        return float(np.sum(g * nll)), g * dmu, g * dsg * dsg_dls

    def _freq_mats(self, gmu, gls):
        n = self.num_drugs * self.num_targets
        flat = self.oi * self.num_targets + self.oj
        Gm = np.bincount(flat, gmu, minlength=n).reshape(self.num_drugs, self.num_targets)
        Gl = np.bincount(flat, gls, minlength=n).reshape(self.num_drugs, self.num_targets)
        return Gm, Gl

    # ------------------------------------------------------------ objective
    def _grads(self, ev, parts):
        """Gradients of the full objective at the current point for the requested parts."""
        _, gmu, gls = ev
        Gm, Gl = self._freq_mats(gmu, gls)
        E = self._residuals()
        ch = ((E[0], self.w1), (E[1], self.w2))
        g = {}
        if "U" in parts:
            g["U"] = (sum((Ec @ self.V) * w for Ec, w in ch) + self.lambda_d * self.U + self.alpha * (self.DL @ self.U)
                      + (Gm @ self.V) * self.w3 + (Gl @ self.V) * self.w4)
        if "V" in parts:
            g["V"] = (sum(Ec.T @ (self.U * w) for Ec, w in ch) + self.lambda_t * self.V + self.beta * (self.TL @ self.V)
                      + Gm.T @ (self.U * self.w3) + Gl.T @ (self.U * self.w4))
        if "heads" in parts:
            g["w1"] = np.einsum("ik,ik->k", self.U, E[0] @ self.V) + self.lambda_w * (self.w1 - 1)
            g["w2"] = np.einsum("ik,ik->k", self.U, E[1] @ self.V) + self.lambda_w * (self.w2 - 1)
            g["w3"] = np.einsum("ik,ik->k", self.U, Gm @ self.V) + self.lam3 * (self.w3 - self.w3_target)
            if self.offsets == "learned":
                g["r"], g["c"] = Gm.sum(1) + self.lambda_off * self.r, Gm.sum(0) + self.lambda_off * self.c
            if self.sigma_offsets:
                g["s"], g["t"] = Gl.sum(1) + self.lambda_off * self.s_off, Gl.sum(0) + self.lambda_off * self.t_off
            g["w4"] = np.einsum("ik,ik->k", self.U, Gl @ self.V) + self.lambda_w * self.w4
            g["a"], g["b"] = float(np.sum(gmu)), float(np.sum(gls))
        return g

    def deriv(self, drug):                       # full gradient wrt U (drug) or V, used by the gradient check
        return self._grads(self._freq_eval(), ("U",) if drug else ("V",))["U" if drug else "V"]

    def _loss(self, ev):
        loss = super().calc_loss()
        loss = loss - ev[0] - 0.5 * self.lam3 * np.sum((self.w3 - self.w3_target) ** 2) - 0.5 * self.lambda_w * np.sum(self.w4 ** 2)
        if self.offsets == "learned": loss -= 0.5 * self.lambda_off * (np.sum(self.r ** 2) + np.sum(self.c ** 2))
        if self.sigma_offsets: loss -= 0.5 * self.lambda_off * (np.sum(self.s_off ** 2) + np.sum(self.t_off ** 2))
        return loss

    def calc_loss(self):
        return self._loss(self._freq_eval())

    # ------------------------------------------------------------- optimiser
    def AGD_optimization(self, seed=None):
        """Alternating AdaGrad (U, then V; the readout vectors and offsets move with the V step)."""
        prng = np.random.RandomState(seed) if seed is not None else np.random
        k = self.num_factors
        self.U = np.sqrt(1 / float(k)) * prng.normal(size=(self.num_drugs, k))
        self.V = np.sqrt(1 / float(k)) * prng.normal(size=(self.num_targets, k))
        self.w1, self.w2, self.w3, self.w4 = np.ones(k), np.ones(k), np.full(k, self.w3_target), np.zeros(k)
        if self.offsets != "fixed": self.r = np.zeros(self.num_drugs); self.c = np.zeros(self.num_targets)
        self.s_off = np.zeros(self.num_drugs); self.t_off = np.zeros(self.num_targets)
        self.a = 0.0
        self.b = float(np.log((1 - self.sigma_min) / (self.sigma_span - (1 - self.sigma_min))))   # sigma_z starts at 1
        acc = {n: np.zeros(k) for n in ("w1", "w2", "w3", "w4")}
        acc["U"], acc["V"], acc["a"], acc["b"] = np.zeros_like(self.U), np.zeros_like(self.V), 0.0, 0.0
        acc["r"], acc["c"] = np.zeros(self.num_drugs), np.zeros(self.num_targets)
        acc["s"], acc["t"] = np.zeros(self.num_drugs), np.zeros(self.num_targets)
        theta = {"U": self.theta, "V": self.theta, "w1": self.theta, "w2": self.theta,
                 "w3": self.head_theta, "w4": self.head_theta, "a": self.head_theta, "b": self.head_theta,
                 "r": self.head_theta, "c": self.head_theta, "s": self.head_theta, "t": self.head_theta}

        def step(name, grad):
            acc[name] = acc[name] + grad ** 2
            return theta[name] / np.sqrt(acc[name]) * grad

        sqrteps = np.sqrt(np.spacing(1))
        ev = self._freq_eval()
        last = self._loss(ev)
        self.n_iter = 0
        for i in range(self.max_iter):
            sU = step("U", self._grads(ev, ("U",))["U"])
            du = np.amax(abs(sU) / (sqrteps + np.amax(abs(self.U))))
            self.U -= sU
            g = self._grads(self._freq_eval(), ("V", "heads"))
            sV = step("V", g["V"])
            dv = np.amax(abs(sV) / (sqrteps + np.amax(abs(self.V))))
            self.V -= sV
            for n in ("w1", "w2", "w3", "w4"):
                setattr(self, n, getattr(self, n) - step(n, g[n]))
            self.a -= step("a", g["a"]); self.b -= step("b", g["b"])
            if self.offsets == "learned":
                self.r -= step("r", g["r"]); self.c -= step("c", g["c"])
            if self.sigma_offsets:
                self.s_off -= step("s", g["s"]); self.t_off -= step("t", g["t"])
            ev = self._freq_eval()
            cur = self._loss(ev)
            rel = (cur - last) / abs(last)
            last = cur
            self.n_iter = i + 1
            m = max(du, dv) if self.monitor == "delta" else abs(rel)
            if m <= self.tolx:
                break

    # ------------------------------------------------------------ prediction
    def _off(self, vec, has, kernel, idx):
        """Offset of an entity; entities without training observations: K2-nearest-neighbour average."""
        if has[idx]: return vec[idx]
        cand = np.where(has)[0]
        w = kernel[idx, cand]; top = np.argsort(w)[::-1][:self.K2]
        return float(w[top] @ vec[cand[top]] / max(w[top].sum(), 1e-12))

    def predict_freq(self, test_data):
        """Predicted frequency distribution (logit scale, original units) for (drug, target) pairs."""
        self.predict_pairs([])                                       # builds neighbour helpers
        mu, sg = [], []
        for d, t in test_data:
            u, v = self._latent(d, t)
            m_ = self.a + np.sum(u * self.w3 * v); l_ = self.b + np.sum(u * self.w4 * v)
            if self.offsets:
                m_ += self._off(self.r, self.f_rows, self.dsMat, d) + self._off(self.c, self.f_cols, self.tsMat, t)
            if self.sigma_offsets:
                l_ += self._off(self.s_off, self.f_rows, self.dsMat, d) + self._off(self.t_off, self.f_cols, self.tsMat, t)
            mu.append(m_); sg.append(self._sigma(l_)[0])
        mu, sg = np.array(mu), np.array(sg)
        return self.m0 + self.s0 * mu, self.s0 * sg

    def ex_evaluation(self, test_data, test_label):
        """Presence evaluation (as DualChannelMF) and frequency outputs stored in pred_res."""
        out = super().ex_evaluation(test_data, test_label)
        self.pred_res["mu_logit"], self.pred_res["sigma_logit"] = self.predict_freq(test_data)
        return out
