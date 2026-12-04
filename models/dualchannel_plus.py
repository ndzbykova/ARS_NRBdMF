#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DualChannelPlus: dual-channel model with optional improvements (pilot).

  contrast_weight kappa : adds 1/2 kappa || R o (T - (z1 - z2)) ||^2, T = Y1 - Y2 in {+1 side effect,
                          -1 indication, 0 conflict}: trains the ranking contrast s = p+ - p- directly
                          (NRBdMF's single signed matrix optimises this quantity).
  loss = "logistic"     : sigmoid outputs p_c = sigmoid(z_c) with cross-entropy on observed pairs (NRLMF-style)
  delta_lambda          : channel-specific offsets U_c = U + dU_c, V_c = V + dV_c (L2 penalty delta_lambda);
                          the shared factors stay the common part, the offsets let each channel deviate.
  positive_weight / negative_weight (inherited): weight of side-effect-only / indication-only pairs.

Everything else (neighbourhood regularisation, AdaGrad, early stopping, K2-neighbour prediction for unseen
drugs / diseases, unknowns not trained, conflicts = (1,1)) is as in DualChannelMF.
"""
import numpy as np
from dualchannel import DualChannelMF


def _sig(z):
    return 1 / (1 + np.exp(-z))


class DualChannelPlus(DualChannelMF):
    def __init__(self, contrast_weight=0.0, loss="squared", delta_lambda=None, **kw):
        super().__init__(**kw)
        assert loss in ("squared", "logistic")
        self.kappa = float(contrast_weight)
        self.loss_type = loss
        self.delta_lambda = delta_lambda

    # ----------------------------------------------------------------- pieces
    def _Rc(self, c):
        """Loss weights of channel c (subclasses may give unknown cells a weight; default: self.R)."""
        return self.Rch[c] if hasattr(self, "Rch") else self.R

    def _Rcon(self):
        """Weights of the contrast term (labelled cells only unless a subclass says otherwise)."""
        return self.Rcon if hasattr(self, "Rcon") else self.R

    def _eff(self):
        if self.delta_lambda is None:
            return [self.U, self.U], [self.V, self.V]
        return [self.U + self.dU[0], self.U + self.dU[1]], [self.V + self.dV[0], self.V + self.dV[1]]

    def _z(self, Uc, Vc):
        return [(Uc[0] * self.w1) @ Vc[0].T, (Uc[1] * self.w2) @ Vc[1].T]

    def _G(self, z):
        """dData/dz_c (m x n) for both channels."""
        Y = (self.Y1, self.Y2)
        if self.loss_type == "logistic":
            G = [self._Rc(c) * (_sig(z[c]) - Y[c]) for c in range(2)]
            if self.kappa > 0:      # squared contrast on probabilities: (p+ - p-) vs T
                pp, pn = _sig(z[0]), _sig(z[1])
                Es = self.kappa * self._Rcon() * ((pp - pn) - self.T)
                G = [G[0] + Es * pp * (1 - pp), G[1] - Es * pn * (1 - pn)]
        else:
            G = [self._Rc(c) * (z[c] - Y[c]) for c in range(2)]
            if self.kappa > 0:
                Es = self.kappa * self._Rcon() * ((z[0] - z[1]) - self.T)
                G = [G[0] + Es, G[1] - Es]
        return G

    def _grads(self, parts):
        Uc, Vc = self._eff()
        G = self._G(self._z(Uc, Vc))
        w = (self.w1, self.w2)
        g = {}
        if "U" in parts:
            Su = [(G[c] @ Vc[c]) * w[c] for c in range(2)]
            g["U"] = Su[0] + Su[1] + self.lambda_d * self.U + self.alpha * (self.DL @ self.U)
            if self.delta_lambda is not None:
                g["dU"] = [Su[c] + self.delta_lambda * self.dU[c] for c in range(2)]
        if "V" in parts:
            Sv = [G[c].T @ (Uc[c] * w[c]) for c in range(2)]
            g["V"] = Sv[0] + Sv[1] + self.lambda_t * self.V + self.beta * (self.TL @ self.V)
            if self.delta_lambda is not None:
                g["dV"] = [Sv[c] + self.delta_lambda * self.dV[c] for c in range(2)]
        if "w" in parts:
            g["w1"] = np.einsum("ik,ik->k", Uc[0], G[0] @ Vc[0]) + self.lambda_w * (self.w1 - 1)
            g["w2"] = np.einsum("ik,ik->k", Uc[1], G[1] @ Vc[1]) + self.lambda_w * (self.w2 - 1)
        return g

    def calc_loss(self):
        Uc, Vc = self._eff()
        z = self._z(Uc, Vc)
        Y = (self.Y1, self.Y2)
        loss = 0.0
        for c in range(2):
            if self.loss_type == "logistic":
                p = np.clip(_sig(z[c]), 1e-12, 1 - 1e-12)
                loss -= np.sum(self._Rc(c) * -(Y[c] * np.log(p) + (1 - Y[c]) * np.log(1 - p)))
            else:
                tmp = Y[c] - z[c]
                loss -= 0.5 * np.sum((self._Rc(c) if self.monitor_masked else 1.0) * tmp * tmp)
            loss -= 0.5 * self.lambda_w * np.sum(((self.w1, self.w2)[c] - 1) ** 2)
        if self.kappa > 0:
            d = ((_sig(z[0]) - _sig(z[1])) if self.loss_type == "logistic" else (z[0] - z[1])) - self.T
            loss -= 0.5 * self.kappa * np.sum(self._Rcon() * d * d)
        loss -= 0.5 * self.lambda_d * np.sum(self.U ** 2) + 0.5 * self.lambda_t * np.sum(self.V ** 2)
        loss -= 0.5 * self.alpha * np.sum(self.U * (self.DL @ self.U)) + 0.5 * self.beta * np.sum(self.V * (self.TL @ self.V))
        if self.delta_lambda is not None:
            loss -= 0.5 * self.delta_lambda * sum(np.sum(a ** 2) for a in self.dU + self.dV)
        return loss

    # -------------------------------------------------------------- optimiser
    def AGD_optimization(self, seed=None):
        prng = np.random.RandomState(seed) if seed is not None else np.random
        k = self.num_factors
        self.T = self.Y1 - self.Y2
        self.U = np.sqrt(1 / float(k)) * prng.normal(size=(self.num_drugs, k))
        self.V = np.sqrt(1 / float(k)) * prng.normal(size=(self.num_targets, k))
        self.w1, self.w2 = np.ones(k), np.ones(k)
        self.dU = [np.zeros_like(self.U), np.zeros_like(self.U)]
        self.dV = [np.zeros_like(self.V), np.zeros_like(self.V)]
        acc = dict(U=np.zeros_like(self.U), V=np.zeros_like(self.V), w1=np.zeros(k), w2=np.zeros(k),
                   dU=[np.zeros_like(self.U), np.zeros_like(self.U)], dV=[np.zeros_like(self.V), np.zeros_like(self.V)])

        def st(a, grad):
            a += grad ** 2
            return self.theta / np.sqrt(a) * grad

        sqrteps = np.sqrt(np.spacing(1))
        last = self.calc_loss()
        self.n_iter = 0
        for i in range(self.max_iter):
            g = self._grads(("U",))
            s = st(acc["U"], g["U"]); du = np.amax(abs(s) / (sqrteps + np.amax(abs(self.U)))); self.U -= s
            if self.delta_lambda is not None:
                for c in range(2): self.dU[c] -= 0.1 * st(acc["dU"][c], g["dU"][c])
            g = self._grads(("V",))
            s = st(acc["V"], g["V"]); dv = np.amax(abs(s) / (sqrteps + np.amax(abs(self.V)))); self.V -= s
            if self.delta_lambda is not None:
                for c in range(2): self.dV[c] -= 0.1 * st(acc["dV"][c], g["dV"][c])
            g = self._grads(("w",))
            self.w1 -= st(acc["w1"], g["w1"]); self.w2 -= st(acc["w2"], g["w2"])
            cur = self.calc_loss()
            rel = (cur - last) / abs(last)
            last = cur
            self.n_iter = i + 1
            m = max(du, dv) if self.monitor == "delta" else abs(rel)
            if m <= self.tolx:
                break

    # ------------------------------------------------------------- prediction
    def predict_pairs(self, test_data):
        self._dinx = np.array(sorted(self.train_drugs)); self._tinx = np.array(sorted(self.train_targets))
        DS, TS = self.dsMat[:, self._dinx], self.tsMat[:, self._tinx]
        self._DS, self._TS = DS, TS
        Uc, Vc = self._eff()
        w = (self.w1, self.w2)
        out = [[], []]
        for d, t in test_data:
            if d in self.train_drugs: ud = None
            else:
                ii = np.argsort(DS[d])[::-1][:self.K2]; wd = DS[d, ii] / np.sum(DS[d, ii]); nd = self._dinx[ii]
            if t in self.train_targets: vt = None
            else:
                jj = np.argsort(TS[t])[::-1][:self.K2]; wt = TS[t, jj] / np.sum(TS[t, jj]); nt = self._tinx[jj]
            for c in range(2):
                u = Uc[c][d] if d in self.train_drugs else wd @ Uc[c][nd]
                v = Vc[c][t] if t in self.train_targets else wt @ Vc[c][nt]
                out[c].append(np.sum(u * w[c] * v))
        zp, zn = np.array(out[0]), np.array(out[1])
        if self.loss_type == "logistic":
            zp, zn = _sig(zp), _sig(zn)
        return zp, zn, zp - zn
