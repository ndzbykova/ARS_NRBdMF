#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Dual-Channel NRBdMF (DualChannelMF)

Built on top of nrbdmf.NRBdMF (Azuma, Mizuno & Kusuhara, JCIM 2023) -- the neighborhood
regularisation (Laplacians over the K1 nearest neighbours), the AdaGrad optimiser, the
early-stopping rule and the K2-neighbour prediction for unseen drugs / targets are inherited
unchanged. What changes is how labels and outputs are represented:

  1. Label recoding (two channels instead of one +1/-1 matrix)
         side effect  -> ch1 = 1, ch2 = 0        (1,0)
         indication   -> ch1 = 0, ch2 = 1        (0,1)
         both         -> ch1 = 1, ch2 = 1        (1,1)  [conflict pairs kept; paper sets them to 0]
         unknown      -> not trained (ignored in BOTH channels, like missing_base=0 in NRBdMF)
  2. Shared factors      U (drugs x k), V (targets x k) are common to both channels
  3. Channel readout     p+ = U diag(w1) V^T ,  p- = U diag(w2) V^T      (w1, w2 in R^k)
  4. Ranking score       s = p+ - p-   =  U diag(w1 - w2) V^T

Objective (masked squared loss, linear readout -- the closest analogue of NRBdMF eq. 6):

  J = 1/2 sum_c || R o (Y_c - U diag(w_c) V^T) ||_F^2
      + 1/2 tr[U^T (lambda_d I + alpha L_d) U] + 1/2 tr[V^T (lambda_t I + beta L_t) V]
      + 1/2 lambda_w sum_c || w_c - 1 ||^2

R is non-zero only on observed (side-effect and/or indication) training pairs, so unknown pairs
and held-out test pairs never contribute to the loss.

The only term that does not exist in NRBdMF is the last one. Without it U and V could shrink while
w grows and the lambda penalties would be dodged, so w is pulled toward 1 (lambda_w, default =
lambda_d = 0.625, i.e. no new free hyperparameter value is introduced).

Usage (same call pattern as NRBdMF.fix_model):
    m = DualChannelMF(...)
    m.fix_model(W, se_mat, ind_mat, drugMat, targetMat, seed)
    m.ex_evaluation(test_data, test_label)    # test_label in {-1,0,+1} as in the repo's pickles
"""
import copy
import numpy as np
import pandas as pd

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import paths                      # makes the original NRBdMF repository importable (see paths.py)
import nrbdmf
from nrbdmf import calc_auc_aupr


class DualChannelMF(nrbdmf.NRBdMF):
    def __init__(self, cfix=1, K1=5, K2=5, num_factors=50, theta=1.0, lambda_d=0.625, lambda_t=0.625,
                 alpha=0.1, beta=0.1, lambda_w=0.625, max_iter=5000, tolx=1e-4,
                 positive_weight=1, negative_weight=1, conflict="both", monitor="loss",
                 monitor_masked=False, verbose=False):
        """
        conflict : "both"   -> pairs registered as side effect AND indication become (1,1)   [this study]
                   "ignore" -> such pairs are not trained (the paper's 0 label), for ablation
        monitor_masked : False -> early-stopping loss computed like the original NRBdMF.calc_loss
                                  (over all matrix entries, unknowns counted as 0). True -> loss over
                                  trained pairs only (the true objective J).
        """
        super().__init__(cfix=cfix, K1=K1, K2=K2, num_factors=num_factors, theta=theta,
                         lambda_d=lambda_d, lambda_t=lambda_t, alpha=alpha, beta=beta,
                         max_iter=max_iter, tolx=tolx, positive_weight=positive_weight,
                         negative_weight=negative_weight, missing_base=0, monitor=monitor,
                         indicator=True, half_mask=False, verbose=verbose)
        self.lambda_w = float(lambda_w)
        self.conflict = conflict
        self.monitor_masked = monitor_masked

    # ------------------------------------------------------------------ data
    def set_channels(self, W, se_mat, ind_mat):
        """Recode training labels into the two channels and the loss-weight matrix R."""
        se = (np.array(se_mat) == 1).astype(float) * W      # side effect, training pairs only
        ind = (np.array(ind_mat) == 1).astype(float) * W    # indication, training pairs only
        both = se * ind
        if self.conflict == "ignore":
            se, ind = se * (1 - both), ind * (1 - both)
        elif self.conflict != "both":
            raise ValueError("conflict must be 'both' or 'ignore'")
        self.Y1, self.Y2 = se, ind                          # ch1 = side effect, ch2 = indication
        labeled = np.clip(se + ind, 0, 1)                   # observed pairs; unknowns stay 0 -> ignored
        both = se * ind
        pw, nw = self.positive_weight, self.negative_weight
        # weight follows the label type: side-effect pw, indication nw, conflict -> mean of the two
        self.R = labeled * np.where(both == 1, 0.5 * (pw + nw), np.where(se == 1, pw, nw))
        self.intMat = se - ind                              # +1 / -1 / 0 view (kept for repo helpers)

    def fix_model(self, W, se_mat, ind_mat, drugMat, targetMat, seed=None):
        se_mat, ind_mat = np.array(se_mat), np.array(ind_mat)
        drugMat, targetMat = np.array(drugMat), np.array(targetMat)
        self.W = W
        self.num_drugs, self.num_targets = se_mat.shape
        self.set_channels(W, se_mat, ind_mat)
        x, y = np.where((self.Y1 + self.Y2) > 0)
        self.train_drugs, self.train_targets = set(x.tolist()), set(y.tolist())
        self.construct_neighborhood(drugMat, targetMat)
        self.AGD_optimization(seed)

    # ------------------------------------------------------- objective pieces
    def _channels(self):
        return ((self.Y1, self.w1), (self.Y2, self.w2))

    def _residuals(self):
        """E_c = R o (U diag(w_c) V^T - Y_c) for both channels."""
        return [self.R * ((self.U * w) @ self.V.T - Y) for Y, w in self._channels()]

    def deriv(self, drug):
        E = self._residuals()
        if drug:   # dJ/dU
            g = sum((Ec @ self.V) * w for Ec, (_, w) in zip(E, self._channels()))
            return g + self.lambda_d * self.U + self.alpha * (self.DL @ self.U)
        # dJ/dV
        g = sum(Ec.T @ (self.U * w) for Ec, (_, w) in zip(E, self._channels()))
        return g + self.lambda_t * self.V + self.beta * (self.TL @ self.V)

    def deriv_w(self):
        E = self._residuals()
        g1 = np.einsum("ik,ik->k", self.U, E[0] @ self.V) + self.lambda_w * (self.w1 - 1)
        g2 = np.einsum("ik,ik->k", self.U, E[1] @ self.V) + self.lambda_w * (self.w2 - 1)
        return g1, g2

    def calc_loss(self):
        """Negative objective (same sign convention as NRBdMF.calc_loss)."""
        loss = 0.0
        for Y, w in self._channels():
            tmp = Y - (self.U * w) @ self.V.T
            if self.monitor_masked:
                loss -= 0.5 * np.sum(self.R * tmp * tmp)
            else:
                loss -= 0.5 * np.sum(tmp * tmp)
            loss -= 0.5 * self.lambda_w * np.sum((w - 1) ** 2)
        loss -= 0.5 * self.lambda_d * np.sum(np.square(self.U)) + 0.5 * self.lambda_t * np.sum(np.square(self.V))
        loss -= 0.5 * self.alpha * np.sum(self.U * (self.DL @ self.U))
        loss -= 0.5 * self.beta * np.sum(self.V * (self.TL @ self.V))
        return loss

    # ------------------------------------------------------------- optimiser
    def AGD_optimization(self, seed=None):
        """Alternating AdaGrad on U, V (as NRBdMF) plus the two readout vectors w1, w2."""
        prng = np.random.RandomState(seed) if seed is not None else np.random
        k = self.num_factors
        self.U = np.sqrt(1 / float(k)) * prng.normal(size=(self.num_drugs, k))
        self.V = np.sqrt(1 / float(k)) * prng.normal(size=(self.num_targets, k))
        self.w1, self.w2 = np.ones(k), np.ones(k)           # identical start; gradients differ via Y_c
        gU, gV = np.zeros_like(self.U), np.zeros_like(self.V)
        g1, g2 = np.zeros(k), np.zeros(k)
        sqrteps = np.sqrt(np.spacing(1))
        last = self.calc_loss()
        self.n_iter = 0
        for i in range(self.max_iter):
            dg = self.deriv(True)
            gU += dg ** 2
            step = self.theta / np.sqrt(gU)
            du = np.amax(abs(step * dg) / (sqrteps + np.amax(abs(self.U))))
            self.U -= step * dg

            tg = self.deriv(False)
            gV += tg ** 2
            step = self.theta / np.sqrt(gV)
            dv = np.amax(abs(step * tg) / (sqrteps + np.amax(abs(self.V))))
            self.V -= step * tg

            d1, d2 = self.deriv_w()
            g1 += d1 ** 2
            g2 += d2 ** 2
            self.w1 -= self.theta / np.sqrt(g1) * d1
            self.w2 -= self.theta / np.sqrt(g2) * d2

            cur = self.calc_loss()
            rel = (cur - last) / abs(last)
            last = cur
            self.n_iter = i + 1
            m = max(du, dv) if self.monitor == "delta" else abs(rel)
            if self.monitor not in ("delta", "loss"):
                raise ValueError("! Inappropriate monitaring target !")
            if m <= self.tolx:
                break

    # ------------------------------------------------------------ prediction
    def _latent(self, d, t):
        """Latent vectors for a (drug, target) pair; unseen ones are K2-neighbour averages (as NRBdMF)."""
        dinx, tinx = self._dinx, self._tinx
        if d in self.train_drugs:
            u = self.U[d]
        else:
            ii = np.argsort(self._DS[d])[::-1][:self.K2]
            u = self._DS[d, ii] @ self.U[dinx[ii]] / np.sum(self._DS[d, ii])
        if t in self.train_targets:
            v = self.V[t]
        else:
            jj = np.argsort(self._TS[t])[::-1][:self.K2]
            v = self._TS[t, jj] @ self.V[tinx[jj]] / np.sum(self._TS[t, jj])
        return u, v

    def predict_pairs(self, test_data):
        """Return p+, p-, s = p+ - p- for a list of (drug, target) index pairs."""
        self._dinx = np.array(sorted(self.train_drugs))
        self._tinx = np.array(sorted(self.train_targets))
        self._DS = self.dsMat[:, self._dinx]
        self._TS = self.tsMat[:, self._tinx]
        pp, pn = [], []
        for d, t in test_data:
            u, v = self._latent(d, t)
            pp.append(np.sum(u * self.w1 * v))
            pn.append(np.sum(u * self.w2 * v))
        pp, pn = np.array(pp), np.array(pn)
        return pp, pn, pp - pn

    def ex_evaluation(self, test_data, test_label):
        """
        CVS2 / CVS3 evaluation with the same conventions as NRBdMF.ex_evaluation:
        side-effect AUROC/AUPR use s, indication AUROC/AUPR use -s, labels from test_label (-1/0/+1).
        Also stores p+, p-, s in self.pred_res.
        """
        pp, pn, s = self.predict_pairs(test_data)
        self.pred_res = pd.DataFrame({"scores": s, "p_plus": pp, "p_minus": pn, "label": test_label})
        lab = np.asarray(test_label)
        posi_auroc, posi_aupr = calc_auc_aupr((lab >= 1).astype(int).tolist(), s.tolist(),
                                              title="side effects", verbose=self.verbose)
        nega_auroc, nega_aupr = calc_auc_aupr((lab == -1).astype(int).tolist(), (-s).tolist(),
                                              title="indications", verbose=self.verbose)
        return (posi_auroc, posi_aupr), (nega_auroc, nega_aupr)
