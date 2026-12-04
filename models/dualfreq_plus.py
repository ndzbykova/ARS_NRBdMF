#!/usr/bin/env python3
"""
DualChannelFreqPlus: the frequency model (dualfreq.DualChannelFreq) on top of the IMPROVED presence part of
dualchannel_plus.DualChannelPlus: indication weight, logistic loss, contrast loss.
Only the presence residuals, the presence loss, the contrast target and the presence prediction are replaced;
the frequency head, offsets, shrinkage, optimiser and frequency prediction are those of DualChannelFreq.
"""
import numpy as np
from dualfreq import DualChannelFreq
from dualchannel_plus import DualChannelPlus
from dualchannel_uw import apply_unknown_weights


class DualChannelFreqPlus(DualChannelFreq):
    def __init__(self, contrast_weight=3.0, loss="logistic", alpha_unk=0.0, scheme="uniform", expo=0.0, unk_target=0.0, **kw):
        kw.setdefault("negative_weight", 3)
        kw.setdefault("offsets", "learned"); kw.setdefault("sigma_offsets", True)
        kw.setdefault("w3_target", 0.0); kw.setdefault("lambda_w3", 20.0); kw.setdefault("freq_weight", 0.1)
        super().__init__(**kw)
        assert loss in ("squared", "logistic")
        self.kappa, self.loss_type, self.delta_lambda = float(contrast_weight), loss, None
        # weighted unknown cells (see dualchannel_uw); alpha_unk = 0 -> unknown cells ignored, as before
        self.alpha_unk, self.scheme, self.expo, self.unk_target = alpha_unk, scheme, float(expo), unk_target
        self.nb_strength, self.nb_k, self.nb_normalize, self._drugMat = 0.0, 5, False, None

    def set_channels(self, W, se_mat, ind_mat):
        super().set_channels(W, se_mat, ind_mat)
        if np.any(np.asarray(self.alpha_unk, float) > 0):
            apply_unknown_weights(self, W)
        self.T = self.Y1 - self.Y2

    # presence parts borrowed from DualChannelPlus (no channel offsets here)
    _G = DualChannelPlus._G
    _Rc = DualChannelPlus._Rc
    _Rcon = DualChannelPlus._Rcon
    predict_pairs = DualChannelPlus.predict_pairs

    def _eff(self):
        return [self.U, self.U], [self.V, self.V]

    def _z(self, Uc, Vc):
        return [(Uc[0] * self.w1) @ Vc[0].T, (Uc[1] * self.w2) @ Vc[1].T]

    def _residuals(self):
        Uc, Vc = self._eff()
        return self._G(self._z(Uc, Vc))

    def _loss(self, ev):
        loss = DualChannelPlus.calc_loss(self)                        # presence part incl. U/V/w1/w2 regularisation
        loss = loss - ev[0] - 0.5 * self.lam3 * np.sum((self.w3 - self.w3_target) ** 2) - 0.5 * self.lambda_w * np.sum(self.w4 ** 2)
        if self.offsets == "learned": loss -= 0.5 * self.lambda_off * (np.sum(self.r ** 2) + np.sum(self.c ** 2))
        if self.sigma_offsets: loss -= 0.5 * self.lambda_off * (np.sum(self.s_off ** 2) + np.sum(self.t_off ** 2))
        return loss
