#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DualChannelUW: DualChannelPlus with weighted unknown cells (one-class CF style, Pan et al. 2008).

Unknown training cells (training pair, no side effect and no indication recorded) enter the loss with target
(0, 0) (or the base rate, see unk_target) and a small weight, instead of weight 0.

  alpha_unk   : total weight of the unknown cells / total weight of the labelled cells (OCCF alpha).
                float (both channels) or (alpha_side_effect, alpha_indication). 0 = current model.
  scheme      : how the unknown weight is distributed over the unknown cells
                "uniform" : equal weight
                "drug"    : proportional to the drug's number of labelled training cells (OCCF user-oriented)
                "term"    : proportional to (labelled count of the term + 1) ** expo  (expo > 0: eALS popularity,
                            expo < 0: OCCF item-oriented, rare terms get more weight)
  nb_strength : lambda in [0, 1]. Neighbour-aware weights (our own heuristic, not from the OCCF papers): the weight of an unknown
                cell is multiplied by (1 - lambda * share), share = similarity-weighted fraction of the drug's nb_k most similar
                labelled training drugs that have that side effect (channel 1) or indication (channel 2). An effect that similar
                drugs have is more likely unrecorded than truly absent, so its zero is pushed down less.
  nb_k        : number of neighbours (default 5 = K1)
  nb_normalize: True -> rescale so the total unknown weight stays alpha x labelled weight (only redistributes);
                False (default) -> the total shrinks.
  unk_target  : 0.0, or "base" -> per-channel base rate of positives among training cells.
The contrast term stays on labelled cells only.
"""
import numpy as np
from dualchannel_plus import DualChannelPlus


def apply_unknown_weights(self, W):
    """Builds Rch / Rcon (and optionally the base-rate targets) on a model whose set_channels already ran.
    The model needs the attributes alpha_unk, scheme, expo, unk_target, nb_strength, nb_k, nb_normalize, _drugMat."""
    W = np.asarray(W, float)
    labeled = np.clip(self.Y1 + self.Y2, 0, 1)
    self.labeled = labeled
    unk = W * (1 - labeled)
    if self.scheme == "uniform":
        S = np.ones_like(W)
    elif self.scheme == "drug":
        S = np.tile(labeled.sum(1, keepdims=True), (1, W.shape[1]))
    else:
        S = np.tile((labeled.sum(0, keepdims=True) + 1.0) ** self.expo, (W.shape[0], 1))
    S = S * unk
    a = self.alpha_unk if isinstance(self.alpha_unk, (tuple, list)) else (self.alpha_unk, self.alpha_unk)
    tot = float(np.sum(self.R))
    mult = [np.ones_like(W), np.ones_like(W)]
    self.nb_share = None
    if self.nb_strength > 0:
        assert self._drugMat is not None, "nb_strength > 0 needs fix_model (drug similarity matrix)"
        self.nb_share = [self._neighbour_share(Y, labeled) for Y in (self.Y1, self.Y2)]
        mult = [np.clip(1 - self.nb_strength * sh, 0, 1) for sh in self.nb_share]
    self.Rcon = self.R
    self.Rch = []
    for c in range(2):
        Sc = S * mult[c]
        if self.nb_normalize and Sc.sum() > 0: base = Sc / Sc.sum() * tot
        else: base = Sc / S.sum() * tot if S.sum() > 0 else Sc
        self.Rch.append(self.R + float(a[c]) * base)
    if self.unk_target == "base":
        n_tr = float(np.sum(W))
        p1, p2 = float(self.Y1.sum()) / n_tr, float(self.Y2.sum()) / n_tr
        self.Y1 = self.Y1 + p1 * unk
        self.Y2 = self.Y2 + p2 * unk
    elif self.unk_target not in (0, 0.0):
        raise ValueError("unk_target must be 0 or 'base'")



def _neighbour_share(self, Y, labeled):
    """share[i, j] = similarity-weighted fraction of drug i's nb_k nearest labelled drugs with Y[k, j] = 1."""
    S = np.array(self._drugMat, float)
    np.fill_diagonal(S, -np.inf)
    S[:, labeled.sum(1) == 0] = -np.inf               # only drugs with training labels can be neighbours
    k = min(self.nb_k, int((labeled.sum(1) > 0).sum()) - 1)
    idx = np.argsort(-S, axis=1)[:, :k]
    w = np.take_along_axis(S, idx, axis=1).clip(min=1e-12)
    w = w / w.sum(1, keepdims=True)
    share = np.zeros_like(Y, dtype=float)
    for r in range(k): share += w[:, r:r + 1] * (Y[idx[:, r]] > 0)
    return share



class DualChannelUW(DualChannelPlus):
    def __init__(self, alpha_unk=0.0, scheme="uniform", expo=0.0, unk_target=0.0, nb_strength=0.0, nb_k=5,
                 nb_normalize=False, **kw):
        super().__init__(**kw)
        self.nb_strength, self.nb_k, self.nb_normalize = float(nb_strength), int(nb_k), bool(nb_normalize)
        self._drugMat = None
        assert scheme in ("uniform", "drug", "term")
        self.alpha_unk = alpha_unk
        self.scheme, self.expo, self.unk_target = scheme, float(expo), unk_target

    def set_channels(self, W, se_mat, ind_mat):
        super().set_channels(W, se_mat, ind_mat)
        apply_unknown_weights(self, W)

    _neighbour_share = _neighbour_share

    def fix_model(self, W, se_mat, ind_mat, drugMat, targetMat, seed=None):
        se_mat, ind_mat = np.array(se_mat), np.array(ind_mat)
        drugMat, targetMat = np.array(drugMat), np.array(targetMat)
        self._drugMat = drugMat
        self.W = W
        self.num_drugs, self.num_targets = se_mat.shape
        self.set_channels(W, se_mat, ind_mat)
        x, y = np.where(self.labeled > 0)
        self.train_drugs, self.train_targets = set(x.tolist()), set(y.tolist())
        self.construct_neighborhood(drugMat, targetMat)
        self.AGD_optimization(seed)
