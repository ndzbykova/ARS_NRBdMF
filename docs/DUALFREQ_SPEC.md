# Dual-Channel + Frequency model — design spec

Status: implemented and run (see `results/`). Everything below is what was agreed, plus the few places where a choice had to be made.

## 1. Goal

Extend the dual-channel NRBdMF model (side effect / indication, shared factors) with the **frequency** of each side effect, using the per-label frequencies on the SIDER drug pages, so that the model predicts, for a (drug, side effect) pair,

1. whether it is a side effect / indication (as before),
2. the reported frequency, and
3. a **predictive interval** for that frequency (how widely different labels report it), with neighbouring drugs / effects informing the prediction through the same neighbourhood regularization as before.

## 2. Data

Source: 646 saved SIDER 4.x drug pages (HTML). One row per side effect, one coloured square per drug label; the hover text of a square is that label's frequency. All 646 pages were matched to the paper's 646 drugs by PubChem CID (SIDER/STITCH flat id = 1e8 + CID); 485 of the paper's 499 diseases occur on the pages.

Used: only the **per-label squares at MedDRA preferred-term level**. Not used: the page's aggregate "Data for drug" cell (it is just the min–max over labels), the placebo column (ignored for now), "not found on label", "postmarketing" and "no frequency information".

### Recoding of every reported frequency into an interval of the true frequency

| reported text | interval | source |
|---|---|---|
| `13%` | rounding interval [12.5, 13.5]% (half unit of the last digit) | — |
| `6.6% - 12.9%` | [6.6, 12.9]% | as reported |
| frequent | 1% – 100% | SIDER legend |
| infrequent | 0.1% – 1% | SIDER legend |
| rare | < 0.1% | SIDER legend |
| very common | ≥ 10% | EMA/MedDRA frequency convention |
| common | 1% – 10% | EMA/MedDRA frequency convention |
| uncommon | 0.1% – 1% (= SIDER "infrequent") | EMA/MedDRA frequency convention |
| very rare | < 0.01% | EMA/MedDRA frequency convention |

Several words in one square → union of their intervals (`uncommon, common` → 0.1–10%). Word + number → the number. Lower bound 0% and upper bound 100% are open ends. The same recoding is applied to every model and baseline. 21 label squares with unreadable text were dropped.

Result (`Data/frequency/build_report.txt`): 54,614 observations (39,291 word, 7,831 point, 7,492 range) on **5,733 side-effect pairs** — 2,489 with at least one number, 3,244 word-only — covering 414 drugs and 319 side effects; 31.5% of the 18,178 side-effect pairs of the matrix. Pairs with only "postmarketing" or no frequency (12,445) are never trained.

## 3. Model

Shared factors U (drugs × k), V (effects × k), k = 50. Four outputs:

| channel | output | trained on |
|---|---|---|
| 1 | p⁺ = U diag(w₁) Vᵀ (side effect) | all labeled training pairs |
| 2 | p⁻ = U diag(w₂) Vᵀ (indication) | all labeled training pairs |
| 3 | μ = a + U diag(w₃) Vᵀ (frequency, standardised logit scale) | frequency observations |
| 4 | σ = σ_min + span·sigmoid(b + U diag(w₄) Vᵀ) (spread) | frequency observations |

Presence part: unchanged from the dual-channel model (conflict pairs (1,1), unknowns not trained, masked squared loss, ranking score s = p⁺ − p⁻).

Frequency part: standardise logit-midpoints of the training observations (m₀, s₀), then

* `interval` likelihood (main): each observation contributes −log P(lo < x < hi), x ~ N(μ, σ²); open ends allowed.
* `midpoint` likelihood (simple baseline of the same architecture): each observation is collapsed to the logit-midpoint of its interval (clamped to [0.001%, 50%]) and scored with a Gaussian density.

The observations of one pair are weighted 1/n so a pair with many labels does not dominate.

Objective: J = J_presence + γ · Σ w_obs NLL_obs + ½ λ_w (‖w₃ − 1‖² + ‖w₄‖²), with γ = 1, λ_w = 0.625.

Predictive interval for a pair: sigmoid(m₀ + s₀(μ ± z σ)), z = 0.674 / 1.282 / 1.96 for 50 / 80 / 95%. Neighbour information: the neighbourhood regularization on U and V (K1 = 5) and, for unseen drugs/effects, the K2 = 5 neighbour-averaged latent vectors (as NRBdMF).

Hyper-parameters: the paper's fixed values (λ_d = λ_t = 0.625, α = β = 0.1, K1 = K2 = 5, 50 factors, tolx = 1e-4, pw = nw = 1). New: γ = 1, σ_min = 0.1 and span = 4.9 (standardised units), λ_w = 0.625, AdaGrad step 0.1 for the new frequency parameters (w₃, w₄, a, b).

Deviations and why:

* **σ is bounded by a sigmoid** — with an unbounded exponential, the first AdaGrad step made σ overflow (≈1e20).
* **Step 0.1 for the new frequency parameters** — at 1.0 the spread saturated at its maximum within a few iterations and the model collapsed (stopped after 27 iterations). 0.1 trains normally.
* **The readout/offset steps share the V step** (two frequency evaluations per iteration instead of four). Gradients were verified against finite differences (error ≈ 1e-7, both likelihoods, open-ended intervals included).

## 4. Splits

* **CVS2 / CVS3**: the repo's pickles (seed 123, 10 folds), identical to the earlier experiment. Frequency observations are used for training only on training pairs.
* **CVS1 (new)**: random pairs, 10 folds, seed 123, same pickle format (`Data/cvs_data/simple_CVS1_NRBdMF.pkl`). This is the main setting for frequency, because a held-out pair there has a known drug and a known effect.

## 5. Evaluation

Presence (same as before): side-effect AUPR/AUROC, indication AUPR/AUROC, ES; compared between DualChannel (presence only) and DualFreq.

Frequency, on held-out pairs that have frequency observations:

* **MAE (log10)** of the predicted median frequency vs the median of the pair's *numeric* observations; Spearman correlation.
* **Class accuracy**, 3 SIDER classes (rare < 0.1%, infrequent 0.1–1%, frequent ≥ 1%) against the pair's median interval midpoint; reported for all pairs and for word-only pairs.
* **Calibration** at 50/80/95%: share of held-out *numeric label observations* whose midpoint falls inside the predictive interval; mean 95% interval width in log10 units.
* **Interval log-likelihood**: mean log-probability the predictive distribution gives to the reported interval (numeric and word observations separately); higher is better and it is comparable across all models.

Baselines (training observations only, same Gaussian predictive form): **Global median** (constant mean, σ = SD of training midpoints) and **Additive row+column** (ridge-shrunk drug and effect effects; unseen drug/effect = similarity-weighted average of its 5 nearest training neighbours; σ = residual SD).

Sensitivity: γ ∈ {0.1, 1, 10} for the interval model. One seed (123) and 10 folds, as in the repo; numeric held-out sets are small (about 250 numeric and 570 frequency pairs per fold), so differences should be read against the fold-to-fold spread.

## 6. Known limits

* Pairs with a reported frequency are probably not a random sample of all side effects (selection bias); not modelled.
* A reported range such as `6.6% – 12.9%` is treated as an interval containing the frequency; in labels it often reflects different studies, so it is only an approximation.
* "rare" differs between conventions (EMA 0.01–0.1% vs SIDER < 0.1%); SIDER's legend is used.
* The placebo column (1,108 pairs have a number) and "not found on label" are recorded in the pages but unused.
