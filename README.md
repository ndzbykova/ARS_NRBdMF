# Dual-channel NRBdMF: side-effect / indication / frequency prediction

Extension of **NRBdMF** (Azuma, Mizuno & Kusuhara, *J. Chem. Inf. Model.* 2023; <https://github.com/mizuno-group/NRBdMF>),
which predicts drug side effects and indications from a 646 drugs x 499 diseases matrix built from SIDER.
This repository holds two additions, the experiments that led to them, and a script that re-runs the final comparison.

1. **Dual-channel presence model.** Side effects go to channel (1,0), indications to (0,1), conflicts to (1,1), unknown pairs are ignored.
   The score is p+ - p-, but the two probabilities are also available separately.
2. **Dual-channel + frequency model.** The same skeleton also predicts the SIDER side-effect frequency, with a predictive interval
   (interval-censored Gaussian likelihood, per-drug / per-side-effect offsets, built-in calibration on held-out drugs/diseases, 80% level).

## Final models

| | Final choice |
|---|---|
| Presence | dual channel + indication weight 3 + logistic loss + contrast loss (k=3). "Indication x3 only" is reported as a comparison. |
| Frequency | improved dual channel + per-drug and per-side-effect offsets on level and width, shrunk factor term (target 0, lambda 20), gamma = 0.1, interval likelihood, built-in calibration |

Dropped after pilots on 3 folds: channel-specific offsets (diverged), ranking weight != 1, indication weight 10, two-stage fixed offsets, ridge 5, midpoint likelihood, calibration on held-out pairs.

## Results (10-fold means; folds shared with the paper's CV)

Presence, enrichment score ES (higher is better):

| Model | CVS2 (new drugs) | CVS3 (new diseases) |
|---|---|---|
| Logistic MF baseline (NRLMF) | 0.357 | 0.149 |
| Paper model (NRBdMF) | 0.835 | 0.622 |
| Dual channel v1 | 0.691 | 0.465 |
| Indication x3 only | 0.810 | 0.631 |
| **Dual channel, improved** | 0.832 | 0.633 |

The improved dual channel **ties the paper model** on ES (differences are within fold-to-fold spread). Its added value is the separate
side-effect / indication probabilities and the frequency prediction. Indication AUPR (0.035-0.036) is still below the paper's 0.044.

Frequency (log10 MAE, lower is better; 80% interval coverage should be 0.80):

| Split | Final model MAE | Additive baseline MAE | Global median MAE | Final 80% coverage (calibrated / before) |
|---|---|---|---|---|
| CVS1 (random pairs) | 0.591 | 0.617 | 0.969 | 0.774 / 0.308 |
| CVS2 (new drugs) | 0.635 | 0.716 | 0.966 | 0.780 / 0.212 |
| CVS3 (new diseases) | 0.771 | 0.897 | 0.968 | 0.797 / 0.100 |

Intervals are honest on average but wide (about 3-4 log10 units at 95%), and per-fold coverage varies (0.57-0.98 on CVS3).

## Caveats

* Design choices were made on 3 pilot folds that are also part of the 10-fold evaluation, so the final numbers are somewhat optimistic.
* Frequency fits stop at the 5000-iteration cap and may not be fully converged.
* Channel offsets diverged and were dropped; indication AUPR does not reach the paper's.

## Layout

```
paths.py                 locates the original NRBdMF repo and output folder
models/                  dualchannel.py, dualchannel_plus.py, dualfreq.py, dualfreq_plus.py, dualfreq_cal.py
experiments/             run_benchmark.py, run_freq_benchmark.py, run_presence_full.py, run_freq_full.py,
                         replicate_final_run.py (re-runs the final comparison); pilots/ = 3-fold pilot scripts
checks/                  numerical gradient checks for each model
data_preparation/        parse_sider_html.py, build_freq_table.py (builds the frequency table from SIDER)
docs/DUALFREQ_SPEC.md    specification of the frequency model
notebooks/               06 dual channel (early), 07 frequency (early), 08 final models
results/                 per-fold CSVs: step1_dual_channel, step2_first_frequency, pilots, final
```

## Setup

The code reuses the original repository (data, `nrbdmf.py`, `Representative_Methods`, `_utils`), which is **not** copied here.

```bash
git clone https://github.com/mizuno-group/NRBdMF
git clone <this repo> && cd <this repo>
pip install -r requirements.txt
export NRBDMF_ROOT=/path/to/NRBdMF          # or place NRBdMF next to / inside this folder
export DUALCHANNEL_OUT=/path/to/outputs     # optional, default ./outputs
```

The frequency models need the SIDER frequency table; build it with `data_preparation/parse_sider_html.py` then
`data_preparation/build_freq_table.py` (usage in each file's docstring).

## Running

```bash
python checks/gradcheck_dualfreq_plus.py logistic          # gradient checks (fast)
python experiments/replicate_final_run.py --max-iter 100 --folds 0 --splits CVS2 --workers 1   # quick smoke test (not comparable)
python experiments/replicate_final_run.py --workers 2      # full final comparison: about 5-6 h on 2 cores (presence ~1 h, frequency ~4-5 h)
python experiments/replicate_final_run.py --part presence  # or --part frequency; runs resume from saved per-job CSVs
```

Outputs go to `$DUALCHANNEL_OUT/replication/` (per-fold and summary CSVs). `notebooks/08_final_models.ipynb` runs one fold live and shows the saved 10-fold results.

## Licence / data

SIDER data and the original NRBdMF code belong to their respective authors; follow their licences. No licence has been chosen for the additions here yet.
