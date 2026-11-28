<div align="center">

# Similar Predictions

## When Predictions Stay Similar but the Analytics Change

### Privacy-Preserving Learning Analytics for Educator Review

*Differentially private early-warning models can keep their accuracy and still hand educators a different review queue and a different explanation.*

![python](https://img.shields.io/badge/python-3.13-3776AB?logo=python&logoColor=white)
![numpy](https://img.shields.io/badge/numpy-2.2.6-013243?logo=numpy&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5.2-F7931E?logo=scikitlearn&logoColor=white)
![dataset](https://img.shields.io/badge/data-OULAD%20(CC%20BY%204.0)-2ea44f)
![fits](https://img.shields.io/badge/private%20fits-12%2C500-8250df)
![reproducibility](https://img.shields.io/badge/reproduction-bitwise%20verified-critical)

</div>

---

## The question

Schools increasingly protect learner records with differential privacy. The usual yardstick is predictive accuracy: if AUROC barely moves, the private model is declared "as good as" the original.

Educators, however, do not consume AUROC. They consume **a short review list** and **a reason for each name on it**. This repository measures what happens to those two artifacts when a risk model is trained under objective-perturbation differential privacy:

| Layer | What the educator sees | What we measure |
| --- | --- | --- |
| Prediction | A risk score | AUROC, Brier score |
| Queue | The 15% of learners flagged for review | Jaccard overlap, entries, exits |
| Interpretation | The evidence family behind each flag (engagement, assessment, pacing, or "human judgement") | Direction discordance among learners who stay flagged |

## Headline results

Open University Learning Analytics Dataset, first 28 days of a course, **24,849 learners**, 22 module-presentations, 14 features, 5-fold learner-grouped cross-validation, 15% review capacity. Each cell is the mean over **500 independent privacy draws**; brackets are the 2.5th to 97.5th percentile.

| Privacy budget ε | AUROC | Queue overlap (Jaccard) | Direction discordance |
| :---: | :---: | :---: | :---: |
| non-private | 0.731 | 1.000 | 0.000 |
| 8 | 0.731 [0.730, 0.731] | 0.952 [0.924, 0.975] | 0.287 [0.123, 0.478] |
| 4 | 0.730 [0.729, 0.731] | 0.916 [0.878, 0.949] | 0.410 [0.223, 0.643] |
| 2 | 0.727 [0.723, 0.730] | 0.843 [0.790, 0.889] | 0.520 [0.290, 0.756] |
| 1 | 0.661 [0.633, 0.685] | 0.490 [0.378, 0.596] | 0.600 [0.350, 0.851] |
| 0.5 | 0.696 [0.679, 0.712] | 0.623 [0.525, 0.715] | 0.585 [0.335, 0.843] |

At ε = 2 accuracy is within 0.004 AUROC of the non-private model, yet **about one learner in two who stays on the list is explained by a different evidence family**. Even at ε = 8, nearly three in ten explanations change.

<div align="center">
<img src="assets/preservation_profiles.png" width="92%" alt="Accuracy, queue overlap and direction discordance across privacy budgets">
</div>

### Where the instability lives

Queue exits are concentrated at the alert cutoff: at ε = 2, learners in the closest quintile leave the queue in 37.5% of draws, while the three farthest quintiles almost never do. Direction changes shrink as the gap between the top two evidence families widens, but at ε = 2 they stay high even for the widest gaps (0.55 in the narrowest quintile, 0.45 in the widest).

<div align="center">
<img src="assets/two_margins.png" width="92%" alt="Queue exits and direction changes by margin quintile">
</div>

### Controls that rule out simple explanations

* **Noise, not the objective.** A deterministic reference trained with the private objective but zero noise (matched reference) keeps 0.977 Jaccard overlap and 0.051 direction discordance against the ordinary model at ε = 1 and 2, and 0.890 / 0.085 at ε = 0.5. The instability comes mainly from the noise draw.
* **Pooled queue.** One pooled out-of-fold queue instead of per-fold queues changes Jaccard by at most 0.018 and discordance by at most 0.003.
* **Normalized evidence.** Averaging instead of summing within each family keeps discordance at 0.51 (ε = 2) and 0.25 (ε = 8).
* **Probability threshold.** A fixed 0.50 probability threshold instead of a 15% capacity gives the same pattern (discordance 0.504 at ε = 2).
* **Regularization and cohort rule.** Five regularization strengths and an earliest-registration cohort rule are reported in `expected/sensitivity/sensitivity.csv`.
* **Non-monotone ε.** ε = 1 is worse than ε = 0.5 because of the algorithm's branch at 2 ln(1.5) ≈ 0.811: at ε = 1 the algorithm subtracts 0.811 from the budget and is left with ε′ ≈ 0.19 for the noise, whereas at ε = 0.5 it adds a small extra regularization and keeps ε′ = ε / 2 = 0.25.

## Method

* **Private learner.** Logistic regression trained with Algorithm 2 of Chaudhuri, Monteleoni and Sarwate (JMLR 2011), objective perturbation, in the original coefficient coordinates with the intercept regularized. Features are clipped to [0, 1] and divided by √14, so every row has ℓ₂ norm at most 1.
* **Reference.** scikit-learn ℓ₂ logistic regression, C = 1, L-BFGS.
* **Queue.** Within each test fold the top 15% by predicted risk, with a salted-hash tie-break.
* **Direction.** Per learner, the largest positive signed contribution among three evidence families (engagement, assessment, pacing); no positive family or a tie yields "human".
* **Randomness.** One `SeedSequence([20260925, realization, epsilon_index, fold])` stream per fit. A realization is a draw of the training mechanism, not a new sample of learners.

## Reproduce everything

```bash
git clone https://github.com/XianghuiMeng-1020/similar-predictions.git
cd similar-predictions
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
./run_all.sh
```

`run_all.sh` downloads and checksum-verifies the data, fits all 12,500 private models, regenerates every table and figure, and finally compares each output with the reference tables in `expected/`. Wall time is about 30 minutes on an 8-core laptop (primary grid about 3 minutes, primary analysis about 9, sensitivities about 6, supplementary tables about 3).

| Stage | Script | Produces |
| --- | --- | --- |
| 0 | `scripts/00_download_data.py` | OULAD in `data/raw/oulad`, SHA-256 verified |
| 1 | `scripts/01_fit_primary.py` | Reference and 12,500 private fits (`artifacts/primary_grid.npz`) |
| 1b | `scripts/smoke_test.py` | Refits one private model and checks it equals the stored one |
| 2 | `scripts/02_analyze_primary.py` | Headline metrics, margins, transitions, mechanisms, capacity sweep, calibration, modules |
| 3 | `scripts/03_secondary_analyses.py` | Pooled queue, normalized evidence, fold balance, cohort flow, privacy parameters |
| 4 | `scripts/04_fit_matched.py` | Zero-noise matched reference |
| 5 | `scripts/05_compare_matched.py` | Three-way comparison: ordinary, matched, private |
| 6 | `scripts/06_sensitivity_regularization_registration.py` | Regularization grid and earliest-registration cohort |
| 7 | `scripts/07_supplementary_tables.py` | Cohort accounting, threshold sensitivity, category transitions, calibration slopes |
| 8 | `scripts/08_make_figures.py` | Figures in `results/figures` |
| 9 | `scripts/09_verify.py` | Compares `results/` with `expected/` |

### Reproduction guarantee

`expected/` holds the aggregate reference tables (no learner-level data). On the reference platform below, a fresh run matches them bitwise for every fitted quantity and every metric; the only deviation is the calibration-slope table, which refits a near-unregularized logistic model and agrees to within 4e-12. `09_verify.py` uses a tolerance of 1e-6 relative and 1e-9 absolute so that other BLAS builds pass too; pass `--rtol 0 --atol 0` for a strict check.

| Component | Version |
| --- | --- |
| Python | 3.13.4 |
| numpy / scipy | 2.2.6 / 1.14.1 |
| scikit-learn | 1.5.2 |
| pandas | 3.0.6 |

Environment variables: `OULAD_DIR` (data location), `RESULTS_DIR`, `ARTIFACT_DIR`, `N_WORKERS` (parallel fits, default 8).

## Data

The study uses the public [Open University Learning Analytics Dataset](https://doi.org/10.6084/m9.figshare.5081998.v1) (Kuzilek, Hlosta and Zdrahal, *Scientific Data* 2017; CC BY 4.0). The archive is about 47 MB compressed and 450 MB unpacked, so it is not stored here:

* DOI: <https://doi.org/10.6084/m9.figshare.5081998.v1>
* Direct download: <https://ndownloader.figshare.com/files/8606371>
* Archive SHA-256: `90dda45037939953f979072fa70a809ebe07e90ec783c408762af7698a3825ec`

`scripts/00_download_data.py` fetches and verifies it automatically.

## Repository layout

```
.
├── run_all.sh                    one-command reproduction
├── requirements.txt              pinned dependencies
├── src/educator_review_dp/
│   ├── config.py                 paths, seeds, privacy grid
│   ├── data.py                   cohort construction and the 14 features
│   ├── objective_perturbation.py private and matched logistic regression
│   └── review.py                 alert queue and evidence-family definitions
├── scripts/                      numbered pipeline stages (see table above)
├── expected/                     reference result tables for verification
└── assets/                       figures used in this README
```

## Privacy accounting

For training size n, regularization C and radius R = √2 (features plus intercept), the algorithm constant is c = R² / 4 and Λ = 1 / (nC). If ε − 2 ln(1 + c / (nΛ)) > 0 the noise budget is ε′ = ε − 2 ln(1 + c / (nΛ)) with no extra regularization. Otherwise ε′ = ε / 2 and Λ is increased by Δ = c / (n (e^{ε/4} − 1)) − Λ. The noise vector has density proportional to exp(−ε′‖b‖ / (2R)). Per-fit values are in `results/supplementary/privacy_parameters.csv`.

## License

Code is released under the MIT License. The OULAD data remain under their own CC BY 4.0 license.
