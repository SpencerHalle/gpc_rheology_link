# GPC ↔ rheology link

**Question:** which rheology measurement best predicts GPC?

If a rheology measurement carries the molar-mass information, it should be
able to predict where a polystyrene lot sits in GPC space. This repo tests
that with simple straight-line fits and ranks every kind of rheology data by
how well it predicts lots it has never seen.

> **New to Python or on Windows?** Start with
> [`README_EDGAN.md`](README_EDGAN.md), a step-by-step setup and first-run
> guide. This file explains what the analysis does and how to read it.

This repo was carved out of the thesis code (`LAML_ML_Code/new_bo/analysis/`)
so it can be shared on its own. It contains only this analysis, with no Bayesian
optimisation and no torch. `tests/test_matches_new_bo.py` proves it gives the
same numbers as the original.

---

## The idea in one paragraph

Seven polystyrene lots (PS01–PS07) were each measured two ways: GPC (the
molar-mass distribution, 3 aliquots per lot) and rheology (tan δ, G′, G″
against strain or frequency, 2–8 runs per lot). Each measurement is a whole
curve, so PCA squashes each curve to one number, its **PC1 score**. GPC PC1
runs from heavy lots (PS01, about +10) to light lots (PS03, about −11). Then
for each kind of rheology data we fit **GPC PC1 ≈ a + b × rheology PC1** and
ask: how well does that line predict a lot it was *not* fitted on?

## Quick start

```bash
python -m pip install -r requirements.txt   # once
python gpc_rheology_link.py                 # about 10 s, plots included
python tests/run_all.py                     # optional: check everything still works (~30 s)
```

Each run writes a new folder `runs/<date_time>/`. Read the results in this
order:

1. **`plots/ranking_r2_cv.png`**: every model on one chart. Look at the
   orange diamonds (leave one *lot* out). Further right is better: 1 = perfect,
   0 = no better than guessing the average.
2. **`plots/fit_<view>_<feature>.png`** for the top models:
   - **Left panel:** the straight-line fit, one dot per rheology run,
     coloured by lot.
   - **Middle and right panels:** predicted vs true GPC PC1 when single runs
     or whole lots are held out. Dots on the dotted diagonal are perfect
     predictions.
   - **Black rings:** PSTB, which has no GPC yet, so its value is a prediction
     only.
3. **`summary.txt`**: the same numbers as tables, best first.

## What's in the repo

| File | What it is |
|---|---|
| `gpc_rheology_link.py` | **The script you run.** Reads top to bottom as numbered STEPs, each explaining what it does and why. |
| `link_functions.py` | The functions that script calls (reading files, features, PCA/LDA, cross-validation, metrics, report text), in the same order as the steps. |
| `link_plots.py` | The figures. They are drawn from a run's CSV files, so an old run can be re-plotted. |
| `config.py` | **Every setting**, each one commented. Edit this to change what is compared. |
| `data/` | The raw instrument files plus a `manifest.csv` per folder listing every sample (see below). |
| `tests/` | `run_all.py` runs both test files: maths checks on made-up data, and the match against the original thesis code. |
| `requirements.txt` | The Python packages needed. |

### The data

| Folder | What | Used as |
|---|---|---|
| `data/polystyrene/` | LVE runs: three 200 °C amplitude sweeps (50, 5, 0.5 rad/s), 4–8 runs per lot, plus PSTB | the `amplitude` view |
| `data/polystyrene_testset_b/` | Test set B: amplitude 5 rad/s + frequency sweeps at 200 °C and 165 °C, 2 runs per lot, different pucks | the `frequency` view |
| `data/polystyrene_gpc/` | GPC, November 2026: 7 lots × 3 aliquots, one workbook sheet each | the y values |

Each `manifest.csv` lists one sample per row:
- `sample_id`: a name for the sample.
- `role`: `candidate` = a lot with GPC, `target` = PSTB.
- `batch`: the lot.
- `raw_file`: the export, relative to the folder.
- `sheet`: GPC only, which workbook sheet holds the sample.

Lines starting with `#` are comments.

**To add data:** put the new file next to the others and add a row to the
manifest. Nothing else needs to change.

## Changing the settings

Open `config.py`. Every setting is explained there; the main ones:

| Setting | What it does |
|---|---|
| `FEATURES` | which rheology quantities to try: `tan_delta`, `complex_modulus` (\|G*\|), `complex_viscosity` (\|η*\|), `storage_loss` (G′ and G″) |
| `VIEWS` | which sweeps make up each rheology view (put a `#` in front of a view to skip it) |
| `RHEO_PCS` | `[1]`, `[2]` or `[1, 2]`: one rheology score in the fit, two, or both side by side |
| `RHEO_REDUCTION`, `GPC_REDUCTION` | `"pca"`, `"lda"` or `"pca_lda"` (Tay's PCA → LDA). Defaults: `pca_lda` for rheology (works best; plain `lda` needs shrinkage because each run has more feature values than there are runs), `pca` for GPC |
| `SWEEP_SUBSETS` | `True` = try every combination of sweeps instead of `VIEWS` |
| `HEADLINE_METRIC` | sort by `"r2_cv"` or `"rmse"` |
| `MAKE_PLOTS`, `SIMPLIFY` | plots on/off; extra introductory plots (both on by default, so every figure is made) |
| `DATASETS`, `GPC` | where the files are and how each sweep / GPC trace is read |

To keep the default settings untouched, copy `config.py` (e.g. to
`my_settings.py`), edit the copy, and run `python gpc_rheology_link.py
my_settings.py`. Every run folder keeps a copy of the config it used.

Optional one-off flags override the config without editing it:
- `--no-plots`, `--simplify` and `--sweep-subsets` switch modes.
- `--views`, `--features` and `--rheo-pcs` limit what is compared.
- `--reduction` and `--gpc-reduction` pick the method on each side.

---

## Method (in more detail)

**GPC side (y), fit once:**
- 21 traces (7 lots × 3 aliquots). Each trace is cut to the 10k–1.5M g/mol
  window, renormalised, and turned into its weight-fraction curve (dw/dlog M)
  on 50 log-spaced points.
- StandardScaler + PCA are fit on **all 21 aliquots**. Each lot's y is the
  **mean PC1 score of its aliquots**. PC1 explains about 96% of the GPC
  variance.
- The spread between a lot's aliquots is the GPC measurement noise, about
  0.06 of the lot-to-lot spread. No rheology model can honestly beat that.

**Rheology side (x):**
- **Rows:** one per rheology run. Every run in a lot gets the lot's y, so in
  the fit plot each lot is a short horizontal row of dots.
- **Feature vector of a run:**
  1. Each sweep's first and last 2 points are dropped.
  2. The sweep is sorted by x and interpolated onto 30 points (log-spaced for
     the Test set B sweeps).
  3. The feature is computed at each point, and the sweeps are put side by
     side.
- **log10 of every feature:** moduli vary multiplicatively (η0 ∝ Mw^3.4), and
  the log raised the frequency-sweep scores a lot (tan δ 0.57 → 0.76).
- **Model:** log10 → StandardScaler → PCA (1 or 2 scores) → linear
  regression. The scaler and PCA are **refit inside every cross-validation
  fold**, so held-out runs never shape the PCs. PC signs flip freely between
  folds; the slope absorbs that.
- **PSTB:** it has rheology but no GPC, so its runs are only projected, giving
  a *predicted* GPC PC1 to check once PSTB GPC exists.

**Cross-validation schemes**

| Scheme | Held out per fold | Meaning |
|---|---|---|
| `full` | nothing | in-sample fit: slope, intercept, R², PSTB prediction |
| `loo` | one run | optimistic: the run's lot is still in training through its other runs |
| `lolo` | one whole lot | **the honest test**: predicting a lot the model has never seen |

**Weighting:** every scheme is run two ways. Unweighted, every run counts
once. Weighted, each run counts 1/(runs in its lot), so every lot counts
equally. In Test set B every lot has 2 runs, so the two are the same.

**Metrics**, from the held-out predictions (e = predicted − true):

| Metric | Formula | How to read it |
|---|---|---|
| `r2_cv` | 1 − Σe² / Σ(y − ȳ)² | Cross-validated R², also called Q² or predicted R². 1 = perfect, 0 = no better than guessing the average, negative = worse. |
| `r2_full` | the ordinary in-sample R² | A big gap between it and `r2_cv` means the model doesn't generalise. |
| `rmse` | root-mean-square of the held-out errors | In GPC PC1 units. |
| `rel_rmse` | `rmse` ÷ SD of the 7 lot means (≈ 7.5) | 1 ≈ no better than guessing the average. |

With only 7 lots, differences in R² of about ±0.05 are within luck. Look for
consistent patterns, not a single winner.

**LDA options:** `lda` and `pca_lda` look for the directions that separate the
lots rather than the directions of most variation. On the rheology side they
are refit in every fold on that fold's training lots only. Plot labels say
"LD" instead of "PC" when LDA made the scores.

**Background reading on PRESS / predicted R²:**
- Penn State STAT 501, lesson 10.5.
- Alexander, Tropsha & Winkler (2015), *J. Chem. Inf. Model.*, PMC4530125.
- Golbraikh & Tropsha (2002), "Beware of q²!".

## Output files

| File | Contents |
|---|---|
| `config.py` | copy of the settings this run used |
| `summary.txt` | settings, GPC statistics, ranking tables per scheme (subset mode: a grid first) |
| `metrics.csv` | one row per view × feature × number of PCs × scheme × weighting |
| `predictions.csv` | every held-out prediction: run, lot, rheology scores, true and predicted GPC PC1 |
| `gpc_scores.csv`, `gpc_lot_scores.csv` | GPC PC1 per aliquot and per lot |
| `pstb_rheo_pc1.csv` | PSTB runs' rheology scores and predicted GPC PC1 |
| `plots/` | `fit_<view>_<feature>[_2pc].png`, `ranking_r2_cv.png`, `ranking_rmse.png`, `gpc_pc1_by_lot.png`; with `SIMPLIFY` also `simple_*.png`; in subset mode heatmaps `subsets_*.png` and `topN_fit_*.png` |

## Results so far (Dec 2026, leave one lot out, cross-validated R², unweighted)

Default settings (rheology PCA → LDA, GPC PCA):

| View | tan δ | \|G*\| / \|η*\| | G′ and G″ |
|---|---|---|---|
| frequency (Test set B), 1 LD | **0.93** | 0.65 | −0.07 |
| frequency, 2 LDs | **0.94** | 0.75 | 0.70 |
| amplitude (LVE), 1 LD | 0.72 | 0.73 | 0.71 |
| amplitude, 2 LDs | 0.81 | 0.72 | 0.71 |

For comparison, plain PCA on the rheology side (`RHEO_REDUCTION = "pca"`):

| View | tan δ | \|G*\| / \|η*\| | G′ and G″ |
|---|---|---|---|
| frequency, 1 PC | 0.76 | 0.57 | 0.46 |
| frequency, 2 PCs | 0.69 | 0.70 | 0.70 |
| amplitude, 1 PC | 0.74 | 0.49 | 0.46 |
| amplitude, 2 PCs | 0.71 | 0.67 | 0.74 |

**PCA → LDA:** it beats plain PCA almost everywhere. tan δ from the Test set
B frequency sweeps is the best rheology predictor of GPC so far.

**With plain PCA:**
- tan δ's PC1 already carries the GPC information.
- The moduli need PC2: in the moduli, PC1 is mostly overall stiffness level.

**Sweep subsets** (plain PCA, Nov 2026):
- tan δ is robust with any sweep. The best single sweep is the 165 °C
  frequency sweep.
- The moduli need 200 °C.
- Combining sweeps never beats the best single sweep.

**Open question: PS02 in the LVE runs.** In GPC, PS02 sits near PS01
(heavy). But six of its seven LVE tan δ runs sit near PS05/PS06. Only
PS02_LVE3 agrees with GPC, and Chauvenet would flag that run as the outlier.
In Test set B, PS02 falls on the line, so the problem is specific to the LVE
runs.

**Not done (deliberately, for now):** per-fold outlier removal, and a
permutation test for the ranking.

## Authors

Spencer Halle, with Claude (Anthropic). Advisor: Dr. Xin (Cindy) Yee. Data:
Edgan.
