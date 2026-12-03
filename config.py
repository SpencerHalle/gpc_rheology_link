"""
Settings for the GPC <- rheology link analysis.

Every setting lives here.  Edit this file (or copy it and edit the copy),
then run:

    python gpc_rheology_link.py                  (uses this file)
    python gpc_rheology_link.py my_copy.py       (uses your copy)

A copy of the config used is saved in each run folder
(runs/<date_time>/config.py), so you can always tell what made a result.

This is a normal Python file: text after a # is a comment, lists are in
[square brackets], text values are in "quotes".
"""

from pathlib import Path

# Relative paths are taken from this repo's folder, whatever folder you
# launch from or keep this file in.  Path("data") means gpc_rheology_link/data.
DATA = Path("data")

# ---------------------------------------------------------------------------
# Run options
# ---------------------------------------------------------------------------

MAKE_PLOTS = True       # False = CSV tables and summary.txt only (faster)
SIMPLIFY = True         # True = also write the introductory figures (simple_*.png),
                        # so every plot gets made.  False = only the full figures.
SWEEP_SUBSETS = False   # True = run every sweep combination of SWEEP_SETS instead of VIEWS

# ---------------------------------------------------------------------------
# Dimension reduction: how a whole curve is squashed to one or two numbers
# ---------------------------------------------------------------------------

# In practice: we basically always use "pca_lda" on the rheology side,
# because it tends to work best.  We probably won't use plain "lda": a run
# has more feature values (60-90 points of curve) than we have runs (14-45),
# so LDA can't estimate the within-lot spread without a shrinkage fudge,
# which is cringe.  Doing PCA first cuts each run down to 5 numbers, and then
# LDA has plenty of data.  The GPC side stays on "pca": its PC1 already
# explains ~96% of the GPC variation.
#
# "pca" | "lda" | "pca_lda" on each side.
#   pca     - principal components: the directions of most variation.  Does
#             not know which lot a run came from.
#   lda     - linear discriminant analysis: the directions that best separate
#             the lots (lots = classes).  On the rheology side it is refit in
#             every cross-validation fold on that fold's training lots only,
#             so in leave-one-lot-out the held-out lot is one LDA never saw.
#   pca_lda - PCA to PCA_LDA_COMPONENTS scores, then plain LDA (Tay's
#             method).  The default for rheology.
# Output columns are called rheo_pc1 / gpc_pc1 either way; summary.txt and
# the plot labels say which method made them ("PC" for PCA, "LD" for LDA).
RHEO_REDUCTION = "pca_lda"
GPC_REDUCTION = "pca"
LDA_SHRINKAGE = "auto"     # "lda" only: "auto" (Ledoit-Wolf) | a number 0-1 | None
PCA_LDA_COMPONENTS = 5     # "pca_lda" only: PC scores handed to LDA (Tay used 5)

# How many rheology scores go into the straight-line fit.
#   1 -> GPC PC1 ~ a + b * rheology PC1
#   2 -> GPC PC1 ~ a + b1 * rheology PC1 + b2 * rheology PC2
# Every entry is its own model, so [1, 2] compares both side by side.  A
# second score always helps in-sample; only the cross-validated numbers say
# whether it really helps.
RHEO_PCS = [1, 2]

# ---------------------------------------------------------------------------
# What to compare
# ---------------------------------------------------------------------------

# Rheology features to try:
#   "tan_delta"          tan(delta) = G'' / G'
#   "complex_modulus"    |G*| = sqrt(G'^2 + G''^2)
#   "complex_viscosity"  |eta*| = |G*| / omega  (gives the same answer as |G*|:
#                        the scaling step cancels the per-column omega factor)
#   "storage_loss"       G' and G'' side by side
# Every feature is log10'd before scaling (always).  Moduli vary
# multiplicatively (a frequency sweep spans decades, eta0 ~ Mw^3.4), and the
# log made leave-one-lot-out R^2 better for every frequency-sweep feature
# (tan delta 0.57 -> 0.76, |G*| 0.26 -> 0.57, tested 2026-11-12).
FEATURES = ["tan_delta", "complex_modulus", "complex_viscosity", "storage_loss"]

# Headline statistic: sorts summary.txt, fills the subset heatmaps and picks
# the top-N fit plots.  Both are always written to metrics.csv.
#   "r2_cv" - cross-validated R^2 (1 = perfect, 0 = no better than guessing
#             the average, negative = worse)
#   "rmse"  - cross-validated root-mean-square error, in GPC PC1 units
HEADLINE_METRIC = "r2_cv"

# ---------------------------------------------------------------------------
# Rheology data sets: where the files are and how each sweep is read
# ---------------------------------------------------------------------------

# Each data set = one folder with a manifest.csv, the sheets it holds, and
# how a sweep becomes a fixed-length curve:
#   sweeps               name -> sheet name in the export + what x is
#                        ("strain" %, "frequency" rad/s or "time" s)
#   interpolation_points points per sweep after interpolation
#   trim_edge_rows       rows dropped from each end of a sweep (noisy first/last points)
#   sort_by_x            sort each sweep by x first (frequency sweeps are exported high -> low)
#   log_x_grid           True = interpolation points evenly spaced in log(x)
# These match the BO campaign files in LAML_ML_Code/new_bo/campaigns/
# (polystyrene.py and polystyrene_testset_b_all.py).
DATASETS = {
    # LVE runs: three 200 C amplitude sweeps, 4-8 runs per lot.
    "LVE": dict(
        data_dir=DATA / "polystyrene",
        sweeps={
            "amp_50": dict(sheet="Amplitude sweep - 2", x="strain"),    # 50 rad/s
            "amp_5": dict(sheet="Amplitude sweep - 3", x="strain"),     # 5 rad/s
            "amp_0p5": dict(sheet="Amplitude sweep - 4", x="strain"),   # 0.5 rad/s
        },
        interpolation_points=30,
        trim_edge_rows=2,
        sort_by_x=True,
        log_x_grid=False,
    ),
    # Test set B: different pucks, 2 runs per lot.  NOTE "Amplitude sweep - 2"
    # is 5 rad/s here, not 50 rad/s as in the LVE files.
    "B": dict(
        data_dir=DATA / "polystyrene_testset_b",
        sweeps={
            "amp_5": dict(sheet="Amplitude sweep - 2", x="strain"),         # 200 C, 5 rad/s
            "freq_200": dict(sheet="Frequency sweep - 3", x="frequency"),   # 200 C, 300 -> 0.1 rad/s
            "freq_165": dict(sheet="Frequency sweep - 4", x="frequency"),   # 165 C, 600 -> 5 rad/s
        },
        interpolation_points=30,
        trim_edge_rows=2,      # also drops the first frequency point, an instrument artifact
        sort_by_x=True,
        log_x_grid=True,       # these sweeps span decades
    ),
}

# Each view = one data set + which of its sweeps to use.  Every view listed
# is run (put a # in front of its lines to skip it).  Ignored when
# SWEEP_SUBSETS = True.
VIEWS = {
    "amplitude": dict(dataset="LVE", sweeps=["amp_50", "amp_5", "amp_0p5"]),
    "frequency": dict(dataset="B", sweeps=["freq_200", "freq_165"]),
    # Example: Test set B's single amplitude sweep, same pucks as "frequency".
    # "amplitude_B": dict(dataset="B", sweeps=["amp_5"]),
}

# SWEEP_SUBSETS mode: every non-empty combination of each set's sweeps
# becomes its own view, e.g. "B-freq_200+freq_165".  Sweeps from different
# data sets are never mixed: they were measured on different pucks, so runs
# don't pair up.  2 sets x 7 combinations x 4 features = 56 models.  With
# only 7 lots, look for consistent patterns, not a single winner.
SWEEP_SETS = {
    "LVE": dict(dataset="LVE", sweeps=["amp_50", "amp_5", "amp_0p5"]),
    "B": dict(dataset="B", sweeps=["amp_5", "freq_200", "freq_165"]),
}

# ---------------------------------------------------------------------------
# GPC side
# ---------------------------------------------------------------------------

GPC = dict(
    data_dir=DATA / "polystyrene_gpc",
    # window_min / window_max: the range of molar mass, in g/mol, that is
    # used from every GPC trace.  Only the part of each trace between these
    # two masses is kept (here 10,000 to 1,500,000 g/mol); everything outside
    # is thrown away, and what's left is rescaled to add up to 1.  Using the
    # same range for every trace matters: each trace's own end points depend
    # on where the instrument software stopped integrating, and that alone
    # moved Mn by ~10%.  Every trace must cover the whole window (the script
    # stops with an error otherwise).  Every Nov 2026 trace covers
    # 7,400-1,670,000 g/mol, so 10k-1.5M fits inside all of them.
    window_min=1.0e4,   # lowest molar mass used, g/mol (1.0e4 = 10,000)
    window_max=1.5e6,   # highest molar mass used, g/mol (1.5e6 = 1,500,000)
    feature="curve",   # "curve" (weight fraction per decade of M) | "moments" (Mn, Mw, Mz, D)
    resolution=50,     # points on the log10(M) grid, "curve" only
)
