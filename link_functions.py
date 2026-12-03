"""
The functions behind gpc_rheology_link.py.

gpc_rheology_link.py is the script you run and read: it walks through the
analysis step by step.  This file holds the functions it calls, grouped in
the same order as the steps:

    1. Settings            load_config
    2. Reading the data    read_manifest, Sample
    3. Rheology features   rheology_feature_matrix (+ helpers)
    4. GPC features        gpc_feature_matrix (+ helpers)
    5. Dimension reduction fit_reducer, fit_lda, PcaLda
    6. GPC scores          gpc_scores, pooled_sd
    7. Model + CV          lot_weights, fit_predict, cv_folds, cv_predict, metrics
    8. Report              summary_text, subset_grid_text, subset_views

Every function is plain: data in, numbers out, no hidden global settings.
The maths is identical to new_bo/analysis/gpc_rheology_link.py in the
LAML_ML_Code repo, which this was carved out of; tests/test_matches_new_bo.py
checks that.
"""

from __future__ import annotations

import csv
import importlib.util
import itertools
import warnings
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.covariance import ledoit_wolf
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

REPO_DIR = Path(__file__).resolve().parent

REDUCTIONS = ["pca", "lda", "pca_lda"]
ALL_FEATURES = ["tan_delta", "complex_modulus", "complex_viscosity", "storage_loss"]
METRIC_LABELS = {"r2_cv": "cross-validated R^2", "rmse": "cross-validated RMSE"}
SCHEMES = ["full", "loo", "lolo"]


# ===========================================================================
# 1. Settings
# ===========================================================================

# Every setting the analysis needs; config.py must define all of them.
CONFIG_NAMES = [
    "MAKE_PLOTS", "SIMPLIFY", "SWEEP_SUBSETS",
    "RHEO_REDUCTION", "GPC_REDUCTION", "LDA_SHRINKAGE", "PCA_LDA_COMPONENTS",
    "RHEO_PCS", "FEATURES", "HEADLINE_METRIC",
    "DATASETS", "VIEWS", "SWEEP_SETS", "GPC",
]


def load_config(path: Path | str) -> dict:
    """Read a config file (a plain Python file, see config.py) into a dict.

    Every name in CONFIG_NAMES must be defined.  Typos and impossible values
    raise here, before any data is read.  Relative data paths are taken from
    this repo's folder, so a copied config works from anywhere.
    """
    path = Path(path).resolve()
    spec = importlib.util.spec_from_file_location(f"link_config_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    missing = [n for n in CONFIG_NAMES if not hasattr(module, n)]
    if missing:
        raise ValueError(f"{path.name} is missing setting(s): {', '.join(missing)}")
    settings = {n: getattr(module, n) for n in CONFIG_NAMES}

    for side in ("RHEO_REDUCTION", "GPC_REDUCTION"):
        if settings[side] not in REDUCTIONS:
            raise ValueError(f"{side} must be one of {REDUCTIONS}, got {settings[side]!r}")
    if settings["HEADLINE_METRIC"] not in METRIC_LABELS:
        raise ValueError(f"HEADLINE_METRIC must be one of {list(METRIC_LABELS)}")
    bad = [f for f in settings["FEATURES"] if f not in ALL_FEATURES]
    if bad:
        raise ValueError(f"unknown FEATURES {bad}; choose from {ALL_FEATURES}")
    if not set(settings["RHEO_PCS"]) <= {1, 2}:
        raise ValueError("RHEO_PCS entries must be 1 or 2")
    for table in ("VIEWS", "SWEEP_SETS"):
        for name, view in settings[table].items():
            dataset = settings["DATASETS"].get(view["dataset"])
            if dataset is None:
                raise ValueError(f"{table}[{name!r}]: unknown dataset {view['dataset']!r}")
            unknown = [s for s in view["sweeps"] if s not in dataset["sweeps"]]
            if unknown:
                raise ValueError(f"{table}[{name!r}]: sweeps {unknown} are not in "
                                 f"DATASETS[{view['dataset']!r}]")

    def from_repo(p):
        p = Path(p)
        return p if p.is_absolute() else REPO_DIR / p
    settings["DATASETS"] = {name: {**d, "data_dir": from_repo(d["data_dir"])}
                            for name, d in settings["DATASETS"].items()}
    settings["GPC"] = {**settings["GPC"], "data_dir": from_repo(settings["GPC"]["data_dir"])}
    settings["CONFIG_PATH"] = path
    return settings


def subset_views(sweep_sets: dict[str, dict]) -> dict[str, dict]:
    """SWEEP_SUBSETS mode: one view per non-empty combination of each set's
    sweeps, named like "B-freq_200+freq_165"."""
    views = {}
    for set_name, spec in sweep_sets.items():
        for r in range(1, len(spec["sweeps"]) + 1):
            for combo in itertools.combinations(spec["sweeps"], r):
                views[f"{set_name}-{'+'.join(combo)}"] = {**spec, "sweeps": list(combo)}
    return views


# ===========================================================================
# 2. Reading the data: manifest.csv
# ===========================================================================

@dataclass(frozen=True)
class Sample:
    """One row of a manifest.csv: one rheology run or one GPC aliquot."""
    sample_id: str
    role: str              # "candidate" (a lot with GPC) or "target" (PSTB)
    batch: str | None      # the lot, e.g. "PS03"
    raw_path: Path         # the raw instrument export
    sheet: str | None      # GPC only: which workbook sheet holds this sample


def read_manifest(data_dir: Path) -> list[Sample]:
    """Every sample listed in data_dir/manifest.csv, in file order.

    Required columns: sample_id, role, raw_file (relative to data_dir).
    Optional: batch (the lot) and sheet.  Blank lines and lines starting with
    '#' are comments.  Other columns (blend fractions, round) are ignored.
    """
    data_dir = Path(data_dir)
    path = data_dir / "manifest.csv"
    with path.open(newline="") as handle:
        rows = [line for line in handle if line.strip() and not line.lstrip().startswith("#")]
    reader = csv.DictReader(rows)
    missing = {"sample_id", "role", "raw_file"} - set(reader.fieldnames or [])
    if missing:
        raise ValueError(f"{path}: manifest is missing columns {sorted(missing)}")

    samples = []
    for line_no, row in enumerate(reader, start=2):
        role = (row["role"] or "").strip().lower()
        if role not in {"candidate", "target"}:
            raise ValueError(f"{path}:{line_no}: role must be 'candidate' or 'target'")
        raw_path = (data_dir / row["raw_file"].strip()).resolve()
        if not raw_path.exists():
            raise FileNotFoundError(f"{path}:{line_no}: raw_file not found: {raw_path}")
        samples.append(Sample(
            sample_id=row["sample_id"].strip(),
            role=role,
            batch=(row.get("batch") or "").strip() or None,
            raw_path=raw_path,
            sheet=(row.get("sheet") or "").strip() or None,
        ))
    return samples


# ===========================================================================
# 3. Rheology features
# ===========================================================================
#
# For every run and every sweep:
#   read the sheet -> x (strain %, rad/s or s), G' and G'' in Pa
#   -> drop rows with blanks -> trim the first/last few rows -> sort by x
#   -> interpolate G' and G'' onto a fixed number of points spanning this
#      run's own x range (linear or log spacing)
#   -> feature: tan(delta) = G''/G', |G*| = sqrt(G'^2 + G''^2),
#      |eta*| = |G*| / omega, or [G', G''] side by side.
# A run's feature vector is its sweeps' blocks one after another.

# Raw column names in the rheometer exports.
RAW_STORAGE_COL = "Storage modulus"
RAW_LOSS_COL = "Loss modulus"
RAW_DISPLACEMENT_COL = "Oscillation displacement"
RAW_FREQUENCY_COL = "Angular frequency"
RAW_TIME_COL = "Step time"
# strain % = oscillation displacement (rad) x 12.5 x 100 / 1.5, the
# conversion used throughout the lab's code for this plate geometry.
STRAIN_GAUGE_FACTOR = 12.5 * 100 / 1.5
PASCALS = {"Pa": 1.0, "kPa": 1e3, "MPa": 1e6}   # some operators export MPa


def rheology_feature_matrix(samples: list[Sample], dataset: dict, sweep_names: list[str],
                            feature: str) -> np.ndarray:
    """One row per sample: the chosen sweeps' feature blocks side by side.

    ``dataset`` is one DATASETS entry of the config (sheet names, grid size,
    trimming); ``sweep_names`` picks which of its sweeps to use.
    """
    blocks = []
    for name in sweep_names:
        sweep = dataset["sweeps"][name]
        blocks.append(_sweep_block(
            tuple(samples), sweep["sheet"], sweep["x"], feature,
            points=dataset["interpolation_points"], trim=dataset["trim_edge_rows"],
            sort=dataset["sort_by_x"], log=dataset["log_x_grid"]))
    return np.hstack(blocks)


@lru_cache(maxsize=None)
def _sweep_block(samples: tuple, sheet: str, x_kind: str, feature: str, *, points: int,
                 trim: int, sort: bool, log: bool) -> np.ndarray:
    """Feature block of one sweep for every sample.  Cached: in SWEEP_SUBSETS
    mode the same sweep is reused by several subsets."""
    rows = [sweep_feature(s, {"sheet": sheet, "x": x_kind}, feature,
                          points=points, trim=trim, sort=sort, log=log) for s in samples]
    if len({len(r) for r in rows}) != 1:
        raise ValueError(f"sheet {sheet!r}: runs gave feature blocks of different lengths")
    return np.vstack(rows)


def sweep_feature(sample: Sample, sweep: dict, feature: str, *, points: int, trim: int,
                  sort: bool, log: bool) -> np.ndarray:
    """The feature block of one sweep of one run."""
    raw, units = read_rheology_sheet(sample.raw_path, sweep["sheet"])
    frame = pd.DataFrame({
        "x": sweep_x(raw, sweep["x"]),
        "gp": pd.to_numeric(raw[RAW_STORAGE_COL], errors="coerce")
              * pascals_per(units[RAW_STORAGE_COL], sample),
        "gpp": pd.to_numeric(raw[RAW_LOSS_COL], errors="coerce")
               * pascals_per(units[RAW_LOSS_COL], sample),
    })
    clean, grid = clean_and_grid(frame, points, trim, sort, log)
    x = clean["x"].to_numpy(dtype=float)
    gp = np.interp(grid, x, clean["gp"].to_numpy(dtype=float))
    gpp = np.interp(grid, x, clean["gpp"].to_numpy(dtype=float))

    if feature == "tan_delta":
        return gpp / gp
    if feature == "complex_modulus":
        return np.hypot(gp, gpp)
    if feature == "complex_viscosity":
        if sweep["x"] == "frequency":
            omega = grid                          # x already is omega
        else:
            # Amplitude/time sweep: omega is (nearly) constant; read it and
            # clean + interpolate it exactly like G' and G''.
            om = pd.DataFrame({"x": sweep_x(raw, sweep["x"]),
                               "omega": pd.to_numeric(raw[RAW_FREQUENCY_COL], errors="coerce")})
            om_clean, _ = clean_and_grid(om, points, trim, sort, log)
            omega = np.interp(grid, om_clean["x"].to_numpy(dtype=float),
                              om_clean["omega"].to_numpy(dtype=float))
        return np.hypot(gp, gpp) / omega
    if feature == "storage_loss":
        return np.concatenate([gp, gpp])
    raise ValueError(f"unknown feature {feature!r}")


@lru_cache(maxsize=None)
def read_rheology_sheet(path: Path, sheet: str) -> tuple[pd.DataFrame, pd.Series]:
    """One sheet of a rheometer export as (data rows, units row).

    Row 1 of the sheet is a title banner (skipped); the next row is the
    column names and the one after it the units ("Pa", "rad/s", ...).
    Cached, so each sheet is read from disk once per run of the script."""
    raw = pd.read_excel(path, sheet_name=sheet, skiprows=1)
    units = raw.iloc[0]
    return raw.drop(index=0).reset_index(drop=True), units


def sweep_x(raw: pd.DataFrame, x_kind: str) -> pd.Series:
    """The sweep's x column: strain %, angular frequency or step time."""
    if x_kind == "strain":
        return pd.to_numeric(raw[RAW_DISPLACEMENT_COL], errors="coerce") * STRAIN_GAUGE_FACTOR
    if x_kind == "frequency":
        return pd.to_numeric(raw[RAW_FREQUENCY_COL], errors="coerce")
    if x_kind == "time":
        return pd.to_numeric(raw[RAW_TIME_COL], errors="coerce")
    raise ValueError(f"unknown x kind {x_kind!r}")


def pascals_per(unit, sample: Sample) -> float:
    """Factor converting a modulus column's export unit to Pa."""
    unit = str(unit).strip()
    if unit not in PASCALS:
        raise ValueError(f"{sample.sample_id}: unrecognised modulus unit {unit!r} "
                         f"in {sample.raw_path.name} (expected one of {sorted(PASCALS)})")
    return PASCALS[unit]


def clean_and_grid(frame: pd.DataFrame, points: int, trim: int, sort: bool,
                   log: bool) -> tuple[pd.DataFrame, np.ndarray]:
    """Drop blank rows, trim ``trim`` rows off each end (instrument settling
    noise), sort by x, and make the interpolation grid of ``points`` x values
    from this run's min to max x (log-spaced if ``log``)."""
    clean = frame.dropna()
    if trim > 0 and len(clean) > 2 * trim:
        clean = clean.iloc[trim:-trim]
    if sort:
        clean = clean.sort_values("x")
    if len(clean) < 2:
        raise ValueError("a sweep has fewer than 2 usable rows after cleaning")
    x = clean["x"].to_numpy(dtype=float)
    if log:
        if x.min() <= 0:
            raise ValueError("log_x_grid needs strictly positive x values")
        grid = np.geomspace(x.min(), x.max(), points)
    else:
        grid = np.linspace(x.min(), x.max(), points)
    return clean, grid


# ===========================================================================
# 4. GPC features
# ===========================================================================
#
# Each GPC aliquot is a list of slices: a normalised detector height and the
# molar mass of the slice.  Slices are evenly spaced in log(M), so the
# heights are weight fractions per log(M) step.  Keep only the slices inside
# a shared mass window, renormalise them to sum to 1, then either
#   "curve"   -> dw/dlog10(M) on a fixed log10(M) grid (the default), or
#   "moments" -> [Mn, Mw, Mz, dispersity].

LOG_SPACING_TOLERANCE = 0.02   # allowed spread of the slice-to-slice mass ratio


def gpc_feature_matrix(samples: list[Sample], gpc: dict) -> np.ndarray:
    """One row per GPC aliquot.  ``gpc`` is the config's GPC dict."""
    return np.vstack([gpc_feature_vector(s, gpc) for s in samples])


def gpc_feature_vector(sample: Sample, gpc: dict) -> np.ndarray:
    mass, weight = windowed_trace(sample, gpc["window_min"], gpc["window_max"])
    if gpc["feature"] == "moments":
        return moments(mass, weight)
    if gpc["feature"] != "curve":
        raise ValueError(f"GPC feature must be 'curve' or 'moments', got {gpc['feature']!r}")
    # Weight fraction per decade of M, on the shared grid.  Not renormalised
    # after this, so the feature stays exactly linear in blend composition.
    step = np.mean(np.diff(np.log10(mass)))
    grid = np.geomspace(gpc["window_min"], gpc["window_max"], gpc["resolution"])
    return np.interp(np.log10(grid), np.log10(mass), weight / step)


def moments(mass: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """[Mn, Mw, Mz, dispersity] from slice masses and weight fractions."""
    weight = weight / weight.sum()
    mn = 1.0 / np.sum(weight / mass)
    mw = np.sum(weight * mass)
    mz = np.sum(weight * mass**2) / mw
    return np.array([mn, mw, mz, mw / mn])


def windowed_trace(sample: Sample, window_min: float,
                   window_max: float) -> tuple[np.ndarray, np.ndarray]:
    """Slices inside the window: masses ascending, weights summing to 1."""
    mass, height = load_gpc_trace(sample)
    # The trace must cover the whole window, or its missing end would act as
    # a sample-specific cutoff.
    if mass[0] > window_min or mass[-1] < window_max:
        raise ValueError(f"{sample.sample_id}: GPC trace covers {mass[0]:.0f}-{mass[-1]:.0f} "
                         f"g/mol, not the whole window {window_min:.0f}-{window_max:.0f}")
    inside = (mass >= window_min) & (mass <= window_max)
    weight = height[inside]
    return mass[inside], weight / weight.sum()


def load_gpc_trace(sample: Sample) -> tuple[np.ndarray, np.ndarray]:
    """Raw slices of one aliquot: (mass ascending, height >= 0)."""
    if sample.sheet is None:
        raise ValueError(f"{sample.sample_id}: GPC rows need a 'sheet' column in the manifest")
    sheets = _gpc_workbook(sample.raw_path)
    if sample.sheet not in sheets:
        raise ValueError(f"{sample.sample_id}: no sheet {sample.sheet!r} in {sample.raw_path.name}")
    raw = sheets[sample.sheet]
    height_col = _find_column(raw, sample, lambda c: c.startswith("norm ht"), "'Norm Ht'")
    mass_col = _find_column(raw, sample, lambda c: "g/mol" in c, "molar mass (g/mol)")

    frame = raw[[mass_col, height_col]].apply(pd.to_numeric, errors="coerce").dropna()
    frame = frame.sort_values(mass_col)
    mass = frame[mass_col].to_numpy(float)
    height = frame[height_col].to_numpy(float)
    if len(mass) < 3 or np.any(mass <= 0):
        raise ValueError(f"{sample.sample_id}: GPC trace needs 3+ slices with positive mass")
    ratios = mass[1:] / mass[:-1]
    if ratios.max() / ratios.min() - 1 > LOG_SPACING_TOLERANCE:
        raise ValueError(f"{sample.sample_id}: GPC slices are not evenly spaced in log(M)")
    return mass, np.clip(height, 0.0, None)      # small negatives = baseline noise


@lru_cache(maxsize=8)
def _gpc_workbook(path: Path) -> dict[str, pd.DataFrame]:
    """Every sheet of a GPC workbook, read once.  Sheet names are stripped
    (exports can carry stray spaces, e.g. "PS05c ")."""
    sheets = pd.read_excel(path, sheet_name=None)
    return {name.strip(): frame for name, frame in sheets.items()}


def _find_column(raw: pd.DataFrame, sample: Sample, match, label: str) -> str:
    for column in raw.columns:
        if match(str(column).strip().lower()):
            return column
    raise ValueError(f"{sample.sample_id}: no {label} column in {list(raw.columns)}")


# ===========================================================================
# 5. Dimension reduction: PCA, LDA, PCA -> LDA
# ===========================================================================

def fit_reducer(method: str, n_axes: int, scaled: np.ndarray, lots=None, *,
                pca_lda_components: int = 5, lda_shrinkage="auto"):
    """A fitted reducer with a .transform(); the caller keeps the first n_axes.

    "pca"     PCA(n_axes): directions of most total variance (ignores lots).
    "lda"     LDA with lots as classes: directions that best separate the
              lots; ``lda_shrinkage`` = "auto" (pooled Ledoit-Wolf), 0-1 or None.
    "pca_lda" PCA to ``pca_lda_components`` scores, then plain LDA (Tay's method).
    """
    if method == "pca":
        return PCA(n_components=n_axes).fit(scaled)
    if method in ("lda", "pca_lda"):
        if lots is None:
            raise ValueError("LDA needs lot labels")
        n_classes = len(np.unique(np.asarray(lots, dtype=object)))
        if n_classes - 1 < n_axes:
            raise ValueError(f"LDA with {n_classes} lots has only {n_classes - 1} axes, "
                             f"{n_axes} requested")
        if method == "pca_lda":
            return PcaLda(pca_lda_components).fit(scaled, lots)
        return fit_lda(scaled, lots, lda_shrinkage)
    raise ValueError(f"reduction must be one of {REDUCTIONS}, got {method!r}")


def pooled_ledoit_wolf_shrinkage(X: np.ndarray, labels) -> float:
    """One Ledoit-Wolf shrinkage for the pooled within-lot covariance (every
    row minus its lot's mean, all lots together).  sklearn's own "auto"
    estimates each lot separately, which collapses with 2 runs per lot."""
    labels = np.asarray(labels, dtype=object)
    resid = X.astype(float).copy()
    for lot in np.unique(labels):
        rows = labels == lot
        resid[rows] -= resid[rows].mean(axis=0)
    _, shrinkage = ledoit_wolf(resid, assume_centered=True)
    return float(shrinkage)


def fit_lda(X: np.ndarray, labels, shrinkage="auto") -> LinearDiscriminantAnalysis:
    """LDA on scaled X with lot ``labels``, keeping all (lots - 1) axes.

    The axes are rescaled so the within-lot spread along each is 1 (scores
    are in "within-lot SDs"), and explained_variance_ratio_ is each axis's
    share of the between-lot spread."""
    labels = np.asarray(labels, dtype=object)
    n_classes = len(np.unique(labels))
    if n_classes < 2:
        raise ValueError("LDA needs at least 2 lots (classes)")
    n_components = min(n_classes - 1, X.shape[1])
    if shrinkage is None:
        lda = LinearDiscriminantAnalysis(n_components=n_components, solver="svd")
    else:
        if shrinkage == "auto":
            shrinkage = pooled_ledoit_wolf_shrinkage(X, labels)
        lda = LinearDiscriminantAnalysis(n_components=n_components, solver="eigen",
                                         shrinkage=float(shrinkage))
    with warnings.catch_warnings():
        # Newer scikit-learn warns "Only one sample available" when a lot has
        # a single run in a cross-validation fold (Test set B has 2 per lot).
        # That lot then simply adds nothing to the within-lot covariance,
        # which is the right behaviour, so the warning is only noise.
        warnings.filterwarnings("ignore", message="Only one sample available")
        lda.fit(X, labels)
    lda.shrinkage_used_ = shrinkage

    # Rescale each axis to unit within-lot variance (measured with the same
    # within-lot covariance LDA optimised).
    n_kept = lda.transform(X).shape[1]
    axes = lda.scalings_[:, :n_kept]
    if shrinkage is not None:
        within_var = np.einsum("fk,fg,gk->k", axes, lda.covariance_, axes)
    else:
        dof = max(len(labels) - n_classes, 1)
        resid = lda.transform(X)
        for lot in np.unique(labels):
            rows = labels == lot
            resid[rows] -= resid[rows].mean(axis=0)
        within_var = (resid**2).sum(axis=0) / dof
    lda.scalings_ = lda.scalings_.copy()
    lda.scalings_[:, :n_kept] /= np.sqrt(np.where(within_var > 0, within_var, 1.0))

    # Share of the between-lot variance (spread of lot means) per axis.
    z = lda.transform(X)
    between = np.zeros(z.shape[1])
    for lot in np.unique(labels):
        rows = labels == lot
        between += rows.sum() * (z[rows].mean(axis=0) - z.mean(axis=0)) ** 2
    lda.explained_variance_ratio_ = between / between.sum()
    return lda


class PcaLda:
    """PCA to ``n_pcs`` scores, then plain LDA (no shrinkage) on the scores.
    Tay's method: the PCA step makes the within-lot covariance invertible."""

    def __init__(self, n_pcs: int = 5):
        self.n_pcs = n_pcs

    def fit(self, X: np.ndarray, labels) -> "PcaLda":
        n_pcs = min(self.n_pcs, *X.shape)
        if n_pcs < self.n_pcs:
            print(f"[reduction] pca_lda: only {n_pcs} PCs possible "
                  f"({self.n_pcs} requested); using {n_pcs}.")
        self.pca = PCA(n_components=n_pcs).fit(X)
        self.lda = fit_lda(self.pca.transform(X), labels, shrinkage=None)
        self.explained_variance_ratio_ = self.lda.explained_variance_ratio_
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return self.lda.transform(self.pca.transform(X))


# ===========================================================================
# 6. GPC scores: one y per lot
# ===========================================================================

def gpc_scores(gpc: dict, method: str = "pca", *, pca_lda_components: int = 5,
               lda_shrinkage="auto") -> tuple[pd.DataFrame, pd.DataFrame, float, float]:
    """PC1 of every GPC aliquot and the per-lot means.

    StandardScaler + PCA (or LDA) are fit once on ALL aliquots; each lot's y
    is the mean PC1 score of its aliquots.  Returns (aliquot table, lot
    table, PC1 explained-variance ratio, pooled within-lot SD = GPC noise).
    """
    samples = read_manifest(gpc["data_dir"])       # candidates then target, as listed
    samples = ([s for s in samples if s.role == "candidate"]
               + [s for s in samples if s.role == "target"])
    features = gpc_feature_matrix(samples, gpc)

    scaled = StandardScaler().fit_transform(features)
    lots = [s.batch for s in samples]
    reducer = fit_reducer(method, 1, scaled, lots, pca_lda_components=pca_lda_components,
                          lda_shrinkage=lda_shrinkage)
    pc1 = reducer.transform(scaled)[:, 0]

    aliquots = pd.DataFrame({
        "sample_id": [s.sample_id for s in samples],
        "lot": lots,
        "gpc_pc1": pc1,
    })
    lot_table = (aliquots.groupby("lot")["gpc_pc1"]
                 .agg(gpc_pc1_mean="mean", gpc_pc1_sd="std", n_aliquots="count")
                 .reset_index())
    return aliquots, lot_table, float(reducer.explained_variance_ratio_[0]), pooled_sd(aliquots)


def pooled_sd(aliquots: pd.DataFrame) -> float:
    """Pooled within-lot SD: sqrt(sum of within-lot SS / sum of (n - 1))."""
    groups = aliquots.groupby("lot")["gpc_pc1"]
    ss = groups.apply(lambda v: np.sum((v - v.mean()) ** 2)).sum()
    dof = (groups.count() - 1).sum()
    return float(np.sqrt(ss / dof))


# ===========================================================================
# 7. Model + cross-validation
# ===========================================================================

def lot_weights(lots: np.ndarray) -> np.ndarray:
    """1 / (number of runs of the same lot within ``lots``), so every lot's
    weights add up to 1."""
    lots = np.asarray(lots)
    _, inverse, counts = np.unique(lots, return_inverse=True, return_counts=True)
    return 1.0 / counts[inverse]


def fit_predict(X_train: np.ndarray, y_train: np.ndarray, w_train: np.ndarray | None,
                X_test: np.ndarray, n_pcs: int = 1, method: str = "pca",
                lots_train: np.ndarray | None = None, *, pca_lda_components: int = 5,
                lda_shrinkage="auto") -> tuple[np.ndarray, dict]:
    """StandardScaler -> PCA/LDA (n_pcs axes) -> LinearRegression, all fit on
    the training rows only; then predict the test rows.

    Returns (predictions, info) where info has "slope" (PC1 coefficient),
    "slope2" (PC2 coefficient, NaN with 1 PC), "intercept", "r2" (in-sample)
    and the PC scores "z_train" / "z_test".  w_train only weights the
    regression, never the scaler or PCA.
    """
    scaler = StandardScaler().fit(X_train)
    scaled = scaler.transform(X_train)
    reducer = fit_reducer(method, n_pcs, scaled, lots_train,
                          pca_lda_components=pca_lda_components, lda_shrinkage=lda_shrinkage)
    z_train = reducer.transform(scaled)[:, :n_pcs]
    z_test = reducer.transform(scaler.transform(X_test))[:, :n_pcs]

    reg = LinearRegression().fit(z_train, y_train, sample_weight=w_train)
    info = {
        "slope": float(reg.coef_[0]),
        "slope2": float(reg.coef_[1]) if n_pcs > 1 else float("nan"),
        "intercept": float(reg.intercept_),
        "r2": float(reg.score(z_train, y_train, sample_weight=w_train)),
        "z_train": z_train,
        "z_test": z_test,
    }
    return reg.predict(z_test), info


def cv_folds(lots: np.ndarray, scheme: str) -> list[tuple[np.ndarray, np.ndarray]]:
    """(train rows, test rows) for each fold of a scheme:
    "full" = one fold, train = test = everything (in-sample);
    "loo"  = leave one run out;  "lolo" = leave one lot out."""
    lots = np.asarray(lots)
    idx = np.arange(len(lots))
    if scheme == "full":
        return [(idx, idx)]
    if scheme == "loo":
        return [(idx[idx != i], idx[idx == i]) for i in idx]
    if scheme == "lolo":
        return [(idx[lots != lot], idx[lots == lot]) for lot in np.unique(lots)]
    raise ValueError(f"unknown CV scheme {scheme!r}")


def cv_predict(X: np.ndarray, y: np.ndarray, lots: np.ndarray, scheme: str, weighted: bool,
               n_pcs: int = 1, method: str = "pca", **reduction_options) -> np.ndarray:
    """Held-out prediction for every row (in-sample for "full").  Lot weights
    are recomputed on each fold's own training rows."""
    pred = np.full(len(y), np.nan)
    for train, test in cv_folds(lots, scheme):
        w = lot_weights(lots[train]) if weighted else None
        pred[test], _ = fit_predict(X[train], y[train], w, X[test], n_pcs, method, lots[train],
                                    **reduction_options)
    return pred


def metrics(y_true: np.ndarray, y_pred: np.ndarray, w: np.ndarray, lot_sd: float) -> dict:
    """Weighted error metrics of per-run predictions (w = 1 for unweighted):

        rmse     = sqrt(sum w e^2 / sum w),            e = pred - true
        r2_cv    = 1 - sum w e^2 / sum w (y - ybar)^2  (cross-validated R^2)
        rel_rmse = rmse / lot_sd
    """
    e = y_pred - y_true
    ybar = np.sum(w * y_true) / np.sum(w)
    sse = np.sum(w * e**2)
    rmse = np.sqrt(sse / np.sum(w))
    return {
        "rmse": float(rmse),
        "rel_rmse": float(rmse / lot_sd),
        "r2_cv": float(1.0 - sse / np.sum(w * (y_true - ybar) ** 2)),
    }


# ===========================================================================
# 8. Report
# ===========================================================================

def sort_ascending(metric: str) -> bool:
    """RMSE: lower is better.  R^2: higher is better."""
    return metric == "rmse"


def summary_text(metrics_df: pd.DataFrame, gpc_lots: pd.DataFrame, explained: float,
                 noise_sd: float, lot_sd: float, failures: list[str], metric: str) -> str:
    """The ranking tables of summary.txt, one per CV scheme."""
    lines = [
        "GPC <- rheology linear link (y = GPC PC1 of the lot, x = rheology PC1"
        " [+ PC2 when n_pcs = 2] of the run)",
        "",
        f"GPC PC1 explained variance (21 aliquots): {explained:.1%}",
        f"SD of the 7 lot-mean GPC PC1 values (ddof=1): {lot_sd:.3f}",
        f"GPC noise: pooled within-lot SD of aliquot PC1: {noise_sd:.3f} "
        f"({noise_sd / lot_sd:.2f} x lot SD; the floor for rel_rmse)",
        "",
        "Lot means:",
        gpc_lots.to_string(index=False, float_format=lambda v: f"{v:.3f}"),
        "",
    ]
    notes = {
        "lolo": "leave one LOT out - the honest test of predicting a new lot",
        "loo": "leave one RUN out - optimistic: the lot's other runs stay in training",
        "full": "in-sample fit (no hold-out)",
    }
    columns = ["view", "feature", "n_pcs", "weighted", "r2_cv", "rmse", "rel_rmse",
               "r2_full", "slope", "slope2", "pstb_pred", "n_runs"]
    for scheme in ["lolo", "loo", "full"]:
        table = (metrics_df[metrics_df["scheme"] == scheme]
                 .sort_values(metric, ascending=sort_ascending(metric))[columns])
        lines += [f"=== {scheme}: {notes[scheme]} (sorted by {metric}) ===",
                  table.to_string(index=False, float_format=lambda v: f"{v:.3f}"), ""]
    if failures:
        lines += ["Skipped (feature build failed):", *[f"  {f}" for f in failures], ""]
    return "\n".join(lines)


def subset_grid_text(metrics_df: pd.DataFrame, metric: str, features: list[str]) -> str:
    """SWEEP_SUBSETS mode: one row per sweep subset, one column per feature."""
    lines = []
    for scheme in ("lolo", "loo"):
        sel = metrics_df[(metrics_df["scheme"] == scheme) & (~metrics_df["weighted"])]
        grid = sel.pivot(index="view", columns=["feature", "n_pcs"], values=metric)
        grid = grid.reindex(index=list(dict.fromkeys(sel["view"])),
                            columns=sorted(grid.columns, key=lambda c: (
                                features.index(c[0]) if c[0] in features else 99, c[1])))
        grid.columns = [f"{f} {k}PC" for f, k in grid.columns]
        lines += [f"=== Sweep subsets: {scheme} {METRIC_LABELS[metric]} (unweighted) ===",
                  grid.to_string(float_format=lambda v: f"{v:.3f}"), ""]
    return "\n".join(lines)


def header_text(settings: dict, mode: str, features: list[str], rheo_pcs: list[int],
                rheo_reduction: str, gpc_reduction: str) -> str:
    """The first lines of summary.txt: which config and settings made this run."""
    methods = (rheo_reduction, gpc_reduction)
    return (f"Config: {settings['CONFIG_PATH']}\nMode: {mode}\nFeatures: {', '.join(features)}\n"
            f"Rheology axes in the regression: {', '.join(map(str, rheo_pcs))}\n"
            f"Reduction: rheology {rheo_reduction.upper()}, GPC {gpc_reduction.upper()}"
            + (f" (LDA shrinkage {settings['LDA_SHRINKAGE']})" if "lda" in methods else "")
            + (f" (pca_lda: {settings['PCA_LDA_COMPONENTS']} PCs -> LDA, no shrinkage)"
               if "pca_lda" in methods else "") + "\n"
            f"Headline metric: {settings['HEADLINE_METRIC']} "
            f"({METRIC_LABELS[settings['HEADLINE_METRIC']]})\n\n")
