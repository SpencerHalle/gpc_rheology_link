"""
Proves this repo gives the same answers as the analysis it was carved out of
(LAML_ML_Code/new_bo/analysis/gpc_rheology_link.py).

tests/reference/<case>/ holds the output tables that new_bo produced on
2026-12-03 for five setting combinations, each = tests/reference/base_config.py
plus the lines in that case's overrides.py:

    default_pca       PCA both sides, 1 and 2 rheology PCs, all features, both views
    rheo_pca_lda      Tay's PCA -> LDA on the rheology side
    both_lda          shrinkage LDA on both sides
    sweep_subsets     every sweep combination (56 models)
    gpc_pca_lda_rmse  PCA -> LDA on the GPC side, 1 PC, 2 features, RMSE headline

This test reruns each case with this repo's code and compares every table
row by row.  On the Mac where the references were made (Python 3.11,
scikit-learn 1.9.0), every output file, summary.txt and plots included, was
byte-identical.  Newer library versions (checked: Python 3.13, scikit-learn
1.9.1, numpy 2.5) differ in two harmless ways, which the comparison allows:

  * last-digit rounding noise (about 1e-10 relative), so numbers must agree
    to 1e-6 rather than exactly;
  * the SIGN of a PCA/LDA axis.  A PC or LD axis has no natural direction,
    so a library may return it flipped.  The fitted line flips its slope to
    match and every prediction and score (R^2, RMSE) is unchanged.  So the
    PC scores and slopes of a model may differ from the reference by an
    overall minus sign, and likewise the GPC axis as a whole.

summary.txt is only the metrics table sorted and printed (identical models,
e.g. |G*| and |eta*|, can swap places on a tie), so only its GPC header
lines are compared exactly.

Run:  python tests/test_matches_new_bo.py        (about 1 minute)
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import gpc_rheology_link  # noqa: E402

REFERENCE = REPO / "tests" / "reference"
TABLES = ["gpc_scores.csv", "gpc_lot_scores.csv", "metrics.csv", "predictions.csv",
          "pstb_rheo_pc1.csv"]
RTOL, ATOL = 1e-6, 1e-6
# Columns measured along the GPC axis: they all flip if that axis flips.
GPC_AXIS_COLUMNS = {"gpc_pc1", "gpc_pc1_mean", "gpc_pc1_true", "gpc_pc1_pred",
                    "intercept", "pstb_pred"}
# Columns measured along a rheology axis (or multiplying one): each model's
# may flip as a whole.
FREE_SIGN_COLUMNS = {"rheo_pc1", "rheo_pc2", "slope", "slope2"}
MODEL_KEYS = ["view", "feature", "n_pcs"]


def close(a, b) -> bool:
    return np.allclose(a, b, rtol=RTOL, atol=ATOL, equal_nan=True)


def compare_table(name: str, ours: pd.DataFrame, ref: pd.DataFrame,
                  gpc_sign: float) -> list[str]:
    """Problems found comparing one table (empty list = they agree)."""
    if list(ours.columns) != list(ref.columns):
        return [f"{name}: columns differ: {list(ours.columns)} vs {list(ref.columns)}"]
    if len(ours) != len(ref):
        return [f"{name}: {len(ours)} rows vs {len(ref)} in the reference"]
    problems = []
    for col in ref.columns:
        a, b = ours[col], ref[col]
        if not pd.api.types.is_numeric_dtype(b) or pd.api.types.is_bool_dtype(b):
            if not (a.astype(str).to_numpy() == b.astype(str).to_numpy()).all():
                problems.append(f"{name}: column {col} text differs")
            continue
        a, b = a.to_numpy(float), b.to_numpy(float)
        if col in GPC_AXIS_COLUMNS:
            b = gpc_sign * b
        if col in FREE_SIGN_COLUMNS:
            # Allow one overall sign per model (view x feature x n_pcs).
            for model, rows in ref.groupby(MODEL_KEYS).indices.items():
                if not (close(a[rows], b[rows]) or close(a[rows], -b[rows])):
                    problems.append(f"{name}: column {col} differs for {model}")
        elif not close(a, b):
            worst = np.nanmax(np.abs(a - b))
            problems.append(f"{name}: column {col} differs (max |diff| {worst:.3g})")
    return problems


def run_case(case: Path, work: Path) -> list[str]:
    # Config = frozen base config + this case's overrides, without plots
    # (the plots are drawn from these same tables).
    config = work / f"{case.name}_config.py"
    config.write_text(
        (REFERENCE / "base_config.py").read_text(encoding="utf-8") + "\n"
        + (case / "overrides.py").read_text(encoding="utf-8") + "\nMAKE_PLOTS = False\n",
        encoding="utf-8")
    out = gpc_rheology_link.main([str(config)], out_dir=work / case.name)

    # Did the GPC axis come out flipped?  (Then every GPC-axis number is.)
    ours_gpc = pd.read_csv(out / "gpc_scores.csv")["gpc_pc1"].to_numpy()
    ref_gpc = pd.read_csv(case / "gpc_scores.csv.gz")["gpc_pc1"].to_numpy()
    gpc_sign = -1.0 if close(ours_gpc, -ref_gpc) and not close(ours_gpc, ref_gpc) else 1.0

    problems = []
    for table in TABLES:
        problems += compare_table(table, pd.read_csv(out / table),
                                  pd.read_csv(case / f"{table}.gz"), gpc_sign)
    # summary.txt: the settings and GPC lines at the top (after the Config
    # path, which always differs), up to the lot-means table.
    ours = (out / "summary.txt").read_text(encoding="utf-8").splitlines()[1:]
    ref = (case / "summary.txt").read_text(encoding="utf-8").splitlines()
    stop = ref.index("Lot means:")
    if ours[:stop] != ref[:stop]:
        problems.append("summary.txt header (settings / GPC statistics) differs")
    return problems


def main() -> int:
    cases = sorted(p for p in REFERENCE.iterdir() if p.is_dir())
    failed = []
    with tempfile.TemporaryDirectory() as tmp:
        for case in cases:
            print(f"\n=== {case.name} ===")
            problems = run_case(case, Path(tmp))
            for p in problems:
                print(f"  MISMATCH {p}")
            if problems:
                failed.append(case.name)
            else:
                print(f"  ok: {case.name} matches new_bo")
    print()
    if failed:
        print(f"FAILED: {', '.join(failed)}")
        return 1
    print(f"{len(cases)} cases match new_bo")
    return 0


if __name__ == "__main__":
    sys.exit(main())
