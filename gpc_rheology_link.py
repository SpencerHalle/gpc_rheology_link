#!/usr/bin/env python
"""
Which rheology data best predicts GPC?
======================================

This is the script you run.  Read it top to bottom: each STEP says what it
does and why, and the functions it calls are in link_functions.py (plots in
link_plots.py).  Every setting is in config.py.

    python gpc_rheology_link.py              (settings from config.py)
    python gpc_rheology_link.py my_copy.py   (settings from your own copy)

The question (Dr. Yee, Nov 2026)
--------------------------------
Seven polystyrene lots, PS01-PS07, were each measured two ways:
  * GPC: the molar-mass distribution (3 aliquots per lot), and
  * rheology: how the melt flows (tan(delta), G', G'' over a sweep of strain
    or frequency; 2-8 runs per lot).
If a rheology measurement carries the molar-mass information, it should be
able to predict where a lot sits in GPC space.  So, for each kind of
rheology data, we fit a straight line

    y = GPC PC1 score of the run's lot
    x = rheology PC1 score of the run         (optionally + PC2)
    y ~ a + b * x

and ask how well it predicts lots it was not fitted on.

The words used
--------------
  view     which rheology sweeps (e.g. "amplitude" = the LVE amplitude sweeps)
  feature  which quantity from them (tan_delta, complex_modulus, ...)
  PC1      first principal-component score: the one number that best
           summarises a whole curve.  PCA picks it automatically.
  model    one view x feature x number of rheology PCs
  loo      leave one RUN out: refit without one run, predict it (optimistic,
           the lot's other runs are still in the fit)
  lolo     leave one LOT out: refit without a whole lot, predict it.  This
           is the honest test of predicting a lot we have never seen.
  r2_cv    cross-validated R^2 = 1 - (held-out errors)^2 / (spread of y)^2.
           1 = perfect, 0 = no better than guessing the average.

Output: runs/<date_time>/ with CSV tables, summary.txt and plots/.
"""

from __future__ import annotations

import argparse
import datetime as dt
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import link_functions as lf

REPO_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = REPO_DIR / "config.py"


def main(argv: list[str] | None = None, out_dir: Path | None = None) -> Path:
    # =======================================================================
    # STEP 0. Settings
    # =======================================================================
    # Everything comes from the config file.  The command-line flags are
    # optional one-off overrides (e.g. --no-plots); leave them off normally.
    parser = argparse.ArgumentParser(description="Which rheology data best predicts GPC?")
    parser.add_argument("config", nargs="?", default=str(DEFAULT_CONFIG),
                        help="settings file (default: config.py)")
    parser.add_argument("--no-plots", action="store_true", help="override MAKE_PLOTS = False")
    parser.add_argument("--simplify", action="store_true", help="override SIMPLIFY = True")
    parser.add_argument("--sweep-subsets", action="store_true",
                        help="override SWEEP_SUBSETS = True")
    parser.add_argument("--views", nargs="+", help="override: run only these VIEWS")
    parser.add_argument("--features", nargs="+", choices=lf.ALL_FEATURES,
                        help="override FEATURES")
    parser.add_argument("--rheo-pcs", nargs="+", type=int, choices=[1, 2],
                        help="override RHEO_PCS")
    parser.add_argument("--reduction", choices=lf.REDUCTIONS, help="override RHEO_REDUCTION")
    parser.add_argument("--gpc-reduction", choices=lf.REDUCTIONS, help="override GPC_REDUCTION")
    args = parser.parse_args(argv)

    cfg = lf.load_config(args.config)
    print(f"[config] {cfg['CONFIG_PATH']}")
    make_plots = cfg["MAKE_PLOTS"] and not args.no_plots
    simplify = cfg["SIMPLIFY"] or args.simplify
    sweep_subsets = cfg["SWEEP_SUBSETS"] or args.sweep_subsets
    features = args.features or cfg["FEATURES"]
    rheo_pcs = args.rheo_pcs or cfg["RHEO_PCS"]
    rheo_reduction = args.reduction or cfg["RHEO_REDUCTION"]
    gpc_reduction = args.gpc_reduction or cfg["GPC_REDUCTION"]
    metric = cfg["HEADLINE_METRIC"]
    # LDA options, passed along to every fit.
    reduction_options = dict(pca_lda_components=cfg["PCA_LDA_COMPONENTS"],
                             lda_shrinkage=cfg["LDA_SHRINKAGE"])

    if args.views:
        unknown = [v for v in args.views if v not in cfg["VIEWS"]]
        if unknown:
            raise SystemExit(f"--views: {unknown} not in VIEWS ({', '.join(cfg['VIEWS'])})")
    # The models to compare: the VIEWS of the config, or in SWEEP_SUBSETS
    # mode every combination of sweeps within each data set.
    views = (lf.subset_views(cfg["SWEEP_SETS"]) if sweep_subsets
             else {v: cfg["VIEWS"][v] for v in (args.views or cfg["VIEWS"])})

    # Each run gets its own folder named by date and time, with a copy of
    # the settings next to the results.
    if out_dir is None:
        stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = REPO_DIR / "runs" / stamp
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(cfg["CONFIG_PATH"], out_dir / "config.py")

    # =======================================================================
    # STEP 1. GPC: one y value per lot
    # =======================================================================
    # Each GPC aliquot's weight-fraction curve (10k-1.5M g/mol, 50 points)
    # -> StandardScaler -> PCA fit once on all 21 aliquots -> PC1 score.
    # A lot's y is the mean PC1 of its 3 aliquots.  PC1 explains ~96% of the
    # GPC variance and runs from heavy lots (PS01, ~ +10) to light (PS03, ~ -11).
    # The spread between a lot's aliquots is GPC measurement noise: no
    # rheology model can honestly do better than that.
    aliquots, gpc_lots, explained, noise_sd = lf.gpc_scores(
        cfg["GPC"], gpc_reduction, **reduction_options)
    lot_sd = float(gpc_lots["gpc_pc1_mean"].std(ddof=1))
    y_by_lot = dict(zip(gpc_lots["lot"], gpc_lots["gpc_pc1_mean"]))
    print(f"[gpc] PC1 explains {explained:.1%}; lot SD {lot_sd:.3f}, noise SD {noise_sd:.3f}")

    # =======================================================================
    # STEPS 2-4, once for every view x feature (analyse_one, below main)
    # =======================================================================
    metric_rows, pred_rows, pstb_rows, failures = [], [], [], []
    for view_name, view in views.items():
        dataset = cfg["DATASETS"][view["dataset"]]
        samples = lf.read_manifest(dataset["data_dir"])
        # Training runs = runs of lots that have GPC.  PSTB (the target
        # material) has no GPC yet, so its runs are only predicted.
        train = [s for s in samples if s.role == "candidate" and s.batch in y_by_lot]
        pstb = [s for s in samples if s.role == "target"]
        lots = np.array([s.batch for s in train])
        y = np.array([y_by_lot[lot] for lot in lots])
        ids = [s.sample_id for s in train]

        for feature in features:
            try:
                m, p, t = analyse_one(view_name, feature, train, pstb, lots, y, ids, dataset,
                                      view["sweeps"], rheo_pcs, rheo_reduction,
                                      reduction_options, lot_sd)
            except Exception as exc:   # report it and carry on with the other models
                failures.append(f"{view_name}/{feature}: {exc}")
                print(f"[skip] {view_name}/{feature}: {exc}")
                continue
            metric_rows += m
            pred_rows += p
            pstb_rows += t
            for r in m:
                if r["scheme"] == "lolo" and not r["weighted"]:
                    print(f"[{view_name}/{feature}/{r['n_pcs']}PC] lolo "
                          f"r2_cv = {r['r2_cv']:.3f}, rmse = {r['rmse']:.3f}")

    # =======================================================================
    # STEP 5. Write the tables and summary.txt
    # =======================================================================
    metrics_df = pd.DataFrame(metric_rows)
    aliquots.to_csv(out_dir / "gpc_scores.csv", index=False)
    gpc_lots.to_csv(out_dir / "gpc_lot_scores.csv", index=False)
    pd.DataFrame(pred_rows).to_csv(out_dir / "predictions.csv", index=False)
    metrics_df.to_csv(out_dir / "metrics.csv", index=False)
    pd.DataFrame(pstb_rows).to_csv(out_dir / "pstb_rheo_pc1.csv", index=False)

    summary = lf.summary_text(metrics_df, gpc_lots, explained, noise_sd, lot_sd, failures, metric)
    if sweep_subsets and not metrics_df.empty:
        summary = lf.subset_grid_text(metrics_df, metric, features) + "\n" + summary
    mode = ("sweep subsets (SWEEP_SUBSETS: every sweep combination of SWEEP_SETS)"
            if sweep_subsets else f"views ({', '.join(views)})")
    summary = lf.header_text(cfg, mode, features, rheo_pcs, rheo_reduction, gpc_reduction) + summary
    (out_dir / "summary.txt").write_text(summary + "\n", encoding="utf-8")
    print(summary)

    # =======================================================================
    # STEP 6. Figures (drawn from the CSV files just written)
    # =======================================================================
    if make_plots:
        import link_plots
        if sweep_subsets:
            link_plots.make_subset_plots(out_dir, metric=metric, simplify=simplify)
        else:
            link_plots.make_plots(out_dir, metric=metric, simplify=simplify)

    print(f"\nWrote {out_dir}")
    return out_dir


def analyse_one(view_name, feature, train, pstb, lots, y, ids, dataset, sweeps, rheo_pcs,
                rheo_reduction, reduction_options, lot_sd):
    """STEPS 2-4 for one view x feature.  Returns three lists of table rows:
    (metrics, predictions, PSTB predictions)."""
    # -------------------------------------------------------------------
    # STEP 2. Rheology features: one row of numbers per run
    # -------------------------------------------------------------------
    # Each sweep is trimmed, sorted and interpolated onto a fixed grid; the
    # feature (e.g. tan delta) is computed at every grid point; the chosen
    # sweeps are put side by side.  Then log10 (see FEATURES in config.py).
    X_all = lf.rheology_feature_matrix(train + pstb, dataset, sweeps, feature)
    if np.any(X_all <= 0):
        raise ValueError(f"{view_name}/{feature}: non-positive values, cannot take log10")
    X_all = np.log10(X_all)
    X, X_pstb = X_all[: len(train)], X_all[len(train):]
    if not np.all(np.isfinite(X_all)):
        raise ValueError(f"{view_name}/{feature}: non-finite feature values")

    metric_rows, pred_rows, pstb_rows = [], [], []
    for n_pcs in rheo_pcs:
        tag = {"view": view_name, "feature": feature, "n_pcs": n_pcs,
               "reduction": rheo_reduction}
        # Unweighted: every run counts once.  Weighted: each run counts
        # 1 / (runs in its lot), so every lot counts equally (the LVE data
        # has 4-8 runs per lot).
        for weighted in (False, True):
            # ---------------------------------------------------------------
            # STEP 3. In-sample fit on every run
            # ---------------------------------------------------------------
            # log10 features -> StandardScaler -> PCA (n_pcs scores) ->
            # straight line.  Gives the slope, intercept and in-sample R^2,
            # each run's PC scores (for the plots), and the PSTB prediction.
            w_fit = lf.lot_weights(lots) if weighted else None
            pstb_pred, full = lf.fit_predict(X, y, w_fit, X_pstb, n_pcs, rheo_reduction,
                                             lots, **reduction_options)
            if not weighted:      # PC scores don't depend on the weighting
                pstb_rows += [
                    {**tag, "sample_id": s.sample_id, "rheo_pc1": z[0],
                     "rheo_pc2": z[1] if len(z) > 1 else np.nan,
                     "gpc_pc1_pred": float(p)}
                    for s, z, p in zip(pstb, full["z_test"], pstb_pred)
                ]

            # ---------------------------------------------------------------
            # STEP 4. Cross-validation: predict what the fit never saw
            # ---------------------------------------------------------------
            # For each scheme (full / loo / lolo) every run gets a prediction
            # from a model fitted WITHOUT it (loo) or without its whole lot
            # (lolo).  The scaler and PCA are refit inside every fold too, so
            # held-out runs never shape the PCs.  The errors of those
            # predictions give r2_cv, rmse and rel_rmse.
            w_metric = lf.lot_weights(lots) if weighted else np.ones(len(y))
            for scheme in lf.SCHEMES:
                pred = lf.cv_predict(X, y, lots, scheme, weighted, n_pcs, rheo_reduction,
                                     **reduction_options)
                metric_rows.append({
                    **tag, "scheme": scheme, "weighted": weighted,
                    **lf.metrics(y, pred, w_metric, lot_sd),
                    "r2_full": full["r2"], "slope": full["slope"],
                    "slope2": full["slope2"], "intercept": full["intercept"],
                    "pstb_pred": float(np.mean(pstb_pred)),
                    "n_runs": len(y), "n_lots": len(np.unique(lots)),
                })
                pred_rows += [
                    {**tag, "scheme": scheme, "weighted": weighted,
                     "sample_id": sid, "lot": lot, "rheo_pc1": z[0],
                     "rheo_pc2": z[1] if len(z) > 1 else np.nan,
                     "gpc_pc1_true": yt, "gpc_pc1_pred": yp}
                    for sid, lot, z, yt, yp in zip(ids, lots, full["z_train"], y, pred)
                ]
    return metric_rows, pred_rows, pstb_rows


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
