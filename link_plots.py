"""Figures for the GPC <-> rheology link analysis (called by gpc_rheology_link.py).

The figures are drawn only from the CSV files a run writes, so they can be
redrawn for an old run folder without redoing the analysis:

    python -c "import link_plots; link_plots.make_plots('runs/<date_time>')"

Question: which rheology data (view x feature) best predicts GPC?  The model is
a simple linear regression

    y = GPC PC1 score averaged per lot   (lots PS01..PS07)
    x = rheology PC1 score of each rheology run

so every run in a lot shares the lot's y; in an x-y scatter each lot is a short
horizontal row of points.  Three validation schemes are compared:

    full  in-sample fit (R^2)
    loo   leave one *run* out  (optimistic: the lot's other runs stay in)
    lolo  leave one *lot* out  (the honest test of predicting a new lot)

each unweighted and weighted (weighted = every lot counts equally regardless of
how many runs it has).

``make_plots(out_dir)`` reads the CSVs written by ``gpc_rheology_link.py``
from ``out_dir`` and writes PNGs into ``out_dir / "plots"``:

    fit_<view>_<feature>.png  scatter + full fit | LOO pred-vs-true | LOLO pred-vs-true
    fit_<view>_<feature>_2pc.png  same for the 2-PC model (y ~ PC1 + PC2); its
                              first panel is PC1 x PC2 with the fitted plane
                              drawn as contour lines of predicted GPC PC1
    ranking_r2_cv.png         cross-validated R^2 of every view x feature (LOO and LOLO)
    ranking_rmse.png          relative RMSE (RMSE / SD of lot means)
    gpc_pc1_by_lot.png        GPC aliquot scores per lot with lot means

Run this file directly to render the figures from synthetic data (smoke test).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: figures are only ever written to disk
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# --------------------------------------------------------------------------
# Style
# --------------------------------------------------------------------------
LOT_ORDER = ["PS01", "PS02", "PS03", "PS04", "PS05", "PS06", "PS07"]
# Fixed lot -> colour mapping so a lot keeps its colour in every figure.
LOT_COLORS = dict(zip(LOT_ORDER, [
    "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6",
]))
OTHER_COLOR = "#888888"
TEXT = "#333333"      # primary ink: titles, labels
MUTED = "#666666"     # secondary ink: annotations, reference-line labels
GRID = "#e5e5e5"
REF_LINE = "#999999"

# Scheme markers for the ranking plots (identity carried by shape *and* colour,
# so the plot still reads in greyscale).
SCHEME_STYLE = {
    "loo": dict(marker="o", color="#2a78d6", label="LOO (leave one run out)"),
    "lolo": dict(marker="D", color="#eb6834", label="LOLO (leave one lot out)"),
}

MS = 6          # marker size in points
EDGE = 0.6      # thin white marker edge
LW = 1.6        # line width

R2_CLIP = -1.0  # CV R^2 below this is drawn at the axis edge with a "<-1" note

plt.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "axes.edgecolor": "#bbbbbb",
    "axes.labelcolor": TEXT,
    "axes.titlecolor": TEXT,
    "text.color": TEXT,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "axes.axisbelow": True,
    "legend.frameon": False,
    "legend.fontsize": 8,
    "savefig.dpi": 150,
})


def lot_color(lot: str) -> str:
    return LOT_COLORS.get(str(lot), OTHER_COLOR)


def _lots_sorted(lots) -> list[str]:
    """Known lots in PS01..PS07 order, then any unknown lots alphabetically."""
    lots = {str(x) for x in lots}
    known = [lot for lot in LOT_ORDER if lot in lots]
    return known + sorted(lots - set(known))


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
def _to_bool(s: pd.Series) -> pd.Series:
    """`weighted` may arrive as real bools or as 'True'/'False' strings."""
    if s.dtype == bool:
        return s
    return s.astype(str).str.strip().str.lower().map(
        {"true": True, "1": True, "false": False, "0": False})


def load_inputs(out_dir: Path) -> dict[str, pd.DataFrame]:
    out_dir = Path(out_dir)
    d = {
        "gpc": pd.read_csv(out_dir / "gpc_scores.csv"),
        "gpc_lot": pd.read_csv(out_dir / "gpc_lot_scores.csv"),
        "pred": pd.read_csv(out_dir / "predictions.csv"),
        "metrics": pd.read_csv(out_dir / "metrics.csv"),
    }
    pstb = out_dir / "pstb_rheo_pc1.csv"
    d["pstb"] = (pd.read_csv(pstb) if pstb.exists()
                 else pd.DataFrame(columns=["view", "feature", "sample_id", "rheo_pc1"]))
    for k in ("pred", "metrics"):
        d[k]["weighted"] = _to_bool(d[k]["weighted"])
    # Runs from before the 2-PC option (2026-11-17) were all 1-PC models.
    for k in ("pred", "metrics", "pstb"):
        if "n_pcs" not in d[k]:
            d[k]["n_pcs"] = 1
    return d


def _metric_row(metrics: pd.DataFrame, view, feature, scheme, weighted, n_pcs=1):
    m = metrics[(metrics.view == view) & (metrics.feature == feature)
                & (metrics.n_pcs == n_pcs)
                & (metrics.scheme == scheme) & (metrics.weighted == weighted)]
    return None if m.empty else m.iloc[0]


def _pretty(name: str) -> str:
    return str(name).replace("_", " ")


def _axis(row) -> str:
    """Rheology axis prefix for labels: "LD" for an LDA run, else "PC"."""
    return "LD" if row is not None and row.get("reduction", "pca") in ("lda", "pca_lda") else "PC"


def _pcs_label(n_pcs) -> str:
    """'' for the original 1-PC model, ' (2 PCs)' otherwise - for labels."""
    return "" if int(n_pcs) == 1 else f" ({int(n_pcs)} PCs)"


def _pcs_suffix(n_pcs) -> str:
    """'' or '_2pc' - for file names (1-PC names stay as they always were)."""
    return "" if int(n_pcs) == 1 else f"_{int(n_pcs)}pc"


def _models(metrics: pd.DataFrame):
    """Every (view, feature, n_pcs) in the metrics table, in table order."""
    return metrics[["view", "feature", "n_pcs"]].drop_duplicates().itertuples(index=False)


# --------------------------------------------------------------------------
# Figure 1: per-model fit
# --------------------------------------------------------------------------
def _scatter_lots(ax, df, x, y, label=True):
    """Points coloured by lot, one legend entry per lot."""
    for lot in _lots_sorted(df.lot.unique()):
        sub = df[df.lot.astype(str) == lot]
        ax.plot(sub[x], sub[y], ls="none", marker="o", ms=MS, mfc=lot_color(lot),
                mec="white", mew=EDGE, label=lot if label else None, zorder=3)


def _panel_fit(ax, runs, pstb, full, full_w):
    """(a) rheology PC1 vs lot-mean GPC PC1 with the in-sample fit lines."""
    _scatter_lots(ax, runs, "rheo_pc1", "gpc_pc1_true")

    xs = list(runs.rheo_pc1) + list(pstb.rheo_pc1)
    lo, hi = min(xs), max(xs)
    pad = 0.05 * (hi - lo or 1.0)
    xx = np.array([lo - pad, hi + pad])
    if full is not None:
        # Without a weighted line to contrast with, "unweighted" is just jargon.
        ax.plot(xx, full.intercept + full.slope * xx, color=TEXT, lw=LW,
                label="fit (unweighted)" if full_w is not None else "best-fit line",
                zorder=2)
    if full_w is not None:
        ax.plot(xx, full_w.intercept + full_w.slope * xx, color=TEXT, lw=LW,
                ls="--", label="fit (lots weighted equally)", zorder=2)

    # PSTB has no GPC, so put it *on* the unweighted line at its prediction.
    if full is not None and len(pstb):
        ax.plot(pstb.rheo_pc1, full.intercept + full.slope * pstb.rheo_pc1,
                ls="none", marker="o", ms=MS + 1, mfc="none", mec="black",
                mew=1.2, label="PSTB (predicted)", zorder=4)

    # Direct lot label just right of the last run in each row; legend still
    # carries identity, these just save the eye a round trip.
    for lot in _lots_sorted(runs.lot.unique()):
        sub = runs[runs.lot.astype(str) == lot]
        ax.annotate(lot, (sub.rheo_pc1.max(), sub.gpc_pc1_true.iloc[0]),
                    xytext=(5, 0), textcoords="offset points", va="center",
                    fontsize=7, color=MUTED)

    ax.set_xlabel(f"rheology {_axis(full)}1 score (per run)")
    ax.set_ylabel("GPC PC1 score (lot mean)")
    # Stats go in the title (like panels b/c) rather than a corner label,
    # which the fit line crosses whenever the slope is negative.
    stats = "" if full is None else (f"\nR² = {full.r2_full:.2f}  ({int(full.n_runs)} runs, "
                                     f"{int(full.n_lots)} lots)")
    ax.set_title("Rheology vs GPC, in-sample fit" + stats)


def _panel_plane(ax, runs, pstb, full):
    """(a) for the 2-PC model: rheology PC1 x PC2 per run, coloured by lot,
    with the in-sample fitted plane y = a + b1*PC1 + b2*PC2 drawn as straight
    contour lines of predicted GPC PC1.  If the lots line up across the
    contours in GPC order, the two scores together carry the GPC ordering."""
    xs = pd.concat([runs.rheo_pc1, pstb.rheo_pc1]).astype(float)
    ys = pd.concat([runs.rheo_pc2, pstb.rheo_pc2]).astype(float)
    px = 0.08 * (xs.max() - xs.min() or 1.0)
    py = 0.08 * (ys.max() - ys.min() or 1.0)
    gx, gy = np.meshgrid(np.linspace(xs.min() - px, xs.max() + px, 60),
                         np.linspace(ys.min() - py, ys.max() + py, 60))
    if full is not None:
        plane = full.intercept + full.slope * gx + full.slope2 * gy
        cs = ax.contour(gx, gy, plane, levels=8, colors=REF_LINE, linewidths=0.8,
                        linestyles="solid",
                        zorder=1)
        ax.clabel(cs, fontsize=6.5, fmt="%.0f", colors=MUTED)
        ax.plot([], [], color=REF_LINE, lw=0.8, label="fitted GPC PC1 (contours)")
    _scatter_lots(ax, runs, "rheo_pc1", "rheo_pc2")
    if len(pstb):
        ax.plot(pstb.rheo_pc1, pstb.rheo_pc2, ls="none", marker="o", ms=MS + 1,
                mfc="none", mec="black", mew=1.2, label="PSTB (no GPC yet)", zorder=4)
    a = _axis(full)
    ax.set_xlabel(f"rheology {a}1 score (per run)")
    ax.set_ylabel(f"rheology {a}2 score (per run)")
    stats = "" if full is None else (f"\nR² = {full.r2_full:.2f}  ({int(full.n_runs)} runs, "
                                     f"{int(full.n_lots)} lots)")
    ax.set_title(f"Rheology {a}1 × {a}2, in-sample plane fit" + stats)


def _panel_pred(ax, preds, m, title, lims):
    """(b)/(c) cross-validated prediction vs truth, with the y = x line."""
    ax.plot(lims, lims, color=REF_LINE, lw=1.0, ls=":", label="perfect (y = x)",
            zorder=1)
    _scatter_lots(ax, preds, "gpc_pc1_true", "gpc_pc1_pred")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_aspect("equal", adjustable="box")
    stats = "" if m is None else f"\ncross-validated R² = {m.r2_cv:.2f}, RMSE = {m.rmse:.2f}"
    ax.set_title(title + stats)
    ax.set_xlabel("true GPC PC1 (lot mean)")
    ax.set_ylabel("predicted GPC PC1")


def plot_fit(d, view, feature, out_path: Path, simple: bool = False,
             n_pcs: int = 1) -> Path:
    """Three panels (fit | LOO | LOLO), or with ``simple`` just the fit panel
    (GPC vs rheology) with only the unweighted fit line - for showing the idea
    to someone new, where cross-validation and the weighting are extra concepts.
    For a 2-PC model the fit panel is the PC1 x PC2 plane (``_panel_plane``)."""
    pred, metrics = d["pred"], d["metrics"]
    sel = ((pred.view == view) & (pred.feature == feature) & (~pred.weighted)
           & (pred.n_pcs == n_pcs))
    full_runs = pred[sel & (pred.scheme == "full")]
    loo = pred[sel & (pred.scheme == "loo")]
    lolo = pred[sel & (pred.scheme == "lolo")]
    pstb = d["pstb"][(d["pstb"].view == view) & (d["pstb"].feature == feature)
                     & (d["pstb"].n_pcs == n_pcs)]

    # Shared limits for LOO/LOLO so the two panels compare directly.  Bad
    # models can predict far outside the data; that is the point, so include it.
    vals = pd.concat([col for df in (loo, lolo)
                      for col in (df.gpc_pc1_true, df.gpc_pc1_pred)]).dropna()
    lo, hi = (vals.min(), vals.max()) if len(vals) else (-1.0, 1.0)
    pad = 0.08 * (hi - lo or 1.0)
    lims = (lo - pad, hi + pad)

    if simple:
        fig, ax = plt.subplots(figsize=(7.5, 5.5), layout="constrained")
        axes = [ax]
    else:
        fig, axes = plt.subplots(1, 3, figsize=(16, 5), layout="constrained",
                                 gridspec_kw=dict(width_ratios=[1.35, 1, 1]))
    row = lambda scheme, w=False: _metric_row(metrics, view, feature, scheme, w, n_pcs)  # noqa: E731
    if n_pcs == 1:
        _panel_fit(axes[0], full_runs, pstb, row("full"),
                   None if simple else row("full", True))
    else:
        _panel_plane(axes[0], full_runs, pstb, row("full"))
    if not simple:
        _panel_pred(axes[1], loo, row("loo"), "Leave one run out", lims)
        _panel_pred(axes[2], lolo, row("lolo"), "Leave one lot out (new-lot test)", lims)
    # One shared legend below the panels: in-axes legends kept landing on
    # points (bad models scatter predictions into every corner).
    labels = {}
    for ax in axes:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            labels.setdefault(lab, h)
    fig.legend(labels.values(), labels.keys(), loc="outside lower center",
               ncol=min(len(labels), 6 if simple else 99), fontsize=8, handlelength=1.8)
    a = _axis(row("full"))
    source = f"rheology {a}1" if n_pcs == 1 else f"rheology {a}1 + {a}2"
    fig.suptitle(f"{_pretty(view)} sweep, {_pretty(feature)}: "
                 f"predicting GPC PC1 from {source}", color=TEXT, fontsize=11)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


# --------------------------------------------------------------------------
# Figures 2-3: rankings
# --------------------------------------------------------------------------
def _ranking_table(metrics: pd.DataFrame, col: str) -> pd.DataFrame:
    """Wide table: one row per view x feature, columns (scheme, weighted)."""
    m = metrics[metrics.scheme.isin(["loo", "lolo"])]
    wide = m.pivot_table(index=["view", "feature", "n_pcs"], columns=["scheme", "weighted"],
                         values=col, aggfunc="first")
    return wide


ALL_SERIES = [("loo", False), ("loo", True), ("lolo", False), ("lolo", True)]


def plot_ranking(metrics, col, out_path, *, xlabel, title, refs, clip_low=None,
                 higher_is_better=True, series=ALL_SERIES):
    """Dot plot, one row per view x feature.  ``series`` = which
    (scheme, weighted) markers to draw; rows are sorted by the last
    unweighted scheme listed (LOLO normally, LOO when only LOO is drawn).
    With a single series there is no legend: the title names it."""
    wide = _ranking_table(metrics, col)
    sort_by = [sw for sw in series if not sw[1]][-1]
    key = wide.get(sort_by, pd.Series(np.nan, index=wide.index))
    order = key.sort_values(ascending=higher_is_better, na_position="first").index
    wide = wide.loc[order]
    labels = [f"{_pretty(v)} / {_pretty(f)}{_pcs_label(k)}" for v, f, k in wide.index]
    y = np.arange(len(wide))

    fig, ax = plt.subplots(figsize=(7.5, 1.2 + 0.42 * len(wide)),
                           layout="constrained")
    wide = wide[[c for c in series if c in wide.columns]]
    data_vals = wide.to_numpy(dtype=float).ravel()
    data_vals = data_vals[np.isfinite(data_vals)]
    lo_data = min(data_vals.min(), min(refs)) if len(data_vals) else min(refs)
    hi_data = max(data_vals.max(), max(refs)) if len(data_vals) else max(refs)
    lo_axis = max(lo_data, clip_low) if clip_low is not None else lo_data
    span = hi_data - lo_axis or 1.0
    xmin, xmax = lo_axis - 0.12 * span, hi_data + 0.05 * span

    for r in refs:
        ax.axvline(r, color=REF_LINE, lw=1.0, ls="--", zorder=1)

    # Offset weighted/unweighted vertically by a hair so they never overplot.
    single = len(series) == 1
    for scheme, st in SCHEME_STYLE.items():
        for weighted, dy in ((False, -0.13), (True, 0.13)):
            if (scheme, weighted) not in series or (scheme, weighted) not in wide.columns:
                continue
            dy = 0.0 if single else dy
            v = wide[(scheme, weighted)].to_numpy(dtype=float)
            clipped = (v < clip_low) if clip_low is not None else np.zeros(len(v), bool)
            shown = np.where(clipped, xmin + 0.02 * span, v)
            lab = st["label"] + (", lots weighted" if weighted else "")
            # One dot per row has room to be bigger; four per row need to stay small.
            ax.plot(shown, y + dy, ls="none", marker=st["marker"], ms=11 if single else MS,
                    mfc="none" if weighted else st["color"], mec=st["color"]
                    if weighted else "white", mew=1.2 if weighted else EDGE,
                    label=lab, zorder=3)
            for yi, vi, ci in zip(y + dy, v, clipped):
                if ci:  # point is off-axis: say so and give the real value
                    ax.annotate(f"◀ {vi:.1f}", (xmin + 0.02 * span, yi),
                                xytext=(7, 0), textcoords="offset points",
                                va="center", fontsize=6.5, color=MUTED)

    ax.set_xlim(xmin, xmax)
    # Extra headroom above the top row holds the reference-line labels, so
    # they never collide with the title.
    ax.set_ylim(-0.6, len(wide) + 0.1)
    ax.set_yticks(y, labels)
    ax.tick_params(axis="y", length=0, labelcolor=TEXT)
    ax.grid(axis="y", visible=False)
    ax.set_title(title)
    # Legend below the plot so it never sits on top of a row of points.
    if not single:
        fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center",
                   ncol=2, fontsize=7.5)
    for r in refs:
        # Label sits left of its line (the "perfect" line is at the right edge).
        ax.annotate(refs[r], (r, len(wide) - 0.3), xytext=(-4, 0),
                    textcoords="offset points", ha="right", va="center",
                    fontsize=7, color=MUTED)
    if clip_low is not None and (data_vals < clip_low).any():
        xlabel += f"\n◀ value = off scale (< {clip_low:g}); true value printed"
    ax.set_xlabel(xlabel)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


# --------------------------------------------------------------------------
# Figure 4: GPC noise vs lot spread
# --------------------------------------------------------------------------
def plot_gpc_by_lot(gpc, gpc_lot, out_path):
    lots = _lots_sorted(gpc.lot.unique())
    rng = np.random.default_rng(0)  # deterministic jitter
    fig, ax = plt.subplots(figsize=(7, 4.2), layout="constrained")
    means = gpc_lot.set_index(gpc_lot.lot.astype(str))
    for i, lot in enumerate(lots):
        v = gpc[gpc.lot.astype(str) == lot].gpc_pc1
        jit = rng.uniform(-0.12, 0.12, len(v))
        ax.plot(i + jit, v, ls="none", marker="o", ms=MS, mfc=lot_color(lot),
                mec="white", mew=EDGE, zorder=3)
        if lot in means.index:
            mu = means.loc[lot, "gpc_pc1_mean"]
            ax.plot([i - 0.28, i + 0.28], [mu, mu], color=TEXT, lw=2, zorder=4,
                    label="lot mean" if i == 0 else None)
    # Legend proxy in neutral grey: colour already = lot (x axis), so a
    # coloured swatch would wrongly suggest "aliquot" means PS01.
    ax.plot([], [], ls="none", marker="o", ms=MS, mfc=OTHER_COLOR, mec="white",
            mew=EDGE, label="GPC aliquot (colour = lot)")
    ax.set_xticks(range(len(lots)), lots)
    ax.tick_params(axis="x", labelcolor=TEXT)
    ax.grid(axis="x", visible=False)
    ax.set_xlim(-0.6, len(lots) - 0.4)
    ax.set_ylabel("GPC PC1 score")
    ax.set_xlabel("lot")
    within = gpc_lot.gpc_pc1_sd.mean()
    between = gpc_lot.gpc_pc1_mean.std(ddof=1)
    ax.set_title("GPC PC1 per aliquot: replicate noise vs. lot-to-lot spread\n"
                 f"mean within-lot SD = {within:.2f}, SD of lot means = {between:.2f}")
    ax.legend(loc="best")
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------
def make_plots(out_dir: Path, metric: str = "r2_cv", simplify: bool = False) -> list[Path]:
    """Render every figure from the CSVs in ``out_dir``; return the PNG paths.

    Both ranking figures (cross-validated R^2 and relative RMSE) are always
    drawn; ``metric`` (the headline metric) only decides which comes first.
    ``simplify`` adds introductory versions next to the full figures:
    simple_fit_*.png (GPC vs rheology fit panel only) and
    simple_ranking_r2_cv.png and simple_ranking_rmse.png (one dot per model:
    unweighted leave-one-run-out).
    """
    out_dir = Path(out_dir)
    plot_dir = out_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    d = load_inputs(out_dir)
    paths: list[Path] = []

    for view, feature, k in _models(d["metrics"]):
        paths.append(plot_fit(d, view, feature,
                              plot_dir / f"fit_{view}_{feature}{_pcs_suffix(k)}.png",
                              n_pcs=k))

    rankings = {
        "r2_cv": lambda: plot_ranking(
            d["metrics"], "r2_cv", plot_dir / "ranking_r2_cv.png",
            xlabel="cross-validated R² (1 = perfect)",
            title="Which rheology data predicts GPC? Cross-validated R²",
            refs={0.0: "no better than the mean", 1.0: "perfect"}, clip_low=R2_CLIP),
        "rmse": lambda: plot_ranking(
            d["metrics"], "rel_rmse", plot_dir / "ranking_rmse.png",
            xlabel="relative RMSE = RMSE / SD of lot means (lower is better)",
            title="Which rheology data predicts GPC? Cross-validated relative RMSE",
            refs={1.0: "no better than the mean"}, higher_is_better=False),
    }
    for name in sorted(rankings, key=lambda n: n != metric):   # headline first
        paths.append(rankings[name]())
    paths.append(plot_gpc_by_lot(d["gpc"], d["gpc_lot"],
                                 plot_dir / "gpc_pc1_by_lot.png"))
    if simplify:
        paths += simple_plots(d, plot_dir)
    return paths


def simple_plots(d, plot_dir: Path) -> list[Path]:
    """Introductory figures (--simplify): illustration only.  Leave one run
    out is the optimistic test; the full figures keep leave one lot out."""
    paths = []
    for view, feature, k in _models(d["metrics"]):
        paths.append(plot_fit(d, view, feature,
                              plot_dir / f"simple_fit_{view}_{feature}{_pcs_suffix(k)}.png",
                              simple=True, n_pcs=k))
    paths.append(plot_ranking(
        d["metrics"], "r2_cv", plot_dir / "simple_ranking_r2_cv.png",
        xlabel="cross-validated R² (1 = perfect)",
        title="How well does each kind of rheology data predict GPC?\n"
              "Cross-validated R², leave one run out",
        refs={0.0: "no better than the mean", 1.0: "perfect"}, clip_low=R2_CLIP,
        series=[("loo", False)]))
    # Plain RMSE (GPC PC1 units) rather than the relative version: more
    # familiar to a newcomer.  Only the "perfect" line - a "guessing the
    # average" reference was tried and dropped as one concept too many.
    paths.append(plot_ranking(
        d["metrics"], "rmse", plot_dir / "simple_ranking_rmse.png",
        xlabel="cross-validated RMSE, in GPC PC1 units (lower is better)",
        title="How well does each kind of rheology data predict GPC?\n"
              "Root-mean-square error, leave one run out",
        refs={0.0: "perfect"},
        higher_is_better=False, series=[("loo", False)]))
    return paths


# --------------------------------------------------------------------------
# Sweep-subset mode (SWEEP_SUBSETS = True in config.py)
# --------------------------------------------------------------------------
# Readable names for each sweep, per sweep set.  View names look like
# "B-freq_200+freq_165" (set, then the sweeps joined by "+").
SWEEP_LABELS = {
    "LVE": {"amp_50": "amp 50 rad/s", "amp_5": "amp 5 rad/s", "amp_0p5": "amp 0.5 rad/s"},
    "B": {"amp_5": "amp 5 rad/s", "freq_200": "freq 200 °C", "freq_165": "freq 165 °C"},
}
SET_TITLES = {"LVE": "LVE runs (amplitude sweeps, 200 °C)",
              "B": "Test set B (2 runs per lot)"}
# One-hue sequential ramp (light = poor, dark = good).
GOOD_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list(
    "good_blue", ["#f2f6fc", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])


def _split_view(view: str) -> tuple[str, list[str]]:
    set_name, sweeps = str(view).split("-", 1)
    return set_name, sweeps.split("+")


def _subset_label(view: str) -> str:
    set_name, sweeps = _split_view(view)
    names = SWEEP_LABELS.get(set_name, {})
    return " + ".join(names.get(s, s) for s in sweeps)


def plot_subset_heatmap(metrics: pd.DataFrame, scheme: str, out_path: Path,
                        metric: str = "r2_cv") -> Path:
    """Headline metric per sweep subset (rows) x feature (columns), one panel
    per sweep set.  Cells carry the value; dark = good for either metric.

    r2_cv: colour clipped to [0, 1], so a useless model (R^2 <= 0) is the
           lightest cell rather than stretching the scale.
    rmse:  colour runs from 0 (dark, perfect) to the SD of the lot means
           (light, no better than guessing the mean), shared by both panels.
    """
    sel = metrics[(metrics.scheme == scheme) & (~metrics.weighted)]
    sets = list(dict.fromkeys(_split_view(v)[0] for v in sel.view))
    # One column per feature x PC count, e.g. "tan delta" then "tan delta (2 PCs)".
    sel = sel.assign(column=[f"{_pretty(f)}{_pcs_label(k)}"
                             for f, k in zip(sel.feature, sel.n_pcs)])
    feature_order = list(dict.fromkeys(sel.feature))
    features = list(dict.fromkeys(
        sel.assign(f_rank=sel.feature.map(feature_order.index))
           .sort_values(["f_rank", "n_pcs"], kind="stable").column))
    if metric == "rmse":
        # rel_rmse = rmse / lot SD, so the lot SD is recoverable from any row.
        vmax = float((sel.rmse / sel.rel_rmse).median())
        cmap, clip = GOOD_CMAP.reversed(), (0.0, vmax)
        cbar_label = f"cross-validated RMSE (GPC PC1 units; {vmax:.1f} = SD of lot means)"
        dark = lambda v: v < 0.45 * vmax                       # noqa: E731
        fmt = "{:.1f}"
        name = "cross-validated RMSE"
    else:
        vmax = 1.0
        cmap, clip = GOOD_CMAP, (0.0, 1.0)
        cbar_label = "cross-validated R² (colour clipped to 0–1)"
        dark = lambda v: v > 0.55                              # noqa: E731
        fmt = "{:.2f}"
        name = "cross-validated R²"

    fig, axes = plt.subplots(1, len(sets), figsize=((2.2 + 0.75 * len(features)) * len(sets), 4.8),
                             layout="constrained", squeeze=False)
    for ax, set_name in zip(axes[0], sets):
        part = sel[sel.view.map(lambda v: _split_view(v)[0] == set_name)]
        views = list(dict.fromkeys(part.view))      # singles, pairs, triple
        grid = (part.pivot(index="view", columns="column", values=metric)
                .reindex(index=views, columns=features))
        image = ax.imshow(grid.clip(*clip).to_numpy(), cmap=cmap, vmin=clip[0],
                          vmax=clip[1], aspect="auto")
        for i in range(grid.shape[0]):
            for j in range(grid.shape[1]):
                v = grid.iat[i, j]
                if pd.isna(v):
                    continue
                ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=8.5,
                        color="white" if dark(v) else TEXT)
        ax.set_xticks(range(len(features)), features, rotation=30, ha="right")
        ax.set_yticks(range(len(views)), [_subset_label(v) for v in views])
        ax.grid(False)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(SET_TITLES.get(set_name, set_name))
    fig.colorbar(image, ax=axes[0].tolist(), shrink=0.8, label=cbar_label)
    scheme_text = {"lolo": "leave one lot out (new-lot test)",
                   "loo": "leave one run out (optimistic)"}.get(scheme, scheme)
    fig.suptitle(f"{name} by sweep subset and feature, {scheme_text}",
                 color=TEXT, fontsize=11)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def make_subset_plots(out_dir: Path, n_fit_plots: int = 3,
                      metric: str = "r2_cv", simplify: bool = False) -> list[Path]:
    """Figures for a --sweep-subsets run: heatmaps of the headline ``metric``
    (LOLO, LOO), fit plots for the top ``n_fit_plots`` models by LOLO
    ``metric``, and the GPC-by-lot plot.
    (56 per-model fit plots would bury the result, so only the top few.)"""
    out_dir = Path(out_dir)
    plot_dir = out_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    d = load_inputs(out_dir)
    paths = [plot_subset_heatmap(d["metrics"], scheme,
                                 plot_dir / f"subsets_{metric}_{scheme}.png", metric)
             for scheme in ("lolo", "loo")]
    m = d["metrics"]
    top = (m[(m.scheme == "lolo") & (~m.weighted)]
           .sort_values(metric, ascending=(metric == "rmse")).head(n_fit_plots))
    for rank, (view, feature, k) in enumerate(zip(top.view, top.feature, top.n_pcs), start=1):
        name = f"{view}_{feature}{_pcs_suffix(k)}"
        paths.append(plot_fit(d, view, feature, plot_dir / f"top{rank}_fit_{name}.png",
                              n_pcs=k))
        if simplify:
            paths.append(plot_fit(d, view, feature,
                                  plot_dir / f"simple_top{rank}_fit_{name}.png",
                                  simple=True, n_pcs=k))
    paths.append(plot_gpc_by_lot(d["gpc"], d["gpc_lot"], plot_dir / "gpc_pc1_by_lot.png"))
    return paths


# --------------------------------------------------------------------------
# Synthetic smoke test
# --------------------------------------------------------------------------
def _fit_line(x, y, w=None):
    w = np.ones_like(x) if w is None else w
    slope, intercept = np.polyfit(x, y, 1, w=np.sqrt(w))
    return slope, intercept


def _demo(out_dir: Path) -> list[Path]:
    """Write fake CSVs with the real schemas into ``out_dir`` and plot them."""
    rng = np.random.default_rng(1)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    lot_mu = dict(zip(LOT_ORDER, np.linspace(-2.5, 2.8, 7) + rng.normal(0, .2, 7)))
    gpc = pd.DataFrame([dict(sample_id=f"{lot}-G{k}", lot=lot,
                             gpc_pc1=lot_mu[lot] + rng.normal(0, 0.35))
                        for lot in LOT_ORDER for k in range(3)])
    gpc_lot = gpc.groupby("lot").gpc_pc1.agg(["mean", "std", "size"]).reset_index()
    gpc_lot.columns = ["lot", "gpc_pc1_mean", "gpc_pc1_sd", "n_aliquots"]
    ymean = gpc_lot.set_index("lot").gpc_pc1_mean
    sd_lots = ymean.std(ddof=1)

    # noise level per model: one good, one so-so, one hopeless (r2_cv < -1)
    models = {("amplitude", "tan_delta"): 0.3, ("amplitude", "complex_modulus"): 1.2,
              ("frequency", "complex_viscosity"): 0.6, ("frequency", "storage_loss"): 6.0}
    n_runs = dict(zip(LOT_ORDER, [2, 5, 3, 8, 4, 2, 6]))
    preds, mets, pstb = [], [], []
    for (view, feat), noise in models.items():
        runs = pd.DataFrame([dict(sample_id=f"{lot}-R{k}", lot=lot,
                                  gpc_pc1_true=ymean[lot])
                             for lot in LOT_ORDER for k in range(n_runs[lot])])
        sign = -1 if feat == "complex_modulus" else 1
        runs["rheo_pc1"] = sign * runs.gpc_pc1_true * 1.5 + rng.normal(0, noise, len(runs))
        if noise > 3:  # hopeless: one high-leverage lot sits far off the trend,
            # so leaving that lot out produces a wildly wrong prediction (r2_cv < -1)
            runs["rheo_pc1"] = 1.5 * runs.gpc_pc1_true + rng.normal(0, 0.8, len(runs))
            runs.loc[runs.lot == "PS01", "rheo_pc1"] += 14
        x, y = runs.rheo_pc1.to_numpy(), runs.gpc_pc1_true.to_numpy()
        lots = runs.lot.to_numpy()
        for weighted in (False, True):
            w = (1.0 / runs.lot.map(runs.lot.value_counts())).to_numpy() if weighted else None
            s, b = _fit_line(x, y, w)
            for scheme in ("full", "loo", "lolo"):
                yp = np.empty_like(y)
                for i in range(len(y)):
                    if scheme == "full":
                        yp[i] = b + s * x[i]
                        continue
                    keep = (np.arange(len(y)) != i) if scheme == "loo" else (lots != lots[i])
                    si, bi = _fit_line(x[keep], y[keep], None if w is None else w[keep])
                    yp[i] = bi + si * x[i]
                rmse = float(np.sqrt(np.mean((y - yp) ** 2)))
                r2_cv = 1 - np.sum((y - yp) ** 2) / np.sum((y - y.mean()) ** 2)
                r2 = 1 - np.sum((y - (b + s * x)) ** 2) / np.sum((y - y.mean()) ** 2)
                px = rng.normal(0, 1, 3)
                mets.append(dict(view=view, feature=feat, scheme=scheme,
                                 weighted=weighted, rmse=rmse, rel_rmse=rmse / sd_lots,
                                 r2_cv=r2_cv, r2_full=r2, slope=s, intercept=b,
                                 pstb_pred=b + s * px.mean(), n_runs=len(y), n_lots=7))
                preds.append(runs.assign(view=view, feature=feat, scheme=scheme,
                                         weighted=weighted, gpc_pc1_pred=yp))
        pstb += [dict(view=view, feature=feat, sample_id=f"PSTB-R{k}",
                      rheo_pc1=rng.normal(0.5, 1)) for k in range(3)]

    gpc.to_csv(out_dir / "gpc_scores.csv", index=False)
    gpc_lot.to_csv(out_dir / "gpc_lot_scores.csv", index=False)
    pred = pd.concat(preds)[["view", "feature", "scheme", "weighted", "sample_id",
                             "lot", "rheo_pc1", "gpc_pc1_true", "gpc_pc1_pred"]]
    pred.to_csv(out_dir / "predictions.csv", index=False)
    pd.DataFrame(mets).to_csv(out_dir / "metrics.csv", index=False)
    pd.DataFrame(pstb).to_csv(out_dir / "pstb_rheo_pc1.csv", index=False)
    return make_plots(out_dir)


if __name__ == "__main__":
    import sys

    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("runs") / "plots_demo"
    for p in _demo(target):
        print(p)
