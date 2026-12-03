"""
Checks of the cross-validation and metric maths in link_functions.py, on
made-up data with known answers (no raw files).  Plain asserts, no pytest.

Run:  python tests/test_link_functions.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from link_functions import (  # noqa: E402
    cv_folds, cv_predict, fit_predict, lot_weights, metrics,
)

CHECKS: list[str] = []


def check(name):
    def wrap(fn):
        CHECKS.append(name)
        fn()
        print(f"  ok: {name}")
        return fn
    return wrap


def _synthetic(noise=0.0, seed=0):
    """7 lots, 2-5 runs each; features are a 1-D latent t times a fixed
    direction (+ noise), and y is linear in t, so PC1 recovers t exactly
    when noise = 0."""
    rng = np.random.default_rng(seed)
    counts = [5, 4, 3, 2, 5, 3, 4]
    t_lot = np.linspace(-3, 3, 7)
    lots = np.repeat([f"L{i}" for i in range(7)], counts)
    t = np.repeat(t_lot, counts)
    direction = rng.normal(size=12)
    X = np.outer(t, direction) + noise * rng.normal(size=(len(t), 12))
    y = 2.0 * t + 1.0
    return X, y, lots


@check("lot_weights: 1/n per lot, each lot sums to 1")
def _():
    lots = np.array(["a", "a", "b", "c", "c", "c"])
    w = lot_weights(lots)
    assert np.allclose(w, [0.5, 0.5, 1, 1 / 3, 1 / 3, 1 / 3])
    for lot in "abc":
        assert np.isclose(w[lots == lot].sum(), 1.0)


@check("cv_folds: loo and lolo hold out the right rows, each exactly once")
def _():
    lots = np.array(["a", "a", "b", "c", "c"])
    for scheme, n_folds in [("loo", 5), ("lolo", 3)]:
        folds = cv_folds(lots, scheme)
        assert len(folds) == n_folds
        held = np.concatenate([test for _, test in folds])
        assert sorted(held) == list(range(5))
        for train, test in folds:
            assert not set(train) & set(test)
            if scheme == "lolo":
                # a held-out lot never appears in its own training set
                assert not set(lots[train]) & set(lots[test])
    train, test = cv_folds(lots, "full")[0]
    assert list(train) == list(test) == list(range(5))


@check("fit_predict: noiseless linear data is predicted exactly (any PC1 sign)")
def _():
    X, y, _ = _synthetic()
    pred, info = fit_predict(X, y, None, X)
    assert np.allclose(pred, y)
    assert np.isclose(info["r2"], 1.0)


@check("cv_predict: noiseless data -> loo and lolo predictions exact, r2_cv = 1")
def _():
    X, y, lots = _synthetic()
    for scheme in ("loo", "lolo"):
        for weighted in (False, True):
            pred = cv_predict(X, y, lots, scheme, weighted)
            assert np.allclose(pred, y), (scheme, weighted)
            m = metrics(y, pred, np.ones(len(y)), lot_sd=1.0)
            assert np.isclose(m["r2_cv"], 1.0) and np.isclose(m["rmse"], 0.0)


@check("metrics: predicting the mean gives r2_cv = 0; known rmse")
def _():
    y = np.array([1.0, 2.0, 3.0, 6.0])
    w = np.ones(4)
    m = metrics(y, np.full(4, y.mean()), w, lot_sd=2.0)
    assert np.isclose(m["r2_cv"], 0.0)
    e = y.mean() - y
    assert np.isclose(m["rmse"], np.sqrt(np.mean(e**2)))
    assert np.isclose(m["rel_rmse"], m["rmse"] / 2.0)


@check("metrics: lot weights make each lot count equally")
def _():
    # Lot a has 3 runs with error 1; lot b has 1 run with error 3.
    y = np.array([0.0, 0.0, 0.0, 10.0])
    pred = np.array([1.0, 1.0, 1.0, 13.0])
    lots = np.array(["a", "a", "a", "b"])
    m = metrics(y, pred, lot_weights(lots), lot_sd=1.0)
    assert np.isclose(m["rmse"], np.sqrt((1 + 9) / 2))


@check("2 PCs: y needing two latent directions -> 1 PC misses, 2 PCs exact under lolo")
def _():
    # Lot positions on two independent latent axes; features mix both.  The
    # first axis has more spread so it is PC1, but y depends on both, so a
    # 1-PC model cannot be exact while the 2-PC model (plane fit) is.
    rng = np.random.default_rng(3)
    counts = [5, 4, 3, 2, 5, 3, 4]
    t1 = np.repeat(np.linspace(-3, 3, 7), counts)
    t2 = np.repeat([1.0, -1.0, 0.5, 0.0, -0.5, 1.0, -1.0], counts)
    lots = np.repeat([f"L{i}" for i in range(7)], counts)
    d1, d2 = rng.normal(size=12), rng.normal(size=12)
    X = np.outer(t1, d1) + np.outer(t2, d2)
    y = 2.0 * t1 + 5.0 * t2 - 1.0
    pred2, info = fit_predict(X, y, None, X, n_pcs=2)
    assert np.allclose(pred2, y) and info["z_train"].shape == (len(y), 2)
    assert np.isfinite(info["slope2"])
    _, info1 = fit_predict(X, y, None, X, n_pcs=1)
    assert info1["r2"] < 0.99 and np.isnan(info1["slope2"])
    for weighted in (False, True):
        pred = cv_predict(X, y, lots, "lolo", weighted, n_pcs=2)
        assert np.allclose(pred, y), weighted


@check("LDA in the link: lots separated along a low-variance direction are predicted")
def _():
    # Lots differ along feature 0 only (small); features 1-5 carry big
    # within-lot noise.  PCA(1) follows the noise and predicts poorly; LDA(1) follows the
    # lot separation, also in leave-one-lot-out where the held-out lot is a
    # class LDA never saw.
    rng = np.random.default_rng(5)
    counts = [5, 4, 3, 4, 5, 3, 4]
    t = np.repeat(np.linspace(-3, 3, 7), counts)
    lots = np.repeat([f"L{i}" for i in range(7)], counts)
    X = rng.normal(0, 0.05, size=(len(t), 8))
    X[:, 0] += t
    # Within-lot nuisance shared by features 1-5 (correlated, like adjacent
    # points of one curve), so it dominates PCA even after standard scaling.
    X[:, 1:6] += rng.normal(0, 5, len(t))[:, None]
    y = 2.0 * t + 1.0
    m = {}
    for method in ("pca", "lda"):
        pred = cv_predict(X, y, lots, "lolo", False, 1, method)
        m[method] = metrics(y, pred, np.ones(len(y)), lot_sd=1.0)["r2_cv"]
    assert m["lda"] > 0.95 and m["pca"] < 0.5, m


print(f"\n{len(CHECKS)} checks passed")
