import itertools

import numpy as np
import pytest
from scipy.stats import ks_2samp

from sdufseval import ALL_METHODS, SUPERVISED_METHODS, algs


@pytest.mark.parametrize("method", ALL_METHODS, ids=lambda m: m["name"])
def test_one_score_per_feature(method, toy):
    X, y = toy
    y = np.array([-1, 1, 3])[y]  # scikit-feature labels are 1..K or -1/1: no zero, negative codes, gaps
    np.random.seed(0)
    try:
        if method["type"] == "unsupervised":
            scores = method["func"](X, **method.get("params", {}))
        else:
            scores = method["func"](X, y, **method.get("params", {}))
    except ImportError as e:
        pytest.skip(str(e))
    scores = np.asarray(scores, dtype=float)
    assert scores.shape == (X.shape[1],)
    assert not np.isinf(scores).any()


def test_benchmark_parameters():
    """The method lists carry the parameter values of the FSEVAL benchmark."""
    params = {m["name"]: m.get("params", {}) for m in ALL_METHODS}
    assert params["VCSDFS"] == {"rho": 0.1, "itermax": 30}
    assert params["SCFS"] == {"alpha": 1, "beta": 1}
    assert params["SOGFS"] == params["LLSRFS"] == {"solver": "eigh"}
    assert params["MCFS"] == {}


def test_mcfs_uses_all_features_by_default(toy):
    X, y = toy
    assert np.array_equal(algs.mcfs(X, y), algs.mcfs(X, y, n_selected_features=X.shape[1]))


def _pairs(v):
    return np.mean([abs(a - b) for a, b in itertools.combinations(v, 2)])


def test_gini_distance_correlation_matches_definition():
    rng = np.random.default_rng(3)
    y = rng.integers(0, 4, 50)
    y[0] = 9  # a class with one sample contributes no pairs
    X = np.column_stack([rng.normal(size=50) + y % 2, rng.integers(0, 3, 50), np.full(50, 2.0)])
    g = algs.gini_distance_correlation(X, y)
    for j in range(2):
        x = X[:, j]
        within = sum((y == c).mean() * _pairs(x[y == c]) for c in np.unique(y) if (y == c).sum() > 1)
        assert g[j] == pytest.approx((_pairs(x) - within) / _pairs(x), abs=1e-12)
    assert np.isnan(g[2])  # constant feature


def test_kolmogorov_filter_matches_scipy():
    rng = np.random.default_rng(4)
    y = rng.integers(0, 4, 70)
    X = np.where(rng.random((70, 15)) < 0.5, rng.integers(0, 4, (70, 15)), rng.normal(size=(70, 15)) + y[:, None])
    ref = np.zeros(15)
    for a, b in itertools.combinations(np.unique(y), 2):
        ref = np.maximum(ref, [ks_2samp(X[y == a, j], X[y == b, j]).statistic for j in range(15)])
    for mb in (256, 1e-4):
        assert np.allclose(algs.kolmogorov_filter(X, y, max_block_mb=mb), ref, atol=1e-12)


@pytest.mark.parametrize("func", [algs.gini_distance_correlation, algs.kolmogorov_filter])
def test_invariant_to_class_coding(func, toy):
    X, y = toy
    recoded = (2 - y) * 10 + 7
    assert np.allclose(func(X, y), func(X, recoded), atol=1e-12)


def test_hsic_lasso_singular_step():
    """pyHSICLasso handles singular Lasso steps via np.linalg.linalg, removed in NumPy 2."""
    pytest.importorskip("pyHSICLasso")
    base = np.random.default_rng(0).normal(size=(30, 10))
    X = np.hstack([base] * 4)  # duplicated features make a Lasso step singular
    y = np.repeat([1, 2, 3], 10)
    np.random.seed(0)
    scores = algs.hsic_lasso(X, y)
    assert scores.shape == (40,) and (scores > 0).any()


@pytest.mark.parametrize("name", [m["name"] for m in SUPERVISED_METHODS])
def test_supervised_scores_do_not_depend_on_class_codes(name, toy):
    X, y = toy
    method = next(m for m in SUPERVISED_METHODS if m["name"] == name)
    scores = {}
    for codes in ([0, 1, 2], [-1, 1, 3]):
        np.random.seed(0)
        try:
            scores[tuple(codes)] = np.asarray(method["func"](X, np.array(codes)[y], **method.get("params", {})), dtype=float)
        except ImportError as e:
            pytest.skip(str(e))
    a, b = scores.values()
    assert np.allclose(a, b, equal_nan=True)


def test_hsic_lasso_when_all_features_enter():
    """pyHSICLasso fails with an empty argmax when every feature enters its Lasso path."""
    pytest.importorskip("pyHSICLasso")
    from sklearn.datasets import make_classification
    X, y = make_classification(n_samples=400, n_features=6, n_informative=6, n_redundant=0,
                               n_classes=3, n_clusters_per_class=1, random_state=0)
    np.random.seed(0)
    scores = algs.hsic_lasso(X, y)
    assert scores.shape == (6,) and (scores > 0).sum() >= 5
