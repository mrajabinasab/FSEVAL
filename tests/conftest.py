import os
import sys

import numpy as np
import pandas as pd
import pytest

# The tests run with --import-mode=importlib, which imports test modules without putting this folder on sys.path.
# On Windows and macOS, timer() starts each timed call in a new process (spawn) that gets its method by
# importing the method's module by name (e.g. test_timer); spawned processes inherit sys.path, so with this
# folder on it they find the test modules as the parent does (on Linux, fork needs no import at all).
TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)


def make_data(n=60, d=20, k=3, seed=0):
    """Gaussian data; the first four features shift with the class."""
    rng = np.random.default_rng(seed)
    y = np.repeat(np.arange(k), n // k)
    X = rng.normal(size=(n, d))
    X[:, :4] += y[:, None]
    return X, y


@pytest.fixture
def toy():
    """(X, y) of the 'toy' dataset: 60 samples, 20 features, 3 classes."""
    return make_data()


@pytest.fixture
def data_dir(tmp_path):
    """Folder with two small CSV datasets, 'toy' (60x20) and 'toy2' (45x12)."""
    folder = tmp_path / "datasets"
    folder.mkdir()
    for name, (n, d, seed) in {"toy": (60, 20, 0), "toy2": (45, 12, 1)}.items():
        X, y = make_data(n, d, seed=seed)
        pd.DataFrame(X).to_csv(folder / f"{name}_X.csv", index=False)
        pd.DataFrame({"y": y}).to_csv(folder / f"{name}_y.csv", index=False)
    return str(folder)


@pytest.fixture
def make_fseval(tmp_path, data_dir):
    """FSEVAL with small, fast settings; keyword arguments override them."""
    from sdufseval import FSEVAL

    def make(**kw):
        settings = dict(output_dir=str(tmp_path / "results"), data_dir=data_dir,
                        experiments=["100Percent"], eval_type=["model_agnostic"],
                        avg_steps=2, supervised_iter=1, unsupervised_iter=1, cv=2, n_jobs=2)
        settings.update(kw)
        return FSEVAL(**settings)

    return make
