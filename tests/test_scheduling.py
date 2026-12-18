import os
import re

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from sdufseval import FSEVAL
from sdufseval import eval as E
from sdufseval.loader import _shape


def variance(X):
    return np.var(X, axis=0)


def write_dataset(folder, name, n, d, seed=0):
    rng = np.random.default_rng(seed)
    pd.DataFrame(rng.normal(size=(n, d))).to_csv(os.path.join(folder, f"{name}_X.csv"), index=False)
    pd.DataFrame({"y": np.arange(n) % 2}).to_csv(os.path.join(folder, f"{name}_y.csv"), index=False)


def test_shape_is_read_without_loading(tmp_path):
    write_dataset(tmp_path, "a", 37, 11)
    assert _shape("a", str(tmp_path)) == (37, 11)
    assert _shape("missing", str(tmp_path)) is None


def test_items_run_largest_first(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    for name, (n, d) in {"small": (30, 8), "large": (60, 30), "medium": (40, 15)}.items():
        write_dataset(data, name, n, d)
    methods = [{"name": "Var", "type": "unsupervised", "func": variance},
               {"name": "Rnd", "type": "unsupervised", "stochastic": True,
                "func": lambda X: np.random.random(X.shape[1])}]
    fs = FSEVAL(output_dir=str(tmp_path / "out"), data_dir=str(data), eval_type=["model_agnostic"],
                avg_steps=3, n_jobs=1)
    fs.run(["small", "large", "medium"], methods)
    log = next(p for p in (tmp_path / "out" / "logs").iterdir() if p.name.endswith(".log")
               and not p.name.endswith("_warnings.log")).read_text(encoding="utf-8")
    order = re.search(r"Order \(largest first\): (.*)", log).group(1).split(", ")
    # cost = samples x features x repetitions; equal costs keep the list order
    assert order == ["Rnd/large", "Var/large", "Rnd/medium", "Rnd/small", "Var/medium", "Var/small"]


def test_inner_share_grows_only_at_the_end_and_fits():
    n_cores, n_outer = 128, 32
    inner = n_cores // n_outer
    shares = [FSEVAL._inner_share(n_cores, inner, n_outer, u) for u in (500, 33, 32, 16, 5, 1)]
    assert shares == [4, 4, 4, 8, 25, 128]
    for u in range(1, 40):  # the running items (at most min(n_outer, u)) never exceed the CPUs
        assert min(n_outer, u) * FSEVAL._inner_share(n_cores, inner, n_outer, u) <= n_cores


def test_result_files_are_read_back_exactly(tmp_path):
    rng = np.random.default_rng(0)
    x = rng.random(5000) * 10.0 ** rng.integers(-8, 2, 5000)
    path = tmp_path / "r.csv"
    pd.DataFrame({"Dataset": [f"d{i}" for i in range(len(x))], "0.5": x}).to_csv(path, index=False)
    back = FSEVAL._read_csv_clean(str(path))["0.5"].to_numpy()
    assert np.array_equal(back, x)  # pd.to_numeric would change about 45% of these by one ulp
    assert np.isnan(FSEVAL._to_float(pd.Series(["1.5", "oops", None]))[1:]).all()


def test_evaluation_workers_use_one_thread():
    def _threads(_):  # nested: sent to the workers by value
        import os
        from threadpoolctl import threadpool_info
        return os.environ.get("OMP_NUM_THREADS"), [p["num_threads"] for p in threadpool_info()]

    with E._one_thread_workers():
        out = Parallel(n_jobs=2)(delayed(_threads)(i) for i in range(2))
    for env, pools in out:
        assert env == "1" and all(n == 1 for n in pools)
