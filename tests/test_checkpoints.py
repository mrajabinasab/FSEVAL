import glob
import json
import os

import numpy as np
import pandas as pd

from sdufseval import FSEVAL

SEED = 43


def write_data(folder):
    os.makedirs(folder, exist_ok=True)
    rng = np.random.default_rng(1)
    for name, (n, d) in {"a": (36, 8), "b": (30, 6)}.items():
        y = np.arange(n) % 3
        X = rng.normal(size=(n, d)) + y[:, None] * (rng.random(d) < 0.3)
        pd.DataFrame(X).to_csv(os.path.join(folder, f"{name}_X.csv"), index=False)
        pd.DataFrame({"y": y}).to_csv(os.path.join(folder, f"{name}_y.csv"), index=False)


def noisy_metric(X, X_subset, y):  # draws from the global RNG on purpose
    return float(X_subset.mean() + np.random.random())


def make(out, data, **kw):
    settings = dict(output_dir=out, data_dir=data, avg_steps=4, supervised_iter=1, unsupervised_iter=1,
                    cv=2, random_state=SEED, n_jobs=1, save_classifier_results=True,
                    eval_type=["unsupervised", "supervised", "model_agnostic", "custom"],
                    custom_metrics={"NOISY": noisy_metric})
    settings.update(kw)
    return FSEVAL(**settings)


def stochastic(fail_at=None):
    """Random scores; raises at repetition `fail_at` (1-based) while state["fail"] is set."""
    state = {"fail": fail_at is not None}

    def scores(X):
        if state["fail"] and int(np.random.get_state()[1][0]) == SEED + fail_at - 1:
            raise RuntimeError("interrupted")
        return np.random.random(X.shape[1])

    return {"name": "Rnd", "type": "unsupervised", "func": scores, "stochastic": True}, state


def latest_log(out):
    """Text of the most recent run log (sessions in one second do not sort by name)."""
    logs = [p for p in glob.glob(os.path.join(out, "logs", "run_*.log")) if not p.endswith("_warnings.log")]
    return open(max(logs, key=os.path.getmtime), encoding="utf-8").read()


def result_files(out):
    return {os.path.basename(p): open(p, "rb").read() for p in glob.glob(os.path.join(out, "*.csv"))}


def test_resumed_items_give_identical_results(tmp_path):
    data = str(tmp_path / "data")
    write_data(data)
    ref_method, _ = stochastic()
    make(str(tmp_path / "ref"), data).run(["a"], [ref_method])

    out = str(tmp_path / "out")
    method, state = stochastic(fail_at=3)
    make(out, data).run(["a"], [method])  # stops in repetition 3
    kept = sorted(glob.glob(os.path.join(out, "partial", "*.json")))
    assert len(kept) == 1 and not glob.glob(os.path.join(out, "partial", "*.tmp"))
    assert all(json.load(open(p, encoding="utf-8"))["done"] == 2 for p in kept)
    assert not glob.glob(os.path.join(out, "Rnd_*.csv"))  # results are written only when complete

    state["fail"] = False
    make(out, data).run(["a"], [method])
    log = latest_log(out)
    assert log.count("resumed at repetition 3/4 from checkpoint") == 1
    assert not os.listdir(os.path.join(out, "partial"))  # deleted once saved
    ref, got = result_files(str(tmp_path / "ref")), result_files(out)
    assert set(got) == set(ref) and len(ref) > 20
    assert all(got[f] == ref[f] for f in ref)  # byte-identical, stability files included


def test_foreign_checkpoint_is_ignored_and_force_starts_over(tmp_path):
    data = str(tmp_path / "data")
    write_data(data)
    out = str(tmp_path / "out")
    fast = dict(eval_type=["model_agnostic", "custom"])
    method, state = stochastic(fail_at=2)
    make(out, data, **fast).run(["a"], [method])
    (path,) = glob.glob(os.path.join(out, "partial", "*.json"))

    state["fail"] = False
    changed = dict(method, params={})  # same code, other settings: other item fingerprint
    make(out, data, unsupervised_iter=2, **fast).run(["a"], [changed])
    log = latest_log(out)
    assert "checkpoint of other settings, data or code ignored" in log
    assert not os.path.exists(path)

    state["fail"] = True
    make(out, data, **fast).run(["a"], [method], force=True)  # stops at repetition 2 again
    state["fail"] = False
    make(out, data, **fast).run(["a"], [method], force=True)
    log = latest_log(out)
    assert "resumed" not in log  # force removed the checkpoint first


def test_deterministic_items_have_no_checkpoint(tmp_path):
    data = str(tmp_path / "data")
    write_data(data)
    out = str(tmp_path / "out")
    make(out, data, eval_type=["model_agnostic"]).run(
        ["a"], [{"name": "Var", "type": "unsupervised", "func": lambda X: np.var(X, axis=0)}])
    assert not os.path.exists(os.path.join(out, "partial"))
