import json
import os

import numpy as np
import pandas as pd
import pytest
import scipy.io
import scipy.sparse

from sdufseval import FSEVAL, load_dataset

VAR = {"name": "Var", "type": "unsupervised", "func": lambda X: np.var(X, axis=0)}


@pytest.mark.parametrize("kwargs, message", [
    (dict(eval_type=["supervise"]), "unknown eval_type"),
    (dict(eval_type=[]), "unknown eval_type"),
    (dict(eval_type=["unsupervised"], metrics=["ACC"]), "not computed by eval_type"),
    (dict(eval_type=["unsupervised"], stability=["ACC"]), "not among the selected metrics"),
    (dict(experiments=["50Percent"]), "unknown experiments"),
    (dict(eval_type=["custom"]), "needs custom_metrics"),
    (dict(eval_type=["custom"], custom_metrics={"x": 1}), "must be callables"),
    (dict(cv=1), "cv must be"),
    (dict(avg_steps=0), "avg_steps must be"),
    (dict(supervised_iter=1.5), "supervised_iter must be"),
    (dict(random_state=-1), "random_state must be"),
    (dict(n_jobs=0), "n_jobs must be"),
    (dict(max_subset_gb=0), "max_subset_gb must be"),
])
def test_invalid_settings_are_rejected(tmp_path, kwargs, message):
    with pytest.raises(ValueError, match=message):
        FSEVAL(output_dir=str(tmp_path), **kwargs)


def test_defaults_are_not_shared_and_negative_n_jobs(tmp_path):
    a, b = FSEVAL(output_dir=str(tmp_path / "a")), FSEVAL(output_dir=str(tmp_path / "b"))
    a.eval_type.append("custom")
    assert "custom" not in b.eval_type and "custom" not in FSEVAL.__init__.__defaults__[7]
    cpus = os.cpu_count() or 1
    assert FSEVAL(output_dir=str(tmp_path), n_jobs=-1).n_cores == cpus
    assert FSEVAL(output_dir=str(tmp_path), n_jobs=-2).n_cores == max(1, cpus - 1)


@pytest.mark.parametrize("datasets, methods, message", [
    (["toy", "toy"], [VAR], "more than once"),
    (["toy"], [VAR, dict(VAR)], "used twice"),
    (["toy"], [dict(VAR, type="unsuper")], "type must be"),
    (["toy"], [dict(VAR, func=None)], "not callable"),
    (["toy"], [dict(VAR, params=[1])], "params must be a dict"),
    (["toy"], [{"name": "x", "func": len}], "must be a dict with"),
    ([], [VAR], "at least one"),
])
def test_invalid_run_arguments_fail_before_any_work(make_fseval, datasets, methods, message):
    fs = make_fseval()
    with pytest.raises(ValueError, match=message):
        fs.run(datasets, methods)
    assert not any(f.endswith(".csv") for f in os.listdir(fs.output_dir))


def test_interruption_while_saving_reruns_the_item(make_fseval):
    fs = make_fseval()
    fs.run(["toy"], [VAR])
    path = os.path.join(fs.output_dir, FSEVAL.MANIFEST)
    with open(path, encoding="utf-8") as fh:
        manifest = json.load(fh)
    manifest["Var"]["toy"] = FSEVAL._SAVING  # as left by a crash while writing result files
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh)
    assert fs._method_is_complete("toy", VAR, manifest, {}) == (False, "interrupted while saving")
    fs.run(["toy"], [VAR])
    assert json.load(open(path, encoding="utf-8"))["Var"]["toy"] == fs._fingerprint(VAR)


def test_loader_densifies_sparse_mat_and_reads_csv_exactly(tmp_path):
    rng = np.random.default_rng(0)
    X = rng.random((40, 6)) * 10.0 ** rng.integers(-6, 3, (40, 6))
    y = np.arange(40) % 2
    scipy.io.savemat(tmp_path / "sp.mat", {"X": scipy.sparse.csr_matrix(X), "Y": y[:, None]})
    Xs, ys = load_dataset("sp", str(tmp_path), verbose=False)
    assert isinstance(Xs, np.ndarray) and np.array_equal(Xs, X) and np.array_equal(ys, y)
    pd.DataFrame(X).to_csv(tmp_path / "c_X.csv", index=False)
    pd.DataFrame({"y": y}).to_csv(tmp_path / "c_y.csv", index=False)
    Xc, _ = load_dataset("c", str(tmp_path), verbose=False)
    assert np.array_equal(Xc, X)  # every value exactly as written
