import glob
import os
import warnings

import numpy as np


def noisy_variance(X):
    warnings.warn("noisy method", RuntimeWarning)
    return np.var(X, axis=0)


NOISY = {"name": "Noisy", "type": "unsupervised", "func": noisy_variance}


def warnings_log(fs, kind):
    """Text of the only warnings log of `kind` sessions in fs.output_dir/logs."""
    paths = glob.glob(os.path.join(fs.output_dir, "logs", f"{kind}_*_warnings.log"))
    assert len(paths) == 1, paths
    return open(paths[0], encoding="utf-8").read()


def test_warnings_go_to_log_not_console(make_fseval, capfd):
    shown = warnings.showwarning
    fs = make_fseval(eval_type=["unsupervised", "model_agnostic"], n_jobs=2)
    fs.run(["toy", "toy2"], [NOISY])
    out, err = capfd.readouterr()
    assert "noisy method" not in out + err
    assert "distinct, see" in out and "_warnings.log" in out
    log = warnings_log(fs, "run")
    assert log.count("noisy method") == 1
    assert "RuntimeWarning" in log and "Noisy on toy," in log and "Noisy on toy2" in log
    assert not glob.glob(os.path.join(fs.output_dir, "logs", ".*.raw"))
    assert warnings.showwarning is shown  # the caller's warning settings are restored


def test_timer_warnings_go_to_log(make_fseval, capfd):
    fs = make_fseval()
    fs.timer([NOISY], vary_param="features", sizes=(30, 40), fixed=20, time_limit=30)
    out, err = capfd.readouterr()
    assert "noisy method" not in out + err
    assert "(timer)" in warnings_log(fs, "timer")


def varying(X):
    warnings.warn(f"stopped after {np.random.randint(1000)} iterations, alpha={np.random.rand():.3e}",
                  RuntimeWarning)
    return np.var(X, axis=0)


def test_messages_differing_in_numbers_are_one_warning(make_fseval):
    fs = make_fseval(eval_type=["unsupervised"], avg_steps=5)
    fs.run(["toy", "toy2"], [{"name": "Vary", "type": "unsupervised", "stochastic": True, "func": varying}])
    log = warnings_log(fs, "run")
    assert log.count("stopped after") == 1 and "more with other numbers" in log
