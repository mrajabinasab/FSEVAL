import json
import os
import time

import numpy as np
import pandas as pd
import pytest

import sdufseval.fseval as F

def fast_var(X):
    return np.var(X, axis=0)


def sup_corr(X, y):
    return np.abs(np.corrcoef(X.T, y)[-1, :-1])


# Module-level functions: on Windows and macOS, timer() starts calls with spawn and pickles them.
FAST = {"name": "Fast", "type": "unsupervised", "func": fast_var}
SUP = {"name": "Sup", "type": "supervised", "func": sup_corr}


def slow(X):
    time.sleep(5)
    return np.var(X, axis=0)


def broken(X):
    raise MemoryError("too big")


def table(fs, exp):
    t = pd.read_csv(os.path.join(fs.output_dir, f"time_analysis_{exp}.csv"), index_col="Method")
    t.columns = [int(c) for c in t.columns]
    return t


def test_tables_and_exponents(make_fseval):
    fs = make_fseval()
    fs.timer([FAST, SUP], sizes=(20, 40, 80, 160), fixed=30, time_limit=60)
    for exp in ("features", "instances"):
        t = table(fs, exp)
        assert list(t.columns) == [20, 40, 80, 160] and list(t.index) == ["Fast", "Sup"]
        assert (t.to_numpy() > 0).all()
    e = pd.read_csv(os.path.join(fs.output_dir, "time_analysis_exponents.csv"), index_col="Method")
    assert e.loc[["Fast", "Sup"], ["features", "instances"]].notna().all().all()


def test_time_limit_stops_a_call_and_larger_sizes(make_fseval):
    fs = make_fseval()
    t0 = time.time()
    fs.timer([{"name": "Slow", "type": "unsupervised", "func": slow}, FAST],
             vary_param="features", sizes=(20, 40, 80), fixed=30, time_limit=1)
    if F._process_context().get_start_method() == "fork":  # spawned processes start slower
        assert time.time() - t0 < 20  # the 5 s call was stopped, larger sizes skipped
    t = table(fs, "features")
    assert (t.loc["Slow"] == -1).all() and (t.loc["Fast"] > 0).all()


def test_failure_is_nan_and_stops(make_fseval, capsys):
    fs = make_fseval()
    fs.timer([{"name": "Broken", "type": "unsupervised", "func": broken}],
             vary_param="instances", sizes=(20, 40), fixed=10, time_limit=30)
    assert table(fs, "instances").loc["Broken"].isna().all()
    assert "MemoryError: too big" in capsys.readouterr().out


def test_resume_skips_done_cells(make_fseval, monkeypatch):
    fs = make_fseval()
    fs.timer([FAST], vary_param="features", sizes=(20, 40), fixed=10, time_limit=30)
    calls = []
    real = F._start_call
    monkeypatch.setattr(F, "_start_call", lambda *a, **k: calls.append(a[2:4]) or real(*a, **k))
    fs.timer([FAST, SUP], vary_param="features", sizes=(20, 40), fixed=10, time_limit=30)
    assert calls == [(10, 20), (10, 40)]  # only the new method ran
    with pytest.raises(ValueError):
        fs.timer([FAST], vary_param="features", sizes=(20, 80), fixed=10, time_limit=30)


@pytest.mark.skipif(not hasattr(os, "sched_getaffinity"), reason="Linux only")
def test_threads_are_limited(make_fseval, tmp_path):
    probe = tmp_path / "probe.json"

    def report(X):
        from threadpoolctl import threadpool_info
        probe.write_text(json.dumps({"cpus": len(os.sched_getaffinity(0)),
                                     "pools": [p["num_threads"] for p in threadpool_info()],
                                     "omp": os.environ.get("OMP_NUM_THREADS")}))
        return np.var(X, axis=0)

    fs = make_fseval()
    fs.timer([{"name": "Probe", "type": "unsupervised", "func": report}],
             vary_param="features", sizes=(20,), fixed=10, threads=1, time_limit=30)
    seen = json.loads(probe.read_text())
    assert seen["cpus"] == 1 and set(seen["pools"]) <= {1} and seen["omp"] == "1"


def nap(X):
    time.sleep(1.5)
    return np.var(X, axis=0)


@pytest.mark.skipif(not hasattr(os, "sched_getaffinity"), reason="CPU pinning is Linux only")
def test_series_run_concurrently_when_cpus_allow(make_fseval):
    slots = F._cpu_slots(2, 1)
    if len(slots) < 2:
        pytest.skip("needs two physical cores")
    assert all(len(s) == 1 for s in slots) and len({c for s in slots for c in s}) == len(slots)
    fs = make_fseval(n_jobs=2)
    t0 = time.time()
    fs.timer([{"name": "A", "type": "unsupervised", "func": nap},
              {"name": "B", "type": "unsupervised", "func": nap}],
             vary_param="features", sizes=(10,), fixed=10, repeats=1, time_limit=30)
    elapsed = time.time() - t0
    # each call sleeps 1.5 s twice (warm-up + timed); run one after another this takes > 6 s
    assert elapsed < 5.5
    assert (table(fs, "features") > 1.4).all().all()


def test_start_method_per_platform():
    expected = "fork" if F.sys.platform.startswith("linux") else "spawn"
    assert F._process_context().get_start_method() == expected


def test_unimportable_methods_are_rejected_before_spawning():
    F._check_spawnable([FAST, SUP])  # module-level functions pickle
    with pytest.raises(ValueError, match="Lam"):
        F._check_spawnable([FAST, {"name": "Lam", "type": "unsupervised", "func": lambda X: X}])
