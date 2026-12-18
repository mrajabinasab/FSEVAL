import glob
import os

import numpy as np
import pandas as pd
import pytest

from sdufseval import FSEVAL, MAP, algs, load_dataset

VARIANCE = {"name": "Variance", "type": "unsupervised", "func": algs.variance}
RANDOM = {"name": "Random", "type": "unsupervised", "stochastic": True, "func": algs.random_scores}
LAPLACIAN = {"name": "Laplacian", "type": "unsupervised", "func": algs.laplacian_score, "params": {"k": 5}}


def _entries(fs):
    return sorted(glob.glob(os.path.join(fs.ranking_cache, "*", "*", "*.npz")))


def _results(fs):
    return {os.path.basename(f): pd.read_csv(f) for f in glob.glob(os.path.join(fs.output_dir, "*.csv"))}


def test_cached_scores_give_identical_results(make_fseval, tmp_path):
    fs = make_fseval()
    fs.run(["toy", "toy2"], [VARIANCE, RANDOM])
    entries, first = _entries(fs), _results(fs)
    assert len(entries) == 2 * (1 + 2)  # Variance once, Random once per seed
    fs.run(["toy", "toy2"], [VARIANCE, RANDOM], force=True)
    assert _entries(fs) == entries
    second = _results(fs)
    assert first.keys() == second.keys() and all(first[k].equals(second[k]) for k in first)
    # a fresh output folder sharing the cache gives the same values
    other = make_fseval(output_dir=str(tmp_path / "other"), ranking_cache=fs.ranking_cache)
    other.run(["toy", "toy2"], [VARIANCE, RANDOM])
    assert _entries(fs) == entries
    assert all(first[k].equals(v) for k, v in _results(other).items())


def test_key_follows_settings(make_fseval):
    fs = make_fseval()
    fs.run(["toy"], [LAPLACIAN, RANDOM])
    n = len(_entries(fs))
    make_fseval(random_state=1).run(["toy"], [LAPLACIAN, RANDOM], force=True)
    assert len(_entries(fs)) == n + 2  # Laplacian at seed 1; Random seeds 1, 2 -> only seed 2 is new
    fs.run(["toy"], [dict(LAPLACIAN, params={"k": 7})], force=True)
    assert len(_entries(fs)) == n + 3


def test_seed_is_part_of_every_key(make_fseval):
    """A method not marked stochastic that draws from the global RNG (as MutualInfo does)
    must not reuse scores computed under another random_state."""
    def drawn(X):
        return np.random.random(X.shape[1])

    method = {"name": "Drawn", "type": "unsupervised", "func": drawn}
    a, b = make_fseval(random_state=3), make_fseval(random_state=4)
    X = load_dataset("toy", a.data_dir, verbose=False)[0]
    sa = a.load_rankings("toy", method, compute=True)
    sb = b.load_rankings("toy", method, compute=True)  # same cache folder
    assert not np.array_equal(sa, sb)
    np.random.seed(4)
    assert np.array_equal(sb[0], FSEVAL.rank(np.random.random(X.shape[1]), 4))


def test_corrupted_entry_is_recomputed(make_fseval):
    fs = make_fseval()
    fs.run(["toy"], [VARIANCE])
    (entry,) = _entries(fs)
    with open(entry, "wb") as f:
        f.write(b"garbage")
    fs.run(["toy"], [VARIANCE], force=True)
    assert np.load(entry)["scores"].shape == (20,)


def test_disabled_cache(make_fseval):
    fs = make_fseval(ranking_cache=False)
    fs.run(["toy"], [VARIANCE])
    assert fs.ranking_cache is None and not os.path.exists(os.path.join(fs.output_dir, "rankings"))


def test_load_rankings(make_fseval, data_dir):
    fs = make_fseval()
    with pytest.raises(KeyError):
        fs.load_rankings("toy", RANDOM)
    fs.run(["toy"], [RANDOM])
    rankings = fs.load_rankings("toy", RANDOM)
    assert rankings.shape == (2, 20)
    assert all(sorted(r) == list(range(20)) for r in rankings)
    # the file values are those of these rankings: mean MAP over the two repetitions at 50%
    X, _ = load_dataset("toy", data_dir, verbose=False)
    k = 10
    expected = np.mean([MAP(pd.DataFrame(X), r[:k]) for r in rankings])
    (fname,) = glob.glob(os.path.join(fs.output_dir, "Random_MAP_100Percent_*.csv"))
    assert pd.read_csv(fname)["0.5"].iloc[0] == pytest.approx(expected, abs=1e-12)
    # computing on demand stores the scores
    assert fs.load_rankings("toy2", VARIANCE, compute=True).shape == (1, 12)
    assert np.array_equal(fs.load_rankings("toy2", VARIANCE), fs.load_rankings("toy2", VARIANCE, compute=True))
