import numpy as np

from sdufseval import FSEVAL


def test_without_ties_equals_descending_sort():
    scores = np.random.default_rng(0).normal(size=50)
    assert np.array_equal(FSEVAL.rank(scores, 0), np.argsort(scores)[::-1])


def test_nan_last_and_ties_seeded():
    scores = np.array([1.0, np.nan, 3.0, 1.0, 1.0, np.nan, 1.0, 2.0])
    r0 = FSEVAL.rank(scores, 0)
    assert list(r0[:2]) == [2, 7]
    assert set(r0[2:6]) == {0, 3, 4, 6} and set(r0[6:]) == {1, 5}
    assert np.array_equal(r0, FSEVAL.rank(scores, 0))
    orders = {tuple(FSEVAL.rank(scores, s)[2:6]) for s in range(20)}
    assert len(orders) > 1  # ties are not ordered by column index
