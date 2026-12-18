import sdufseval
from sdufseval import ALL_METHODS, SUPERVISED_METHODS, UNSUPERVISED_METHODS


def test_public_names():
    for name in sdufseval.__all__:
        assert hasattr(sdufseval, name)


def test_method_lists():
    assert len(UNSUPERVISED_METHODS) == 11
    assert len(SUPERVISED_METHODS) == 10
    assert ALL_METHODS == UNSUPERVISED_METHODS + SUPERVISED_METHODS
    names = [m["name"] for m in ALL_METHODS]
    assert len(set(names)) == len(names)
    for m in ALL_METHODS:
        assert m["type"] in ("unsupervised", "supervised") and callable(m["func"])
