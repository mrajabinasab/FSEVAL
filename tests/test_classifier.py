import glob
import json
import os

from sklearn.linear_model import LogisticRegression

from sdufseval import algs

FISHER = {"name": "Fisher", "type": "supervised", "func": algs.fisher_score}


def _acc_files(fs):
    files = glob.glob(os.path.join(fs.output_dir, "Fisher_ACC_100Percent_*.csv"))
    return sorted(os.path.basename(f) for f in files)


def test_custom_classifier_kept_apart(make_fseval, capsys):
    fs = make_fseval(eval_type=["supervised"])
    fs.run(["toy"], [FISHER])
    default = _acc_files(fs)
    assert len(default) == 1
    capsys.readouterr()

    fs.run(["toy"], [FISHER], classifier=LogisticRegression(max_iter=200))
    out = capsys.readouterr().out
    assert "Nothing left to do" not in out  # not mistaken for the default results
    files = _acc_files(fs)
    assert len(files) == 2 and "LogisticRegression-" in "".join(files)

    fs.run(["toy"], [FISHER], classifier=LogisticRegression(max_iter=200, C=0.5))
    assert len(_acc_files(fs)) == 3  # other parameters, other results

    fs.run(["toy"], [FISHER])
    assert "Nothing left to do" in capsys.readouterr().out  # default results still complete
    with open(os.path.join(fs.output_dir, ".fseval_manifest.json"), encoding="utf-8") as f:
        keys = set(json.load(f))
    assert "Fisher" in keys and sum(k.startswith("Fisher@LogisticRegression-") for k in keys) == 2


def test_classifier_does_not_affect_unsupervised_fingerprint(make_fseval):
    fs = make_fseval(eval_type=["model_agnostic"])
    fs._set_classifier(None)
    before = fs._fingerprint(FISHER)
    fs._set_classifier(LogisticRegression())
    assert fs._fingerprint(FISHER) == before


def test_classifier_stability_files(make_fseval):
    fs = make_fseval(eval_type=["supervised"], save_classifier_results=True)
    fs.run(["toy"], [FISHER])
    names = {os.path.basename(f) for f in glob.glob(os.path.join(fs.output_dir, "Fisher_*_Stability_*.csv"))}
    for clf in ("SVM", "KNN", "XGBOOST", "RANDOMFOREST", "DECISIONTREE"):
        for metric in ("ACC", "AUC"):
            assert f"Fisher_{clf}_{metric}_Stability_100Percent_SI1_CV2_RS0.csv" in names
