"""Dashboard statistics and result-file parsing (skipped without dash)."""
import os
import sys

import numpy as np
import pandas as pd
import pytest
from scipy.stats import studentized_range

pytest.importorskip("dash")
DASHBOARD = os.path.join(os.path.dirname(__file__), os.pardir, "dashboard")
if not os.path.isdir(DASHBOARD):  # the dashboard is in the repository, not in the pip package
    pytest.skip("dashboard folder not present", allow_module_level=True)
sys.path.insert(0, DASHBOARD)
import mars  # noqa: E402
import run  # noqa: E402

TAG = "LogisticRegression-6a190a5e"


@pytest.mark.parametrize("fname, expected", [
    ("Fisher_RANDOMFOREST_ACC_10Percent_SI5_CV5_RS0.csv", "Fisher|ACC@RANDOMFOREST|10Percent"),
    ("My_Method_SVM_AUC_100Percent_SI5_CV5_RS0.csv", "My_Method|AUC@SVM|100Percent"),
    ("Fisher_ACC_10Percent_SI5_CV5_RS0.csv", "Fisher|ACC@MEAN|10Percent"),  # mean of the default classifiers
    ("My_Method_Redundancy_10Percent_RS43.csv", "My_Method|Redundancy|10Percent"),  # custom metric
    ("Variance_Redundancy_Stability_100Percent_RS43.csv", "Variance|Stability_Redundancy|100Percent"),
    ("Fisher_Redundancy_10Percent_SI5_CV5_RS43.csv", None),  # custom metrics only come with the RS signature
    ("My_Method_AUC_Stability_100Percent_SI5_CV5_RS0.csv", "My_Method|Stability_AUC@MEAN|100Percent"),
    ("Fisher_CLSACC_10Percent_USI10_RS0.csv", "Fisher|CLSACC|10Percent"),
    ("Fisher_MAP_Stability_100Percent_RS0.csv", "Fisher|Stability_MAP|100Percent"),
    (f"Fisher_ACC_10Percent_SI1_CV2_RS0_{TAG}.csv", f"Fisher|ACC@{TAG}|10Percent"),
    (f"Fisher_LogisticRegression_ACC_10Percent_SI1_CV2_RS0_{TAG}.csv", f"Fisher|ACC@{TAG}|10Percent"),
    (f"Fisher_CLSACC_10Percent_USI10_RS0_{TAG}.csv", None),
    ("Fisher_AAD_10Percent_RS0.csv", None),
])
def test_parse_result_filename(fname, expected):
    parsed = run.parse_result_filename(fname)
    assert (parsed[0] if parsed else None) == expected


def test_custom_classifier_listed():
    data = {f"Fisher|ACC@{TAG}|10Percent": [], "Fisher|ACC@SVM|10Percent": []}
    options = run.classifier_options(data)
    defaults = [c for c in run.CLASSIFIER_LABELS if c in ("SVM", run.DEFAULT_CLASSIFIER)]
    assert [o["value"] for o in options] == defaults + [TAG]
    assert options[-1]["label"] == "LogisticRegression (6a190a5e)"


@pytest.mark.parametrize("k", [3, 5, 8, 11])
def test_standard_cd_is_nemenyi(k):
    rng = np.random.default_rng(k)
    X = rng.normal(size=(23, k))
    res = run.cd_analysis(X, [f"m{j}" for j in range(k)])
    q = studentized_range.ppf(1 - run.CD_ALPHA, k, np.inf) / np.sqrt(2)
    assert res["standard"]["cd"] == pytest.approx(q * np.sqrt(k * (k + 1) / (6 * 23)))


@pytest.mark.parametrize("test", ["nemenyi", "holm"])
def test_matches_mars_engine(test, tmp_path):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(15, 6)) + np.arange(6) * 0.3
    methods = [f"m{j}" for j in range(6)]
    res = run.cd_analysis(X, methods, test)
    long = pd.DataFrame([(i, m, X[i, j]) for i in range(15) for j, m in enumerate(methods)],
                        columns=["observation", "subject", "value"])
    ref = mars.run_analysis(long, str(tmp_path / "x"), standard_test=test, perms=100, path_plot=False)
    assert res["standard"]["scores"].equals(ref["standard"]["scores"])
    assert res["standard"]["gate"] == ref["standard"]["gate"]
    assert res["mars"]["scores"].equals(ref["mars"]["scores"])
    assert res["mars"]["cd"] == ref["mars"]["cd"] and res["mars"]["gamma"] == ref["mars"]["gamma"]


def test_holm_without_friedman_joins_all():
    X = np.random.default_rng(1).normal(size=(10, 5))  # no differences
    res = run.cd_analysis(X, [f"m{j}" for j in range(5)], "holm")
    assert res["standard"]["p_friedman"] >= run.CD_ALPHA and not res["standard"]["gate"]
    assert res["standard"]["p_values"] and not any(sig for *_, sig in res["standard"]["p_values"])


def test_score_table_marks_best_and_second():
    rows = [{"Method": "a", "d1": "**0.9000**", "d2": "0.1000"}, {"Method": "b", "d1": "<u>0.5000</u>", "d2": "—"}]
    table = run.score_table(rows, ["Method", "d1", "d2"]).children  # wrapper div -> table
    cells = [[td.children for td in tr.children] for tr in table.children[1].children]
    assert type(cells[0][1]).__name__ == "B" and cells[0][1].children == "0.9000"
    assert type(cells[1][1]).__name__ == "U" and cells[0][2] == "0.1000"


def test_views_follow_resource_folders(tmp_path, monkeypatch):
    rows = "Dataset,0.05,0.1\nd1,0.5,0.6\n"
    for folder, method in (("unsupervised", "Variance"), ("supervised", "Fisher"), ("", "Other")):
        path = tmp_path / folder
        path.mkdir(exist_ok=True)
        (path / f"{method}_CLSACC_100Percent_USI10_RS0.csv").write_text(rows)
    (tmp_path / "supervised" / "time_analysis_features.csv").write_text("Method,100,200\nFisher,0.1,0.2\n")
    monkeypatch.setattr(run, "RESOURCES_DIR", str(tmp_path))
    data, runtime = run.build_views()
    assert run.methods_in(data["unsupervised"]) == {"Variance"}
    assert run.methods_in(data["supervised"]) == {"Fisher"}
    assert run.methods_in(data["all"]) == {"Variance", "Fisher", "Other"}
    assert set(runtime["supervised"]["features"]) == {"Fisher"} and not runtime["unsupervised"]["features"]


def test_publication_figures_are_pdf_at_print_width():
    x = np.linspace(0.5, 10, 20)
    series = [(f"M{i}", np.sin(x + i), None) for i in range(21)]
    pdf = run.publication_curves(series, x, "Selected features (%)", "ACC")
    assert pdf[:5] == b"%PDF-"
    bars = run.publication_bars([f"M{i}" for i in range(12)], list(np.linspace(-2e-4, 3e-4, 12)), "Stability")
    assert bars[:5] == b"%PDF-"


def _views(tmp_path, monkeypatch):
    """Two-folder benchmark: Variance (unsupervised) and Fisher (supervised) on datasets d1..d4."""
    rows = "Dataset,0.05,0.1\n" + "".join(f"d{i},0.{i},0.{i + 1}\n" for i in range(1, 5))
    for folder, method in (("unsupervised", "Variance"), ("supervised", "Fisher")):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / f"{method}_CLSACC_100Percent_USI10_RS0.csv").write_text(rows)
        (tmp_path / folder / "time_analysis_features.csv").write_text(f"Method,100,200\n{method},0.1,0.2\n")
    monkeypatch.setattr(run, "RESOURCES_DIR", str(tmp_path))
    data, runtime = run.build_views()
    monkeypatch.setattr(run, "VIEW_DATA", data)
    monkeypatch.setattr(run, "VIEW_RUNTIME", runtime)
    monkeypatch.setattr(run, "VIEW_ITEMS", {v: (run.datasets_in(d), run.methods_in(d) | set(runtime[v]["features"]))
                                            for v, d in data.items()})


def test_exclusion_applies_per_view(tmp_path, monkeypatch):
    _views(tmp_path, monkeypatch)
    ex = {"datasets": ["d2", "nope"], "methods": ["Fisher"]}
    assert run.active_exclusion(ex, "all", {}) == (["d2"], ["Fisher"])
    assert run.active_exclusion(ex, "unsupervised", {}) == (["d2"], [])  # Fisher is not in this view
    assert run.exclusion_text(ex, "supervised", {}) == "Excluded: d2, Fisher"
    assert run.exclusion_text({"datasets": [], "methods": ["Fisher"]}, "unsupervised", {}) == ""
    full, keys, _ = run.get_filtered_data("CLSACC", "100Percent", ex, {}, view="all")
    assert run.methods_in({k: None for k in keys}) == {"Variance"}
    assert run.datasets_of(full, keys, ex["datasets"]) == ["d1", "d3", "d4"]
    assert list(run.get_effective_runtime_data("features", ex, {}, "all")["Method"]) == ["Variance"]


def test_exclusion_lists_keep_selection_across_views(tmp_path, monkeypatch):
    _views(tmp_path, monkeypatch)
    _, methods = run.view_items("unsupervised", {})
    opts = run.exclude_options(run.ordered_methods(methods), ["Fisher"])
    assert [o["value"] for o in opts] == ["Variance", "Fisher"]
    assert opts[-1]["label"] == "Fisher (not in this view)"
    assert run.update_exclusion(["d1"], ["Fisher"])[0] == {"datasets": ["d1"], "methods": ["Fisher"]}
    assert run.exclude_label(2)[1] == "Exclude (2)" and run.exclude_label(0)[1] == "Exclude"


def test_exclusion_recorded_in_pdf(tmp_path, monkeypatch):
    pypdf = pytest.importorskip("pypdf")
    import io
    x = np.linspace(0.5, 10, 5)
    pdf = run.publication_curves([("M", np.sin(x), None)], x, "x", "y", note="Excluded: d2, Fisher")
    assert pypdf.PdfReader(io.BytesIO(pdf)).metadata["/Subject"] == "Excluded: d2, Fisher"


def test_classifier_mean_listed_first():
    data = {"Fisher|ACC@MEAN|10Percent": [], "Fisher|ACC@SVM|10Percent": []}
    assert [o["value"] for o in run.classifier_options(data)][:2] == ["MEAN", run.DEFAULT_CLASSIFIER]
    assert run.metric_label("ACC", "MEAN") == "ACC (Mean of 5 classifiers)"


def _import(monkeypatch, files, scope):
    """Imports CSV texts {filename: text} through the upload callback; returns the session state."""
    import base64
    contents = ["data:text/csv;base64," + base64.b64encode(t.encode()).decode() for t in files.values()]
    state = run.new_session_state()
    state, cleared = run.store_uploaded_data(contents, list(files), state, scope)
    assert cleared is None  # upload emptied, so the same files can be imported again
    return state


def test_import_group_decides_views(tmp_path, monkeypatch):
    _views(tmp_path, monkeypatch)
    rows = "Dataset,0.05,0.1\nd1,0.9,0.9\nd9,0.8,0.8\n"
    state = _import(monkeypatch, {"Mine_CLSACC_100Percent_USI10_RS0.csv": rows,
                                  "time_analysis_features.csv": "Method,100,200\nMine,0.3,0.4\n"}, "supervised")
    methods = lambda view: run.methods_in(run.view_data(view, state))
    assert methods("all") == {"Variance", "Fisher", "Mine"}
    assert methods("supervised") == {"Fisher", "Mine"} and methods("unsupervised") == {"Variance"}
    assert set(run.get_effective_runtime_data("features", {}, state, "unsupervised")["Method"]) == {"Variance"}
    assert set(run.get_effective_runtime_data("features", {}, state, "supervised")["Method"]) == {"Fisher", "Mine"}
    assert "d9" in run.view_items("supervised", state)[0] and "d9" not in run.view_items("unsupervised", state)[0]


def test_import_both_groups_is_default(tmp_path, monkeypatch):
    _views(tmp_path, monkeypatch)
    state = _import(monkeypatch, {"Mine_CLSACC_100Percent_USI10_RS0.csv": "Dataset,0.05,0.1\nd1,0.9,0.9\n"}, None)
    assert all("Mine" in run.methods_in(run.view_data(v, state)) for v in ("all", "unsupervised", "supervised"))


def test_cd_diagram_widens_for_wide_fonts(monkeypatch):
    """Servers without Times New Roman or Liberation Serif fall back to the wider DejaVu Serif: the diagram widens
    instead of failing."""
    import matplotlib.pyplot as plt
    monkeypatch.setattr(mars, "SERIF", ["DejaVu Serif"])
    names = ["RandomForest", "HSICLasso", "MutualInfo", "Correlation", "Laplacian", "LassoNet"] * 2
    scores = pd.Series(np.linspace(40.5, 2.25, 12), index=[f"{n}{i}" for i, n in enumerate(names)])
    with pytest.raises(ValueError, match="too narrow"):
        mars.UnifiedPlotter.graph_ranks(scores.values, scores.index, cd=3.0, title="MARS", name="ACC")
    plt.close("all")
    fig = run.graph_ranks_fitted(scores, cd=3.0, title="MARS", name="ACC")
    assert mars.STYLE.width < fig.get_size_inches()[0] <= run.CD_MAX_WIDTH
    plt.close(fig)


def test_menus_follow_the_data(tmp_path, monkeypatch):
    _views(tmp_path, monkeypatch)  # CLSACC on 5% to 100% only
    metrics, metric, ranges, rng = run.update_metric_range("all", {}, "ACC", "10Percent")
    assert (metric, rng) == ("CLSACC", "100Percent")
    disabled = {o["value"] for o in metrics if o["disabled"]}
    assert disabled == {"NMI", "ACC", "AUC", "MAP"}
    assert [o["value"] for o in ranges if o["disabled"]] == ["10Percent"]
    (tmp_path / "unsupervised" / "Variance_Redundancy_100Percent_RS0.csv").write_text("Dataset,0.05,0.1\nd1,0.5,0.5\n")
    data, runtime = run.build_views()
    monkeypatch.setattr(run, "VIEW_DATA", data)
    metrics, *_ = run.update_metric_range("unsupervised", {}, "CLSACC", "100Percent")
    assert [o["value"] for o in metrics][-1] == "Redundancy"  # custom metrics after the built-in ones


def test_statistics_use_datasets_every_method_has():
    cols = run.PERCENTAGE_RANGES["100Percent"]["cols"][:2]
    rec = lambda names, k: [dict(Dataset=d, **{c: (0.1 * i + j) * (1 + k * (i % 2 - 0.5)) for j, c in enumerate(cols)})
                            for i, d in enumerate(names)]
    full = {"A|CLSACC|100Percent": rec(["d1", "d2", "d3", "d4", "d5"], 0.1),
            "B|CLSACC|100Percent": rec(["d1", "d2", "d3", "d4"], 0.2) + [{"Dataset": "d5", cols[0]: "n/a", cols[1]: None}],
            "C|CLSACC|100Percent": rec([" d1", "d2 ", "d3", "d4", "d5"], -0.3)}
    X, methods, datasets = run.performance_matrix(full, list(full), "100Percent", ["d4"])
    assert methods == ["A", "B", "C"] and datasets == ["d1", "d2", "d3"] and X.shape == (3, 3)
    cd = run.render_cd(full, list(full), "CLSACC", "100Percent", ["d4"], "CLSACC", dpi=50, theme="light")
    assert cd["standard"] and "N = 3 of 4 datasets" in cd["notes"][0]
    few = run.render_cd(full, list(full), "CLSACC", "100Percent", ["d3", "d4"], "CLSACC", dpi=50)
    assert few["standard"] is None and "2 of 3 are shared" in few["notes"][0]


def test_figures_grow_with_their_content():
    short, long_ = ["A", "B"], [f"AVeryLongMethodName{i:02d}" for i in range(60)]
    assert run.legend_rows(short, run.FULL_WIDTH_PX) == 1
    assert run.legend_rows(long_, run.HALF_WIDTH_PX) > run.legend_rows(long_, run.FULL_WIDTH_PX) > 1
    fig_small, fig_big = run.go.Figure(), run.go.Figure()
    h_small = run.sized_legend(fig_small, short, run.LINE_PLOT_PX, run.FULL_WIDTH_PX, "light")
    h_big = run.sized_legend(fig_big, long_, run.LINE_PLOT_PX, run.FULL_WIDTH_PX, "light")
    assert h_big > h_small and fig_big.layout.meta["fit"]["plot"] == run.LINE_PLOT_PX
    assert fig_big.layout.margin.t == run.TOOLBAR_PX  # the toolbar sits above the plot area
    assert run.method_style("X", None)["plotly_dash"] in run.PLOTLY_DASHES


def test_stability_pdf_widens_for_long_names():
    import io
    pypdf = pytest.importorskip("pypdf")
    width = lambda names: float(pypdf.PdfReader(io.BytesIO(
        run.publication_bars(names, list(np.linspace(-1, 1, len(names))), "Stability"))).pages[0].mediabox.width) / 72
    assert width(["LIDFS", "Fisher", "mRMR"]) == pytest.approx(run.PUB_WIDTH_SMALL, abs=0.01)
    assert run.PUB_WIDTH_SMALL < width([f"AVeryLongSyntheticMethodName{i}" for i in range(3)]) <= run.PUB_WIDTH
