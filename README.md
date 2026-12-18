[![tests](https://github.com/mrajabinasab/FSEVAL/actions/workflows/tests.yml/badge.svg)](https://github.com/mrajabinasab/FSEVAL/actions/workflows/tests.yml)
<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="logo/fseval-lockup-white.svg">
    <source media="(prefers-color-scheme: light)" srcset="logo/fseval-lockup.svg">
    <img alt="FSEVAL, University of Southern Denmark" src="https://raw.githubusercontent.com/mrajabinasab/FSEVAL/main/logo/fseval-lockup.png" width="440">
  </picture>
</p>

# FSEVAL: Feature Selection Evaluation Suite

**FSEVAL** is a Python library for **benchmarking feature selection and feature ranking methods** across multiple datasets with **supervised**, **unsupervised**, **model-agnostic** and **custom** evaluation protocols.

It helps researchers and practitioners answer the question:

> "Which feature selection method actually works best for my type of data and task?"

FSEVAL automates:

- Evaluation at a grid of feature subset sizes, built from each method's feature ranking
- Averaging over repetitions for stochastic methods and over random seeds for classifiers and clustering
- Stability analysis of the resulting performance curves
- Parallel execution over (dataset, method) pairs, with crash-safe, resumable result files
- Scalability (runtime) analysis

## 🆕 What's New in 1.4.0

- **21 built-in methods** in `sdufseval.algs`: 11 unsupervised (Variance, Correlation, Laplacian, Random, VCSDFS, LIDFS, SCFS, MCFS, BLUFS, LLSRFS, SOGFS) and 10 supervised (Fisher, MutualInfo, RandomForest, ReliefF, mRMR, STG, LassoNet, HSIC Lasso, GiniDC, KFilter), as ready-to-use lists `UNSUPERVISED_METHODS`, `SUPERVISED_METHODS`, `ALL_METHODS` and `RUNTIME_METHODS`. Packages needed only by some methods install with `pip install "sdufseval[algs]"` (see [Built-in Methods](https://github.com/mrajabinasab/FSEVAL#-built-in-methods)).
- **MAP (Mean Angular Preservation)** replaces AAD as the model-agnostic metric.
- **Seeded tie-breaking**: tied and NaN scores are ordered by a random permutation seeded per repetition instead of by column order. Results of 1.3.0 are recomputed automatically on the next run.
- **Ranking cache**: feature scores are cached and reused across runs and output folders; `load_rankings()` returns the rankings exactly as `run()` uses them (see [Ranking Cache](https://github.com/mrajabinasab/FSEVAL#-ranking-cache)).
- **Faster, bounded scheduling**: the largest (dataset, method) pairs start first, pairs still running at the end take over the CPUs freed by finished ones, and the number of threads stays within `n_jobs` (see [Scheduling](https://github.com/mrajabinasab/FSEVAL#-scheduling)).
- **Checkpoints for stochastic methods**: an interrupted pair continues with its next repetition, with results identical to an uninterrupted run.
- **Rebuilt runtime analysis**: `timer()` runs every call in its own process with one thread, a hard time limit, an untimed warm-up and the median of repeats; independent series run concurrently, the analysis resumes after interruptions, and `time_analysis_exponents.csv` holds each method's empirical complexity exponent.
- **Session logs for reproducibility**: every `run()` and `timer()` call writes a log named by its start time and a hash of the settings that determine the results, with the full settings and the environment in its header; warnings of all processes go to a matching warnings log instead of the console (see [Logs](https://github.com/mrajabinasab/FSEVAL#-logs)).
- **New progress bar** in the colours of the FSEVAL logo, with plain-text and ASCII fallbacks for log files and limited consoles.
- **Custom classifiers** are recorded in the result file names and settings; `save_classifier_results=True` also writes per-classifier stability files.
- **Input checks**: invalid settings and method definitions raise a clear error before any work starts; `n_jobs` accepts negative values as in joblib.
- **Exact data**: CSV files are read back exactly as written, sparse `.mat` files are supported.
- **Windows and macOS**: tested on Linux, Windows and macOS with Python 3.11 to 3.13.
- **Redesigned dashboard** with views for unsupervised and supervised methods, a dark theme, Nemenyi, Wilcoxon-Holm and MARS critical difference diagrams and print-ready PDF exports. The dashboard is available in the [GitHub repository](https://github.com/mrajabinasab/FSEVAL) and is not part of the pip package (see [Dashboard](https://github.com/mrajabinasab/FSEVAL#dashboard)).

## 🕘 Changes in 1.3.0

- **Parallel execution** over (dataset, method) pairs and over feature subsets (`n_jobs`), with a progress bar.
- **Resumable runs**: completed (dataset, method) pairs are skipped; a manifest detects when settings changed and reruns only those pairs. Use `force=True` to rerun everything.
- **Crash safety**: a failing pair is reported with its reason and does not abort the run; all writes are atomic.
- **Cleaner console output**: aligned per-item report lines and an undisturbed progress bar; when output is redirected to a log file, the bar is updated every 30 seconds instead of twice per second.
- **Tidy result files**: rows follow the order of the dataset list, columns follow the percentage grid. `refine()` normalises existing result folders, including files from older versions.
- **New options**: `data_dir`, `random_state`, `n_jobs`, `stability`, `save_classifier_results`, `max_subset_gb`, and per-method `params`.
- **Memory-bounded evaluation**: feature subsets are materialised in chunks of at most `max_subset_gb`.
- **scikit-learn 1.9 compatibility**: for multiclass AUC, the SVM is wrapped in `CalibratedClassifierCV` instead of using the deprecated `SVC(probability=True)`. Multiclass SVM scores therefore differ slightly from 1.2.x; do not mix them with results produced by older versions.

## 📦 Dependencies and Requirements

- `python>=3.11`
- `numpy`, `pandas`, `scipy`, `scikit-learn`, `joblib`, `threadpoolctl`
- `xgboost` (one of the default classifiers)
- `fsdem` (stability analysis)
- `tqdm` (progress bar)
- Optional, for some built-in methods (`requirements-algs.txt`): `scikit-fuzzy` (SCFS), `skrebate` (ReliefF), `mrmr_selection` (mRMR), `torch` and `stg` (STG), `torch` and `lassonet` (LassoNet), `pyHSICLasso` (HSIC Lasso)

## 💡 Installation

```bash
pip install sdufseval
pip install "sdufseval[algs]"   # optional packages of some built-in methods
```

To run the tests from a clone of the repository: `pip install ".[test]"` and `pytest tests`.

## 🚀 Quick Example

```python
from sdufseval import FSEVAL
import numpy as np
from sklearn.neighbors import NearestNeighbors

def snn_consistency_k5(X_orig, X_sub, y):
    """
    Average proportion of shared nearest neighbors (k=5)
    between the original space and the feature-selected subspace.
    """
    k = min(5, X_orig.shape[0] - 1)

    def get_nn_indices(data, n_neighbors):
        nbrs = NearestNeighbors(n_neighbors=n_neighbors + 1).fit(data)
        _, indices = nbrs.kneighbors(data)
        return indices[:, 1:]

    nn_orig = get_nn_indices(X_orig, k)
    nn_sub = get_nn_indices(X_sub, k)
    intersections = [len(np.intersect1d(nn_orig[i], nn_sub[i])) for i in range(len(nn_orig))]
    return np.mean(intersections) / k

if __name__ == "__main__":  # required, FSEVAL uses multiprocessing

    DATASETS_TO_RUN = ['colon', 'leukemia', 'prostate_GE']

    evaluator = FSEVAL(
        output_dir="benchmark_results",
        data_dir="datasets",
        avg_steps=5,
        random_state=0,
        n_jobs=-1,
        eval_type=["supervised", "unsupervised", "model_agnostic", "custom"],
        custom_metrics={"SNN_K5": snn_consistency_k5},
    )

    methods_list = [
        {
            'name': 'Random',
            'type': 'unsupervised',
            'stochastic': True,
            'func': evaluator.random_baseline,
        },
        {
            'name': 'Variance_Baseline',
            'type': 'unsupervised',
            'stochastic': False,
            'func': lambda X: np.var(X, axis=0),
        },
    ]

    print(">>> Starting Integrated Evaluation...")
    evaluator.run(DATASETS_TO_RUN, methods_list)

    print("\n>>> Starting Scalability Analysis...")
    evaluator.timer(methods=methods_list, vary_param='both', time_limit=3600)
```

Running the script again skips every (dataset, method) pair that is already complete, so an interrupted benchmark can simply be restarted. The example calls `run()` and `timer()` in one script for brevity; for the cleanest runtime measurements, call `timer()` in a script of its own (see `timer()` in the API reference).

## 🧩 Defining Methods

Each method is a dictionary:

| Key | Required | Description |
| :--- | :--- | :--- |
| **`name`** | yes | Method name, used in the result file names. |
| **`type`** | yes | `"unsupervised"` (called as `func(X, **params)`) or `"supervised"` (called as `func(X, y, **params)`). |
| **`func`** | yes | Callable returning one score per feature; higher scores mean more important features. NaN scores are ranked last. Tied scores are ordered by a random permutation seeded like the repetition (`random_state + r`) instead of following the column order. |
| **`stochastic`** | no (False) | If True, the method is run `avg_steps` times with seeds `random_state + r` and the results are averaged. |
| **`params`** | no ({}) | Extra keyword arguments passed to `func`. |

For each subset size `p`, the top `k = ceil(p * n_features)` features of the ranking are evaluated (at least 1, at most `n_features`).

## 🧰 Built-in Methods

`sdufseval.algs` contains the feature selection methods of the FSEVAL benchmark, each a function returning one score per feature (higher is better) that can be used directly as `func`. Ready-made method lists are `UNSUPERVISED_METHODS`, `SUPERVISED_METHODS` and `ALL_METHODS`, and `RUNTIME_METHODS` for `timer()`: all methods, with the authors' original SOGFS and LLSRFS code (`algs.sogfs_original`, `algs.llsrfs_original`) instead of the faster reimplementations used for the benchmark results.

```python
from sdufseval import FSEVAL, SUPERVISED_METHODS, algs

methods = SUPERVISED_METHODS + [
    {"name": "Laplacian", "type": "unsupervised", "func": algs.laplacian_score, "params": {"k": 5}},
]
FSEVAL().run(["colon", "leukemia"], methods)
```

| Group | Methods (`name`: function) |
| :--- | :--- |
| **Unsupervised** | `Variance`: `variance`, `Correlation`: `correlation`, `Laplacian`: `laplacian_score`, `Random`: `random_scores`, `VCSDFS`: `vcsdfs`, `LIDFS`: `lidfs`, `MCFS`: `mcfs`, `SCFS`: `scfs`, `SOGFS`: `sogfs`, `LLSRFS`: `llsrfs`, `BLUFS`: `blufs` |
| **Supervised** | `Fisher`: `fisher_score`, `MutualInfo`: `mutual_info`, `RandomForest`: `random_forest`, `ReliefF`: `relieff`, `mRMR`: `mrmr`, `STG`: `stg`, `LassoNet`: `lassonet`, `HSICLasso`: `hsic_lasso`, `GiniDC`: `gini_distance_correlation`, `KFilter`: `kolmogorov_filter` |

`GiniDC` and `KFilter` are fast filters built for a categorical response and invariant to how classes are coded: `GiniDC` is the Gini distance correlation between a feature and the class (Dang et al., Scand. J. Stat. 2021), used for screening by Sang and Dang (J. Multivariate Anal. 2024); `KFilter` is the fused Kolmogorov filter (Mai and Zou, Ann. Stat. 2015) with the classes as slices, i.e. the largest two-sample Kolmogorov–Smirnov statistic over pairs of classes.

MCFS, SCFS, SOGFS, LLSRFS and BLUFS are unsupervised but are registered as `"supervised"`: they use `y` only to set the number of clusters to the number of classes. The method lists use the parameter values of the FSEVAL benchmark, which are also the functions' defaults; those set explicitly are kept in `algs.PARAMS`: VCSDFS `rho=0.1`, `itermax=30`; SCFS `alpha=beta=1`; SOGFS and LLSRFS `solver="eigh"`; MCFS uses all features as the LARS cardinality. Methods that need packages beyond the core requirements import them when called; install them with `pip install -r requirements-algs.txt`.

## 📊 Evaluation Protocols

| `eval_type` | Metrics | Protocol |
| :--- | :--- | :--- |
| **`supervised`** | `ACC`, `AUC` | Stratified `cv`-fold cross-validation, repeated with `supervised_iter` seeds. By default the scores are averaged over five classifiers: SVM (RBF), KNN (k=5), XGBoost, Random Forest and Decision Tree. Multiclass AUC is one-vs-rest. |
| **`unsupervised`** | `CLSACC`, `NMI` | K-means with as many clusters as classes, repeated with `unsupervised_iter` seeds. `CLSACC` is the clustering accuracy under the best one-to-one cluster-to-class matching (Hungarian method). |
| **`model_agnostic`** | `MAP` | Mean Angular Preservation: one minus the mean angle by which the first principal axis of the standardized data turns when a non-selected feature is set to zero, normalized by its Davis–Kahan bound to [0, 1] (higher is better, 1 when all features are selected). Computed without labels or a learning model, from one SVD per dataset (`map.py`). |
| **`custom`** | keys of `custom_metrics` | Each function is called as `f(X_full, X_subset, y)` and must return a number. |

If `stability` is enabled, the stability of each metric curve over the subset sizes is computed with `fsdem` and saved in separate files.

## 🗂️ Data Loading

`load_dataset(dataset_name, data_dir="datasets", verbose=True)` supports:

- A single `{name}.mat` file with keys `X` and `Y`
- Two CSV files, `{name}_X.csv` and `{name}_y.csv`, each with a header row

`X` must be 2D and have as many rows as `y`. Sparse matrices in `.mat` files are converted to dense arrays. CSV values are read exactly as written (with pandas 2, `read_csv` would change many of them in the last digit). During `run()`, datasets are loaded silently; a dataset that cannot be loaded is reported as a failed item with the reason, and the run continues.

## 📁 Output Files

All results are written to `output_dir`. Each file has one row per dataset (in the order of the dataset list) and one column per subset percentage.

| File | Content |
| :--- | :--- |
| `{method}_{metric}_{experiment}_{signature}.csv` | Metric values per subset size. |
| `{method}_{metric}_Stability_{experiment}_{signature}.csv` | Stability of the metric curve per dataset. |
| `{method}_{classifier}_{metric}_{experiment}_{signature}.csv` | Per-classifier `ACC`/`AUC` (only with `save_classifier_results=True`). |
| `{method}_{classifier}_{metric}_Stability_{experiment}_{signature}.csv` | Per-classifier stability of `ACC`/`AUC` (with `save_classifier_results=True` and stability enabled). |
| `time_analysis_features.csv`, `time_analysis_instances.csv`, `time_analysis_exponents.csv` | Runtimes and complexity exponents from `timer()`. |
| `partial/{method}_{dataset}_{tag}.json` | Checkpoint of a stochastic pair that is not finished yet; deleted once its results are saved (see [Scheduling](https://github.com/mrajabinasab/FSEVAL#-scheduling)). |
| `logs/{kind}_{start}_{hash}.log` | Session log of a `run()` or `timer()` call (see [Logs](https://github.com/mrajabinasab/FSEVAL#-logs)). |
| `logs/{kind}_{start}_{hash}_warnings.log` | Warnings of that session, written only when there were any (see [Warnings](https://github.com/mrajabinasab/FSEVAL#-warnings)). |
| `rankings/{method}/{dataset}/{key}.npz` | Cached feature scores (see [Ranking Cache](https://github.com/mrajabinasab/FSEVAL#-ranking-cache)). |

The signature records the settings the values depend on: `SI{supervised_iter}_CV{cv}_RS{random_state}` for `ACC`/`AUC` (followed by `_{Class}-{hash}` when `run()` is given a custom classifier, the hash covering its class and parameters), `USI{unsupervised_iter}_RS{random_state}` for `CLSACC`/`NMI`, and `RS{random_state}` otherwise. The hidden file `.fseval_manifest.json` stores the settings each (dataset, method) result was produced with. If saving a result fails, it is kept in `_unsaved/` as a pickle.

Do not run two FSEVAL processes into the same `output_dir` at the same time.

## 📝 Logs

Every call of `run()` or `timer()` is a session with its own log file in `output_dir/logs`, so a run needs no output redirection to leave a record, and the console keeps its live progress bar. The files are named

```
logs/{kind}_{start}_{hash}.log            e.g. logs/run_20261214T154002Z_3f9a2c1e.log
logs/{kind}_{start}_{hash}_warnings.log   e.g. logs/run_20261214T154002Z_3f9a2c1e_warnings.log
```

- `kind` is `run`, `timer` or `load_rankings` (which writes only a warnings log, when there are warnings).
- `start` is the start time in UTC (`YYYYMMDDTHHMMSSZ`), so the files of a folder sort chronologically and do not depend on the machine's time zone.
- `hash` is the first 8 hex digits of the **settings hash**: the SHA-1 of the session's settings record, which holds everything that determines the results. For `run()` these are the FSEVAL settings (`cv`, `avg_steps`, iterations, `random_state`, evaluation types, metrics, stability, custom metrics, subset sizes, saving options, tie-breaking), the datasets, each method (name, type, function, parameters, stochastic flag and the SHA-1 of its source code) and the classifier; for `timer()` the sizes, fixed dimension, threads, repeats, time limit, random state and methods. Paths and parallelism (`output_dir`, `data_dir`, `n_jobs`, `ranking_cache`, `max_subset_gb`, `force`, `resume`) are not hashed: they do not change the results, apart from last-digit differences in values computed with multi-threaded linear algebra (see [Scheduling](https://github.com/mrajabinasab/FSEVAL#-scheduling)).

Equal settings give equal hashes: the logs of an experiment and of every resumed or repeated run share the hash, and a changed parameter, dataset or method code gives a new one. Two sessions started in the same second with the same settings get `-2`, `-3`, ... appended; no log is ever overwritten.

A script that calls `run()` and `timer()` (or `run()` several times, possibly into different output folders) creates one session per call. All sessions of one Python process share a **script run** ID, the UTC time sdufseval was imported followed by the process ID (e.g. `20261214T153546Z-4821`), which each log header records together with the script name and the sessions logged before it in the same process. `grep -rl 20261214T153546Z-4821 */logs` finds every log of one script run.

The header of each log holds the full settings record, from which the hash can be recomputed as `sha1(json.dumps(record, sort_keys=True, separators=(',', ':')))`; the options that do not change the results; and the environment: sdufseval, Python and platform versions, host, CPU model and counts, memory, the command line and working directory, the versions of the scientific packages (NumPy, SciPy, pandas, scikit-learn, XGBoost, joblib, threadpoolctl, fsdem, tqdm and the optional method packages), the BLAS/OpenMP thread pools and thread or seed environment variables. The body logs every finished item (`OK`, `FAIL`, `SKIP`, `STOP` with its issues), a progress line every 5 minutes, a summary, the number of distinct warnings and whether the session finished, was interrupted or failed. Times in the body are local; the header states the time zone.

## 🔔 Warnings

FSEVAL keeps the console free of warnings. Warnings raised during `run()`, `timer()` and `load_rankings()`, in the main process and in every worker (for example scikit-learn's `The least populated class in y has only 4 members, which is less than n_splits=5`, convergence warnings or failed AUC scores), are written to the session's warnings log, `logs/{kind}_{start}_{hash}_warnings.log`, which shares its name with the session log (see [Logs](https://github.com/mrajabinasab/FSEVAL#-logs)) and starts with the settings hash. It lists every distinct warning once, with its category, the code location that raised it, the message and the (method, dataset) pairs it occurred in; messages that differ only in their numbers count as one warning, and very long messages keep their start and end. The run summary and the session log state how many distinct warnings were logged. Your own warning settings are restored when the call returns.

## 🧮 Scheduling

`run()` turns every (dataset, method) pair that is not complete into a work item and splits the `n_jobs` CPUs into outer workers (one item each, about `n_jobs / 4` of them) and, within each, inner workers that evaluate the feature subsets (`n_jobs / outer` per item).

- **Largest first**: items start in decreasing order of estimated cost, samples × features × repetitions (`avg_steps` for stochastic methods, otherwise 1). The shape is read from the file header (`.mat`) or by counting lines (`.csv`), without loading the data. Equal costs keep the order of the dataset and method lists. Long items therefore do not start last and keep the machine waiting at the end of a run. The session log records the order.
- **Freed CPUs are reused**: once fewer items are left than there are outer workers, each remaining item divides the CPUs among the unfinished items, re-checked before every evaluation (every repetition and subset chunk), so the last items run on the cores the others released. The shares only grow and never add up to more than `n_jobs`.
- **Bounded threads**: an outer worker uses as many BLAS/OpenMP threads as its share of the CPUs while it computes feature scores and MAP; every inner worker uses one thread. The number of threads in use never exceeds `n_jobs` (by default joblib would size thread pools by all CPUs of the machine).

**Checkpoints.** A stochastic method runs its `avg_steps` repetitions one after another within one work item. After every repetition, the item writes the per-repetition values (all metrics at all subset sizes, and the per-classifier values with `save_classifier_results`) to `partial/{method}_{dataset}_{tag}.json`: to a temporary file first, flushed to disk and then renamed, so an interruption never leaves a half-written checkpoint. The result files are untouched until the item is complete; then means and stability are computed from all repetitions as before, the results are saved and the checkpoint is deleted. A rerun continues an interrupted item with its next repetition (the run report and the session log say `resumed at repetition 61/100 from checkpoint`). A checkpoint is used only if it was made with the same settings, method source code, custom metrics and data content; otherwise it is ignored (and noted) and the item starts over. `force=True` deletes the checkpoints of the items it reruns. Each repetition depends only on its own seed (`random_state + r` for the method; the global random generators are also re-seeded with it before custom metrics), so a resumed item gives exactly the same results as an uninterrupted one. Checkpoints of items that were not finished are listed at the end of a run.

The scheduling does not change the evaluation results: the clustering and classifier values do not depend on the order, the number of workers or the threads per worker. Values computed with multi-threaded linear algebra in the outer workers (MAP and the scores of methods that use BLAS) can differ in the last digit (about 1e-16) when the number of threads differs, which depends on `n_jobs` and the number of items to run; the stability of such curves, a numerical derivative, magnifies this to about 1e-8 relative. Cached scores are reused as they are.

## 💾 Ranking Cache

Each score vector a method returns is cached, so a method is not rerun under the same settings, for example when the evaluation settings change or a run is forced. The cache key covers everything that determines the scores: the function (module, name and a hash of its source code), `type`, `params`, the content of `X` (and of `y` for supervised methods) and the seed of the repetition, `random_state + r` (for methods not marked stochastic, `random_state`). The seed is part of every key because a method not marked stochastic may still draw from the global random generators that FSEVAL seeds (the built-in `MutualInfo` does), so its scores can depend on `random_state` too. Stochastic methods are cached per seed, so changing `avg_steps` reruns only the seeds not yet cached. The method name only places the file and is not part of the key.

The cache stores scores rather than rankings, because ties are broken at ranking time: the ranking for a seed is `FSEVAL.rank(scores, seed)`. `load_rankings(dataset, method)` returns the rankings `run()` used, one row per repetition. Each `.npz` file holds `scores` (as returned, NaN included), `settings` (the JSON the key was computed from) and `seconds` (selection time). Missing or unreadable files are recomputed.

The key does not cover code outside the function itself (helpers it calls) or the versions of the libraries it uses. After changing those, delete the cache folder.

## 📚 API Reference

### 🛠️ `FSEVAL(...)`

Initializes the evaluation and benchmark object.

| Parameter | Default | Description |
| :--- | :--- | :--- |
| **`output_dir`** | `"results"` | Folder where result files are saved. |
| **`data_dir`** | `None` | Folder containing the datasets; `None` uses `"datasets"`. |
| **`cv`** | 5 | Cross-validation folds (supervised only). |
| **`avg_steps`** | 10 | Number of repetitions for stochastic methods. |
| **`supervised_iter`** | 5 | Number of cross-validation runs with different random seeds. |
| **`unsupervised_iter`** | 10 | Number of clustering runs with different random seeds. |
| **`random_state`** | 0 | Base seed for methods, classifiers, cross-validation and clustering. |
| **`n_jobs`** | -1 | Number of CPU cores to use; -1 uses all cores, -2 all but one, and so on (as in joblib). |
| **`eval_type`** | `["unsupervised", "supervised", "model_agnostic"]` | Any of `"supervised"`, `"unsupervised"`, `"model_agnostic"`, `"custom"`. |
| **`metrics`** | `None` | Metrics to save; `None` uses all metrics of the selected `eval_type`s. When given explicitly, include the names of custom metrics. |
| **`stability`** | `True` | `True` for all selected metrics, a list of metric names, or `False` to disable. |
| **`custom_metrics`** | `None` | Dictionary `{name: f(X_full, X_subset, y)}`. |
| **`experiments`** | `["10Percent", "100Percent"]` | Subset grids: `"10Percent"` is 0.5% to 10% in steps of 0.5%, `"100Percent"` is 5% to 100% in steps of 5%. |
| **`save_all`** | `False` | Save every repetition of stochastic methods as a separate row instead of the mean. |
| **`save_classifier_results`** | `False` | Also save `ACC`/`AUC`, and their stability, for each classifier separately. |
| **`max_subset_gb`** | 2.0 | Upper bound on the memory one worker uses for feature subset copies at once. |
| **`ranking_cache`** | `True` | Folder of the [ranking cache](https://github.com/mrajabinasab/FSEVAL#-ranking-cache): `True` uses `output_dir/rankings`, a path can be shared between output folders, `False` disables caching. |

Invalid settings raise a `ValueError` when the object is created: unknown `eval_type`, `metrics`, `stability` or `experiments` names, `"custom"` without `custom_metrics`, `cv` below 2, non-positive repetition counts or `n_jobs=0`.

### ⚙️ `run(datasets, methods, classifier=None, force=False)`

Runs the benchmark. Before any work starts, it checks that the dataset names are unique and that every method is a dictionary with `name`, `type` (`"unsupervised"` or `"supervised"`) and a callable `func`, with unique names and `params` a dictionary.

| Argument | Type | Description |
| :--- | :--- | :--- |
| **`datasets`** | List[str] | Dataset names loadable via `load_dataset()`. |
| **`methods`** | List[dict] | Method definitions, see [Defining Methods](https://github.com/mrajabinasab/FSEVAL#-defining-methods). |
| **`classifier`** | sklearn classifier | Single classifier to use instead of the five default classifiers. Its class and parameters are part of the settings: its results are stored under their own file signature and never mix with those of the default classifiers or of other parameters. |
| **`force`** | bool | Rerun all pairs, including completed ones. |

The manifest identifies a method by its name, type, function name and `params`. If you change the code of a method without renaming it, rerun it with `force=True`.

### ⚙️ `refine(datasets=None)`

Normalises every result file in `output_dir`: merges duplicated columns left by older versions, sorts percentage columns, and orders rows like `datasets` (default: the list of the last `run()`). Datasets not in the list are kept and placed last. `run()` calls it automatically.

### ⚙️ `load_rankings(dataset, method, compute=False)`

Returns the rankings of `method` (a method dictionary) on `dataset` as an array with one row of feature indices per repetition (seeds `random_state + r`), most important first, exactly as `run()` uses them. Scores are read from the [ranking cache](https://github.com/mrajabinasab/FSEVAL#-ranking-cache); missing ones raise `KeyError`, or are computed and cached with `compute=True`.

### ⚙️ `timer(methods, vary_param="both", time_limit=3600, sizes=(1000, 2000, 3000, 5000, 7500, 10000, 15000, 20000), fixed=100, threads=1, repeats=3, resume=True)`

Runtime analysis: each method is timed as the number of features (with `fixed` instances) and/or the number of instances (with `fixed` features) grows through `sizes`. The data come from scikit-learn's `make_classification` (5 classes, seeded with `random_state`); supervised methods also receive the labels.

- **Isolated, comparable calls**: every call runs in its own process, pinned to `threads` CPUs, with BLAS, OpenMP, torch and joblib limited to `threads` threads, so methods that parallelise internally are not favoured. An untimed warm-up call on small data comes first, so one-off costs (imports, thread pools) are not measured. On Linux the processes are forked, so they inherit the state of the calling process (settings such as `algs.set_solver`, and methods defined anywhere, notebooks included). Forking a process that runs other threads, for example after `run()` in the same script, can in rare cases stall a call, which would then be recorded as stopped; `timer()` prints a note in that case. For the cleanest measurements, call `timer()` in its own script. On Windows and macOS the processes are started with `spawn` (Python's default there; Windows has no fork, and macOS system libraries are not fork-safe): each starts a new Python, so the methods must be importable, that is defined at module level in a `.py` file and not as lambdas, nested functions or notebook cells, and a script must guard its code with `if __name__ == "__main__":`. `timer()` checks this before it starts. Settings changed at run time (such as `algs.set_solver`) do not carry over, and Python start-up is not counted towards `time_limit`.
- **A real time limit**: a call still running after `time_limit` seconds is stopped; the method is recorded as -1 there and at larger sizes. A failed call (e.g. out of memory) is recorded as NaN and larger sizes are not run. If memory runs out, the operating system stops the timed call first, not FSEVAL or other programs.
- **Concurrent where possible**: the series of different (method, direction) pairs run at the same time, each call on its own physical cores (hyperthread siblings are not shared), as far as the CPUs allowed by `n_jobs` suffice; otherwise they run one after another. Each series runs its sizes in increasing order. Use `n_jobs=threads` for strictly one call at a time.
- **Stable numbers**: fast calls are repeated while their total stays under 10 s (at most `repeats` runs) and the median is reported.
- **Resumable, with progress**: a progress bar like the one of `run()` counts the timed calls, one line is printed and the result files are written after every call; an interrupted analysis continues where it stopped (`resume=False` starts over). The settings are stored in `time_analysis_settings.json`, and resuming with other settings is refused.

| Argument | Default | Description |
| :--- | :--- | :--- |
| **`methods`** | | Method definitions, see [Defining Methods](https://github.com/mrajabinasab/FSEVAL#-defining-methods). `sdufseval.RUNTIME_METHODS` holds all built-in methods, with the authors' original SOGFS and LLSRFS code. |
| **`vary_param`** | `"both"` | `"features"`, `"instances"`, or `"both"`. |
| **`time_limit`** | 3600 | Seconds per call before it is stopped. |
| **`sizes`** | 8 sizes, 1,000 to 20,000 | Values of the varied dimension. |
| **`fixed`** | 100 | Size of the other dimension. |
| **`threads`** | 1 | CPUs and threads per call. |
| **`repeats`** | 3 | Maximum runs per size for fast calls. |
| **`resume`** | `True` | Continue an earlier analysis in `output_dir`. |

Output: `time_analysis_features.csv` and `time_analysis_instances.csv` (seconds; one row per method, one column per size) and `time_analysis_exponents.csv`, the slope of log(time) against log(size) for each method, i.e. its empirical complexity exponent (1 = linear, 2 = quadratic).

### 🔧 Standalone Functions

| Function | Description |
| :--- | :--- |
| **`supervised_eval_batch(X_subsets, y, classifier=None, cv=5, avg_steps=10, n_jobs=-1, random_state=42)`** | Evaluates a dictionary `{name: X}` of feature subsets; returns `{name: {classifier: {"acc", "auc"}}}`. |
| **`unsupervised_eval_batch(X_subsets, y, avg_steps=10, n_jobs=-1, random_state=42)`** | Evaluates a dictionary `{name: X}` of feature subsets with K-means; returns `{name: {"clsacc", "nmi"}}`. |
| **`clustering_accuracy(labels_true, labels_pred)`** | Clustering accuracy under the best one-to-one matching between clusters and classes. |
| **`load_dataset(dataset_name, data_dir="datasets", verbose=True)`** | Returns `(X, y)`, or `(None, None)` if the dataset cannot be loaded. `verbose` prints loading messages. |
| **`FSEVAL.rank(scores, seed)`** | Feature indices by decreasing score, as used by `run()`: NaN scores last, ties ordered by a random permutation seeded with `seed`. |

# Dashboard

There is a Feature Selection Evaluation Dashboard based on the benchmarks provided by FSEVAL, available on:

https://fseval.imada.sdu.dk/

The dashboard offers a collection of analytic tools that provide comprehensive and comparative insights into the performance of your feature selection method(s): performance curves, score tables, critical difference diagrams (Nemenyi, Wilcoxon-Holm and MARS), stability and runtime, in separate views for unsupervised and supervised methods, with light and dark themes and print-ready PDF exports. The dashboard is part of the GitHub repository only and is not installed with `pip`; to run it locally, use the `dashboard` folder of the repository:

```bash
git clone https://github.com/mrajabinasab/FSEVAL.git
cd FSEVAL/dashboard
pip install -r requirements.txt   # the dashboard does not need sdufseval itself
python run.py                     # http://localhost:8000
```

Result files go to `dashboard/resources/unsupervised/` and `dashboard/resources/supervised/` (one folder per view); the static pages are generated by `dashboard/build_pages.py`.

# Citation

If you use FSEVAL in your research, please cite the original paper:

```
@article{DBLP:journals/corr/abs-2604-18227,
  author       = {Muhammad Rajabinasab and
                  Arthur Zimek},
  title        = {{FSEVAL:} Feature Selection Evaluation Toolbox and Dashboard},
  journal      = {CoRR},
  volume       = {abs/2604.18227},
  year         = {2026},
  url          = {https://doi.org/10.48550/arXiv.2604.18227},
  doi          = {10.48550/ARXIV.2604.18227},
  eprinttype   = {arXiv},
  eprint       = {2604.18227}
}
```
