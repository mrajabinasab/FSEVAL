"""Builds the static pages of the FSEVAL dashboard (shared header, footer and theme): python build_pages.py"""
import html
import os
import sys

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))

THEME = ("<script>(function(){try{var t=localStorage.getItem('fseval-theme');"
         "if(t!=='dark'&&t!=='light'){t=(window.matchMedia&&window.matchMedia('(prefers-color-scheme: dark)').matches)?'dark':'light';}"
         "document.documentElement.setAttribute('data-theme',t);}catch(e){document.documentElement.setAttribute('data-theme','light');}})();</script>")

NAV = [('about', 'About', '/about.html'), ('benchmarking', 'Benchmarking', '/benchmarking.html'),
       ('documentation', 'Documentation', '/documentation.html'), ('downloads', 'Downloads', '/downloads.html'),
       ('references', 'References', '/references.html'), ('citation', 'Cite', '/citation.html')]


def page(name, title, eyebrow, lead, body):
    active = ' class="active"'
    nav = "\n".join(f'      <a href="{href}"{active if key == name else ""}>{label}</a>'
                    for key, label, href in NAV)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  {THEME}
  <title>{title} · FSEVAL</title>
  <link rel="icon" href="/assets/favicon.ico" sizes="48x48">
  <link rel="icon" type="image/svg+xml" href="/assets/favicon.svg">
  <link rel="apple-touch-icon" href="/assets/apple-touch-icon.png">
  <link rel="stylesheet" href="/assets/fseval.css">
</head>
<body>
  <header class="topbar">
    <a class="brand" href="/">
      <img class="brand-mark theme-light-only" src="/assets/logo/fseval-mark.svg" alt="FSEVAL">
      <img class="brand-mark theme-dark-only" src="/assets/logo/fseval-mark-white.svg" alt="FSEVAL">
      <div><div class="brand-name">FSEVAL</div><div class="brand-sub">University of Southern Denmark</div></div>
    </a>
    <nav class="nav">
      <a href="/">Dashboard</a>
{nav}
      <button id="theme-toggle" class="icon-btn" title="Switch light or dark theme">
        <span class="icon icon-moon theme-light-only"></span><span class="icon icon-sun theme-dark-only"></span>
      </button>
    </nav>
  </header>
  <main class="page">
    <div class="page-head">
      <div class="eyebrow">{eyebrow}</div>
      <h1>{title}</h1>
      <p>{lead}</p>
    </div>
    <div class="prose">
{body}
    </div>
  </main>
  <footer class="footer">
    <span>FSEVAL · University of Southern Denmark · <a href="https://pypi.org/project/sdufseval/" target="_blank">pip install sdufseval</a></span>
    <span><a href="https://github.com/mrajabinasab/FSEVAL" target="_blank">GitHub</a> · <a href="/citation.html">Cite FSEVAL</a></span>
  </footer>
  <script src="/assets/static-site.js"></script>
</body>
</html>
"""


def code(text, title=None):
    head = f'<div class="code-title">{html.escape(title)}</div>\n' if title else ''
    return f'{head}<pre><code>{html.escape(text.strip())}</code></pre>'


# --------------------------------------------------------------------------------------------- about
ABOUT = """
      <h2>What it is</h2>
      <p>FSEVAL is an open framework for evaluating feature selection methods reproducibly. The Python library
      (<code>sdufseval</code>) ranks features with any method, evaluates the selected subsets with supervised,
      unsupervised and model-agnostic metrics across many subset sizes, and measures the stability of the
      resulting performance curves and the runtime of each method. This dashboard presents the benchmark results
      and lets you compare your own results with them.</p>
      <div class="feature-grid">
        <div class="feature"><strong>Three views</strong><span>Unsupervised and supervised methods separately, or all methods together.</span></div>
        <div class="feature"><strong>Statistics on demand</strong><span>Critical difference diagrams with Nemenyi, Wilcoxon-Holm and MARS, recomputed for every selection, imported results included.</span></div>
        <div class="feature"><strong>Publication ready</strong><span>Every figure exports to a print-size PDF, and the score table to LaTeX.</span></div>
      </div>
      <h2>Contribute to the benchmark</h2>
      <p>If you have developed a feature selection method, you are welcome to add it to the benchmark. Evaluate it
      with FSEVAL as described on the <a href="/benchmarking.html">benchmarking page</a> and send the
      <strong>result files (.csv)</strong> together with the <strong>source code</strong> of your method to:</p>
      <p class="contact"><a href="mailto:fseval@imada.sdu.dk">fseval@imada.sdu.dk</a></p>
      <p>After a short validation at SDU, your results are added to the dashboard and your paper to the
      <a href="/references.html">references</a>.</p>
"""

# ---------------------------------------------------------------------------------------- benchmarking
EXAMPLE_BUILTIN = """
from sdufseval import FSEVAL, UNSUPERVISED_METHODS, SUPERVISED_METHODS

if __name__ == "__main__":  # required: FSEVAL runs in parallel processes
    evaluator = FSEVAL(
        output_dir="results",
        data_dir="datasets",
        eval_type=["supervised", "unsupervised", "model_agnostic"],
        save_classifier_results=True,  # per-classifier ACC/AUC, used by the dashboard
    )
    evaluator.run(["colon", "leukemia", "prostate_GE"], UNSUPERVISED_METHODS + SUPERVISED_METHODS)
"""

EXAMPLE_OWN = """
import numpy as np
from sklearn.neighbors import NearestNeighbors
from sdufseval import FSEVAL, algs


def snn_consistency(X_full, X_sub, y, k=5):
    \"\"\"Mean fraction of each instance's k nearest neighbours that the subset keeps.\"\"\"
    def neighbours(Z):
        return NearestNeighbors(n_neighbors=k + 1).fit(Z).kneighbors(Z, return_distance=False)[:, 1:]
    a, b = neighbours(X_full), neighbours(X_sub)
    return np.mean([len(np.intersect1d(a[i], b[i])) for i in range(len(a))]) / k


if __name__ == "__main__":
    evaluator = FSEVAL(
        output_dir="results",
        data_dir="datasets",
        avg_steps=10,          # repetitions of stochastic methods
        random_state=0,
        eval_type=["supervised", "unsupervised", "model_agnostic", "custom"],
        custom_metrics={"SNN": snn_consistency},
        save_classifier_results=True,
    )
    methods = [
        {"name": "Random", "type": "unsupervised", "stochastic": True, "func": algs.random_scores},
        {"name": "MyMethod", "type": "supervised", "func": lambda X, y: np.abs(np.corrcoef(X.T, y)[-1, :-1])},
    ]
    evaluator.run(["colon", "leukemia"], methods)          # performance and stability
    evaluator.timer(methods, vary_param="both", time_limit=3600)  # runtime, one CPU per call
"""

EXAMPLE_RANKINGS = """
rankings = evaluator.load_rankings("colon", methods[1])   # one row per repetition, most important first
top10 = rankings[0, :10]
"""


def table(rows, head):
    th = "".join(f"<th>{h}</th>" for h in head)
    body = "\n".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<table>\n<tr>{th}</tr>\n{body}\n</table>'


UNSUP_ROWS = [
    ("<code>Variance</code>", "Variance of each feature", "&ndash;"),
    ("<code>Correlation</code>", "One minus the mean absolute correlation with the other features", "&ndash;"),
    ("<code>Laplacian</code>", "Laplacian Score on a symmetric binary kNN graph", "<code>k=5</code>"),
    ("<code>Random</code>", "Random baseline (stochastic)", "&ndash;"),
    ("<code>VCSDFS</code>", "Variance-covariance subspace distance", "<code>rho=0.1</code>, <code>itermax=30</code>"),
    ("<code>LIDFS</code>", "Local intrinsic dimensionality of each feature", "<code>k=5</code>"),
    ("<code>MCFS</code>", "Multi-cluster feature selection", "LARS cardinality = all features"),
    ("<code>SCFS</code>", "Subspace clustering guided feature selection", "<code>alpha=1</code>, <code>beta=1</code>"),
    ("<code>SOGFS</code>", "Structured optimal graph feature selection", "<code>k=15</code>, <code>gamma=1</code>, <code>p=0.1</code>, <code>solver=\"eigh\"</code>"),
    ("<code>LLSRFS</code>", "Local structure learning and exponentially weighted sparse regression", "<code>k=5</code>, <code>para_b=0.5</code>, <code>solver=\"eigh\"</code>"),
    ("<code>BLUFS</code>", "Bi-level unsupervised feature selection (stochastic)", "<code>beta=lam=alpha=mu=1</code>"),
]
SUP_ROWS = [
    ("<code>Fisher</code>", "Fisher score", "scikit-learn"),
    ("<code>MutualInfo</code>", "Mutual information (stochastic)", "scikit-learn"),
    ("<code>RandomForest</code>", "Random forest importance, 100 trees (stochastic)", "scikit-learn"),
    ("<code>ReliefF</code>", "ReliefF, 10 neighbours (at most the smallest class size minus one)", "skrebate"),
    ("<code>mRMR</code>", "Minimum redundancy, maximum relevance", "mrmr_selection"),
    ("<code>STG</code>", "Stochastic gates (stochastic)", "stg, torch"),
    ("<code>LassoNet</code>", "Neural network with feature sparsity (stochastic)", "lassonet, torch"),
    ("<code>HSICLasso</code>", "Block HSIC Lasso (stochastic)", "pyHSICLasso"),
    ("<code>GiniDC</code>", "Gini distance correlation with the class (fast filter)", "numpy"),
    ("<code>KFilter</code>", "Fused Kolmogorov filter (fast filter)", "numpy"),
]

INSTALL = code('pip install -U sdufseval\npip install -U "sdufseval[algs]"   # optional packages of some built-in methods')
BENCHMARKING = f"""
      <h2>Installation</h2>
      {INSTALL}
      <p>The dashboard reads the result files of FSEVAL 1.3.0 and later.</p>

      <h2>Benchmark the built-in methods</h2>
      <p><code>sdufseval.algs</code> contains every method of the benchmark, configured as in the benchmark.
      <code>UNSUPERVISED_METHODS</code>, <code>SUPERVISED_METHODS</code> and <code>ALL_METHODS</code> can be
      passed to <code>run()</code> directly.</p>
      {code(EXAMPLE_BUILTIN, "benchmark.py")}

      <h2>Your own methods and metrics</h2>
      <p>A method is a dictionary with a <code>name</code>, a <code>type</code> (<code>"unsupervised"</code>
      receives <code>X</code>, <code>"supervised"</code> receives <code>X, y</code>), a <code>func</code> that
      returns one score per feature (higher means more important), and optionally <code>stochastic</code> and
      <code>params</code>. Custom metrics receive the full data, the selected subset and the labels.</p>
      {code(EXAMPLE_OWN, "own_methods.py")}
      <div class="note">
        <p><strong>Ties</strong> in the scores are ordered at random, with the seed of the repetition, rather than by column order.</p>
        <p><strong>Resumable runs:</strong> running the script again skips every (dataset, method) pair that is complete; pairs whose settings changed are recomputed. <code>run(..., force=True)</code> recomputes everything.</p>
        <p><strong>Custom classifier:</strong> <code>run(..., classifier=...)</code> evaluates ACC and AUC with one scikit-learn classifier instead of the five defaults; its class and parameters are part of the file names, so its results never mix with others.</p>
      </div>

      <h2>Ranking cache</h2>
      <p>The scores of every method are cached in <code>results/rankings/</code>, keyed by the function, its
      parameters, the data and the seed of the repetition. A method is therefore not rerun when only the
      evaluation settings change. The rankings that <code>run()</code> used can be loaded later:</p>
      {code(EXAMPLE_RANKINGS)}

      <h2>Output</h2>
      <p>Each result file has one row per dataset and one column per subset size. The last part of a name records
      the settings the values depend on, for example <code>SI5_CV5_RS0</code> (5 classifier runs, 5-fold
      cross-validation, random state 0) or <code>USI10_RS0</code> (10 clustering runs).</p>
      {table([("<code>{Method}_{Metric}_{Range}_{Settings}.csv</code>", "CLSACC, NMI and MAP per subset size, and ACC/AUC averaged over the classifiers."),
              ("<code>{Method}_{Classifier}_{Metric}_{Range}_{Settings}.csv</code>", "ACC and AUC of each classifier (<code>save_classifier_results=True</code>)."),
              ("<code>{Method}_{Metric}_Stability_{Range}_{Settings}.csv</code>", "Stability of each performance curve."),
              ("<code>{Method}_{Classifier}_{Metric}_Stability_{Range}_{Settings}.csv</code>", "Stability of each classifier's ACC and AUC curve (<code>save_classifier_results=True</code>)."),
              ("<code>time_analysis_features.csv</code>, <code>time_analysis_instances.csv</code>", "Runtimes from <code>timer()</code>: one row per method, one column per size; -1 = stopped at the time limit."),
              ("<code>time_analysis_exponents.csv</code>", "Empirical complexity exponent of each method: the slope of log(time) against log(size)."),
              ("<code>logs/{kind}_{start}_{hash}.log</code>", "Session log of each <code>run()</code> and <code>timer()</code> call: start time in UTC, a hash of the settings that determine the results, the full settings and environment in the header, every finished item and a progress line every 5 minutes."),
              ("<code>logs/{kind}_{start}_{hash}_warnings.log</code>", "Warnings of that session from all processes, listed once each with the method and dataset they came from; the console stays free of them."),
              ("<code>rankings/</code>", "Ranking cache.")], ["File", "Content"])}
      <p>To explore your results, upload them with <strong>Import results</strong> on the dashboard, or, when
      running the dashboard yourself, place them in <code>resources/unsupervised/</code> or
      <code>resources/supervised/</code>.</p>

      <h2>Benchmark configuration</h2>
      <p>The benchmark uses 23 datasets from the scikit-feature repository (see <a href="/downloads.html">downloads</a>).
      Methods marked stochastic are averaged over repetitions. MCFS, SCFS, SOGFS, LLSRFS and BLUFS are
      unsupervised; they receive the labels only to set the number of clusters to the number of classes.</p>
      <h3>Unsupervised methods</h3>
      {table(UNSUP_ROWS, ["Method", "Description", "Parameters"])}
      <h3>Supervised methods</h3>
      {table(SUP_ROWS, ["Method", "Description", "Implementation"])}
      <p>References for every method are on the <a href="/references.html">references page</a>.</p>
      <h3>Evaluation settings</h3>
      <ul>
        <li>Random state 43: repetition <i>r</i> uses seed 43 + <i>r</i>; ties between feature scores are broken by a
        random permutation with the same seed.</li>
        <li>Feature subsets: 20 sizes from 5% to 100% of the features, and 20 sizes from 0.5% to 10%.</li>
        <li>Classification: SVM, KNN, XGBoost, random forest and decision tree, 5-fold stratified cross-validation
        repeated with 5 seeds; ACC and AUC are reported per classifier and as their mean.</li>
        <li>Clustering: k-means with k equal to the number of classes, repeated with 10 seeds.</li>
        <li>Stochastic methods: RandomForest, STG, LassoNet and HSIC Lasso are averaged over 10 repetitions, the
        Random baseline over 100; BLUFS is run once.</li>
        <li>Runtime: every call in its own process on one CPU core with one thread, after an untimed warm-up, on
        synthetic data with 100 samples and 1,000 to 20,000 features, or 100 features and 1,000 to 20,000 samples;
        the median of up to 3 runs, with a time limit of one hour per call. SOGFS and LLSRFS are timed with the
        authors' original implementations.</li>
      </ul>
      <p><a class="btn" href="https://github.com/mrajabinasab/FSEVAL" target="_blank">View FSEVAL on GitHub</a></p>
"""

# --------------------------------------------------------------------------------------- documentation
DOCUMENTATION = """
      <h2>Views</h2>
      <p>The switch at the top shows the <strong>unsupervised</strong> or the <strong>supervised</strong> methods
      of the benchmark, or <strong>all methods</strong> together. Imported results always appear in all methods,
      and in the group views chosen with <strong>Import into</strong>. Each method keeps its colour and marker in
      every view and figure.</p>

      <h2>Controls</h2>
      <ul>
        <li><strong>Dataset</strong>: the dataset of the performance curves and the stability chart.</li>
        <li><strong>Metric</strong>: CLSACC (clustering accuracy), NMI (normalized mutual information), ACC
        (classification accuracy), AUC (area under the ROC curve) or MAP (mean angular preservation, model-agnostic),
        followed by any custom metric of the results (<code>run(..., custom_metrics={name: f})</code>; the name
        must not contain an underscore; taken as higher-is-better). Metrics without results in the view are greyed
        out, and a choice the view does not have moves to one it has.</li>
        <li><strong>Classifier</strong>: the classifier of ACC and AUC: the mean of the five classifiers, Random
        Forest (default), SVM, KNN, XGBoost, Decision Tree, or a custom classifier of imported results. The mean is
        taken per dataset before ranking, so the diagrams still compare methods over the datasets. It is active for
        ACC and AUC only.</li>
        <li><strong>Range</strong>: 0.5% to 10% of the features in steps of 0.5%, or 5% to 100% in steps of 5%;
        a range without results for the metric is greyed out.</li>
        <li><strong>Import results</strong>: adds your FSEVAL result and runtime files for your session only.
        <strong>Import into</strong> sets the group of the imported methods: both groups (default), unsupervised or
        supervised. Importing a method again with another choice moves it.</li>
        <li><strong>Exclude</strong>: hides datasets or methods, chosen from searchable lists, from every panel and
        download. The selection is kept across views and noted under the diagrams, in the PDF metadata and in the
        LaTeX table.</li>
        <li><strong>Theme</strong>: the button at the top right switches between the light and the dark theme; the choice is remembered.</li>
      </ul>

      <h2>Panels</h2>
      <div class="feature-grid">
        <div class="feature"><strong>Performance curves</strong><span>The metric as a function of the share of selected features. If a file contains every repetition of a method, a band shows one standard deviation.</span></div>
        <div class="feature"><strong>Scores per dataset</strong><span>The mean of each curve over the range, which reflects the area under it; the best score of each dataset is bold and the second underlined.</span></div>
        <div class="feature"><strong>Critical difference diagrams</strong><span>Rankings over all datasets, computed on demand with the MARS engine (see below). When methods cover different datasets, the rankings use the datasets every method has, and the note under each diagram says how many.</span></div>
        <div class="feature"><strong>Stability</strong><span>The FSDEM stability of each performance curve on the selected dataset.</span></div>
        <div class="feature"><strong>Runtime</strong><span>Runtime as a function of the number of features or instances, on a logarithmic scale; runs over the time limit are not shown.</span></div>
      </div>

      <h2>Statistical rankings</h2>
      <p>Both diagrams use the per-dataset means of the score table and are recomputed for every selection,
      including imported results and exclusions; methods joined by a bar do not differ significantly
      (&alpha; = 0.05).</p>
      <ul>
        <li><strong>Standard</strong>: average ranks, with cliques from the <strong>Nemenyi</strong> critical
        difference or from pairwise <strong>Wilcoxon</strong> signed-rank tests with <strong>Holm</strong>
        correction. The Wilcoxon-Holm cliques follow the Friedman test: if it is not significant, all methods are joined.</li>
        <li><strong>MARS</strong>: magnitude-aware ranks, in which a loss weighs more the larger the gap to the best
        method, with the weight chosen automatically and its own critical difference.</li>
      </ul>
      <p>The line below each diagram gives the critical difference, the Friedman p-value, the weight of MARS and
      the numbers of datasets and methods.</p>

      <h2>Publication tools</h2>
      <p>Every figure exports to PDF at print size, with Times New Roman (or a metric-compatible serif) at 9 pt or
      larger and embedded fonts: performance curves and runtime at the full text width (6.5 in), stability and the
      critical difference diagrams at one column. Figures keep their proportions for any number of methods; the
      legend wraps below the axes. The score table exports to LaTeX with the best and second-best scores marked.</p>

      <h2>File naming</h2>
      <p>The dashboard identifies FSEVAL result files by name. <code>{Settings}</code> records the evaluation
      settings, for example <code>SI5_CV5_RS0</code> for ACC and AUC, <code>USI10_RS0</code> for CLSACC and NMI,
      and <code>RS0</code> for MAP.</p>
      <table>
        <tr><th>File</th><th>Example</th></tr>
        <tr><td><code>{Method}_{Metric}_{Range}_{Settings}.csv</code></td><td><code>VCSDFS_MAP_10Percent_RS0.csv</code></td></tr>
        <tr><td><code>{Method}_{Classifier}_{Metric}_{Range}_{Settings}.csv</code></td><td><code>VCSDFS_RANDOMFOREST_ACC_100Percent_SI5_CV5_RS0.csv</code></td></tr>
        <tr><td><code>{Method}_{Metric}_Stability_{Range}_{Settings}.csv</code></td><td><code>VCSDFS_NMI_Stability_100Percent_USI10_RS0.csv</code></td></tr>
        <tr><td><code>time_analysis_features.csv</code>, <code>time_analysis_instances.csv</code></td><td>runtime tables</td></tr>
      </table>
      <p>ACC and AUC are read per classifier (<code>RANDOMFOREST</code>, <code>SVM</code>, <code>KNN</code>,
      <code>XGBOOST</code>, <code>DECISIONTREE</code>), so run FSEVAL with <code>save_classifier_results=True</code>.
      Results of a custom classifier end in its tag, for example <code>_SI5_CV5_RS0_LogisticRegression-6a190a5e</code>,
      and appear as their own entry in the classifier menu.</p>
      <div class="note">
        <p><strong>Columns:</strong> performance files need a <code>Dataset</code> column and one numeric column per
        subset size (for example <code>0.05</code>); stability files need <code>Dataset</code> and <code>Stability</code>;
        runtime files need <code>Method</code> followed by one column per data size. If several files differ only in
        their settings, the newest one is used.</p>
        <p><strong>Running the dashboard yourself:</strong> results go to <code>resources/unsupervised/</code> and
        <code>resources/supervised/</code>, one folder per view; files directly in <code>resources/</code> appear in
        the "All methods" view only.</p>
      </div>
"""

# ------------------------------------------------------------------------------------------ downloads
DOWNLOADS = """
      <div class="download-list">
        <div class="download-item">
          <div><strong>Benchmark datasets</strong><span>The 23 benchmark datasets (.zip)</span></div>
          <a class="btn btn-primary btn-sm" href="/files/datasets.zip" download>Download</a>
        </div>
        <div class="download-item">
          <div><strong>Result files</strong><span>All CSV result files of the benchmark (.zip)</span></div>
          <a class="btn btn-primary btn-sm" href="/files/results.zip" download>Download</a>
        </div>
      </div>
      <p style="margin-top:18px">The datasets come from the
      <a href="https://jundongl.github.io/scikit-feature/datasets.html" target="_blank">scikit-feature repository</a>
      and are formatted for FSEVAL.</p>
"""


# ----------------------------------------------------------------------------------------- references
def ref(tag, title, meta, link, link_text=None, extra=()):
    def anchor(url, label=None):
        label = label or (url.replace('https://doi.org/', 'doi:') if 'doi.org' in url else url.split('//', 1)[-1])
        return f'<a class="ref-link" href="{url}" target="_blank">{html.escape(label)}</a>'
    links = ' <span class="ref-sep">&middot;</span> '.join([anchor(link, link_text)] + [anchor(*e) for e in extra])
    return (f'        <li class="ref"><span class="pill">{tag}</span><div><div class="ref-title">{title}</div>'
            f'<div class="ref-meta">{meta}</div>{links}</div></li>')


def section(title, items):
    return f'      <div class="ref-section"><h2>{title}</h2>\n      <ul class="ref-list">\n' + "\n".join(items) + '\n      </ul></div>'


REFERENCES = "\n".join([
    section("FSEVAL and evaluation", [
        ref("FSEVAL", "FSEVAL: Feature Selection Evaluation Toolbox and Dashboard", "M. Rajabinasab, A. Zimek. <i>CoRR</i> abs/2604.18227, 2026.", "https://doi.org/10.48550/arXiv.2604.18227"),
        ref("Stability", "FSDEM: Feature Selection Dynamic Evaluation Metric", "M. Rajabinasab, A. D. Lautrup, T. Hyrup, A. Zimek. <i>SISAP</i>, 2024.", "https://doi.org/10.1007/978-3-031-73132-7_19"),
        ref("MAP", "Mean Angular Preservation for Unsupervised and Model-Agnostic Evaluation of Feature Selection", "M. Rajabinasab, A. Zimek. <i>Research Square</i> preprint (extended version), 2026.", "https://doi.org/10.21203/rs.3.rs-12060986/v1", extra=[("https://github.com/mrajabinasab/MAP", "github.com/mrajabinasab/MAP")]),
        ref("AAD", "Metrics for Inter-Dataset Similarity with Example Applications in Synthetic Data and Feature Selection Evaluation", "M. Rajabinasab, A. D. Lautrup, A. Zimek. <i>SDM</i>, 2025. Introduces the angular metric (AAD) that MAP revises.", "https://doi.org/10.1137/1.9781611978520.57", extra=[("https://doi.org/10.48550/arXiv.2501.09591", "arXiv:2501.09591 (extended version)")]),
        ref("MARS", "MARS: Magnitude-Aware Rank Statistics", "M. Rajabinasab, A. M. Nejad, A. Zimek. <i>arXiv</i> 2605.23563, 2026.", "https://arxiv.org/abs/2605.23563"),
        ref("Statistics", "Statistical Comparisons of Classifiers over Multiple Data Sets", "J. Dem&scaron;ar. <i>Journal of Machine Learning Research</i> 7:1&ndash;30, 2006.", "https://www.jmlr.org/papers/volume7/demsar06a/demsar06a.pdf"),
        ref("Datasets", "Feature Selection: A Data Perspective", "J. Li, K. Cheng, S. Wang, F. Morstatter, R. P. Trevino, J. Tang, H. Liu. <i>ACM Computing Surveys</i> 50(6):94, 2017. Source of the scikit-feature datasets.", "https://doi.org/10.1145/3136625"),
    ]),
    section("Unsupervised methods", [
        ref("Random", "Worse than Random: The Importance of a Baseline for Unsupervised Feature Selection", "M. Rajabinasab, M. E. Houle, O. Chelly, A. Zimek. <i>arXiv</i> 2605.22973 (extended version), 2026.", "https://arxiv.org/abs/2605.22973"),
        ref("Laplacian", "Laplacian Score for Feature Selection", "X. He, D. Cai, P. Niyogi. <i>NIPS</i>, 2005, 507&ndash;514.", "https://proceedings.neurips.cc/paper_files/paper/2005/file/b5b03f06271f8917685d14cea7c6c50a-Paper.pdf", "proceedings.neurips.cc (NIPS 2005, 507–514)"),
        ref("Correlation", "Feature Selection for Machine Learning: Comparing a Correlation-Based Filter Approach to the Wrapper", "M. A. Hall, L. A. Smith. <i>FLAIRS</i>, 1999.", "https://aaai.org/?p=76785", "aaai.org (FLAIRS 1999)"),
        ref("VCSDFS", "Unsupervised feature selection based on variance-covariance subspace distance", "S. Karami, F. Saberi-Movahed, P. Tiwari, P. Marttinen, S. Vahdati. <i>Neural Networks</i> 166:188&ndash;203, 2023.", "https://doi.org/10.1016/j.neunet.2023.06.018"),
        ref("LIDFS", "Unsupervised Feature Selection Using Local Intrinsic Dimensionality", "O. Chelly, M. E. Houle, K. Kawarabayashi, M. Rajabinasab, A. Zimek. <i>arXiv</i> 2610.40736 (extended version), 2026.", "https://doi.org/10.48550/arXiv.2610.40736", extra=[("https://github.com/mrajabinasab/LIDFS", "github.com/mrajabinasab/LIDFS")]),
        ref("MCFS", "Unsupervised feature selection for multi-cluster data", "D. Cai, C. Zhang, X. He. <i>KDD</i>, 2010, 333&ndash;342.", "https://doi.org/10.1145/1835804.1835848"),
        ref("SCFS", "Unsupervised feature selection based on adaptive similarity learning and subspace clustering", "M. G. Parsa, H. Zare, M. Ghatee. <i>Engineering Applications of Artificial Intelligence</i> 95:103855, 2020.", "https://doi.org/10.1016/j.engappai.2020.103855"),
        ref("SOGFS", "Unsupervised Feature Selection with Structured Graph Optimization", "F. Nie, W. Zhu, X. Li. <i>AAAI</i>, 2016, 1302&ndash;1308.", "https://doi.org/10.1609/aaai.v30i1.10168"),
        ref("LLSRFS", "Unsupervised feature selection by learning exponential weights", "C. Wang, J. Wang, Z. Gu, J.-M. Wei, J. Liu. <i>Pattern Recognition</i> 148:110183, 2024.", "https://doi.org/10.1016/j.patcog.2023.110183"),
        ref("BLUFS", "Bi-level unsupervised feature selection with ℓ<sub>2,0</sub>-norm", "J. Liu, X. Ju, X. Xiu, W. Liu. <i>Pattern Recognition</i> 181, 114687, 2027.", "https://doi.org/10.1016/j.patcog.2026.114687"),
    ]),
    section("Supervised methods", [
        ref("Fisher", "Generalized Fisher Score for Feature Selection", "Q. Gu, Z. Li, J. Han. <i>UAI</i>, 2011.", "https://arxiv.org/abs/1202.3725"),
        ref("MutualInfo", "Estimating mutual information", "A. Kraskov, H. St&ouml;gbauer, P. Grassberger. <i>Physical Review E</i> 69:066138, 2004.", "https://doi.org/10.1103/PhysRevE.69.066138"),
        ref("MutualInfo", "Mutual Information between Discrete and Continuous Data Sets", "B. C. Ross. <i>PLoS ONE</i> 9(2):e87357, 2014.", "https://doi.org/10.1371/journal.pone.0087357"),
        ref("RandomForest", "Random Forests", "L. Breiman. <i>Machine Learning</i> 45:5&ndash;32, 2001.", "https://doi.org/10.1023/A:1010933404324"),
        ref("ReliefF", "Estimating attributes: Analysis and extensions of RELIEF", "I. Kononenko. <i>ECML</i>, 1994, 171&ndash;182.", "https://doi.org/10.1007/3-540-57868-4_57"),
        ref("ReliefF", "Benchmarking relief-based feature selection methods for bioinformatics data mining", "R. J. Urbanowicz, R. S. Olson, P. Schmitt, M. Meeker, J. H. Moore. <i>Journal of Biomedical Informatics</i> 85:168&ndash;188, 2018. The skrebate implementation.", "https://doi.org/10.1016/j.jbi.2018.07.015"),
        ref("mRMR", "Feature selection based on mutual information criteria of max-dependency, max-relevance, and min-redundancy", "H. Peng, F. Long, C. Ding. <i>IEEE TPAMI</i> 27(8):1226&ndash;1238, 2005.", "https://doi.org/10.1109/TPAMI.2005.159"),
        ref("STG", "Feature Selection using Stochastic Gates", "Y. Yamada, O. Lindenbaum, S. Negahban, Y. Kluger. <i>ICML</i>, PMLR 119:10648&ndash;10659, 2020.", "https://proceedings.mlr.press/v119/yamada20a.html"),
        ref("LassoNet", "LassoNet: A Neural Network with Feature Sparsity", "I. Lemhadri, F. Ruan, L. Abraham, R. Tibshirani. <i>Journal of Machine Learning Research</i> 22(127):1&ndash;29, 2021.", "https://www.jmlr.org/papers/v22/20-848.html"),
        ref("HSICLasso", "High-Dimensional Feature Selection by Feature-Wise Kernelized Lasso", "M. Yamada, W. Jitkrittum, L. Sigal, E. P. Xing, M. Sugiyama. <i>Neural Computation</i> 26(1):185&ndash;207, 2014.", "https://doi.org/10.1162/NECO_a_00537"),
        ref("HSICLasso", "Block HSIC Lasso: model-free biomarker detection for ultra-high dimensional data", "H. Climente-Gonz&aacute;lez, C.-A. Azencott, S. Kaski, M. Yamada. <i>Bioinformatics</i> 35(14):i427&ndash;i435, 2019.", "https://doi.org/10.1093/bioinformatics/btz333"),
        ref("GiniDC", "A new Gini correlation between quantitative and qualitative variables", "X. Dang, D. Nguyen, Y. Chen, J. Zhang. <i>Scandinavian Journal of Statistics</i> 48(4):1314&ndash;1343, 2021.", "https://doi.org/10.1111/sjos.12490"),
        ref("GiniDC", "Grouped feature screening for ultrahigh-dimensional classification via Gini distance correlation", "Y. Sang, X. Dang. <i>Journal of Multivariate Analysis</i> 204:105360, 2024.", "https://doi.org/10.1016/j.jmva.2024.105360"),
        ref("KFilter", "The fused Kolmogorov filter: A nonparametric model-free screening method", "Q. Mai, H. Zou. <i>Annals of Statistics</i> 43(4):1471&ndash;1497, 2015.", "https://doi.org/10.1214/14-AOS1303"),
        ref("KFilter", "The Kolmogorov filter for variable screening in high-dimensional binary classification", "Q. Mai, H. Zou. <i>Biometrika</i> 100(1):229&ndash;234, 2013.", "https://doi.org/10.1093/biomet/ass062"),
    ]),
])

# ------------------------------------------------------------------------------------------ citation
BIB_FSEVAL = """@article{DBLP:journals/corr/abs-2604-18227,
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
}"""
BIB_MARS = """@misc{rajabinasab2026mars,
  title         = {{MARS:} Magnitude-Aware Rank Statistics},
  author        = {Muhammad Rajabinasab and Afsaneh M. Nejad and Arthur Zimek},
  year          = {2026},
  eprint        = {2605.23563},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2605.23563}
}"""
CITATION = f"""
      <h2>FSEVAL</h2>
      <p>If FSEVAL or this dashboard is useful for your research, please cite:</p>
      {code(BIB_FSEVAL)}
      <h2>MARS</h2>
      <p>If you use the MARS critical difference diagrams, please also cite:</p>
      {code(BIB_MARS)}
      <p>The methods and metrics of the benchmark are listed with their references on the
      <a href="/references.html">references page</a>.</p>
"""

PAGES = {
    'about': ('About FSEVAL', 'About', 'A reproducible benchmark and dashboard for feature selection methods, developed at the University of Southern Denmark.', ABOUT),
    'benchmarking': ('Benchmarking with FSEVAL', 'Library', 'Evaluate feature selection methods reproducibly, with the built-in methods of the benchmark or your own, and load the results into the dashboard.', BENCHMARKING),
    'documentation': ('Dashboard documentation', 'Guide', 'Views, controls, panels, statistics and file formats of the dashboard.', DOCUMENTATION),
    'downloads': ('Downloads', 'Resources', 'The datasets and result files of the benchmark.', DOWNLOADS),
    'references': ('References', 'Literature', 'The methods, metrics, statistics and datasets used in the benchmark.', REFERENCES),
    'citation': ('Cite FSEVAL', 'Citation', 'BibTeX entries for FSEVAL and the MARS statistics.', CITATION),
}

for name, (title, eyebrow, lead, body) in PAGES.items():
    with open(os.path.join(OUT, f'{name}.html'), 'w', encoding='utf-8', newline='\n') as f:
        f.write(page(name, title, eyebrow, lead, body))
    print('wrote', name)
