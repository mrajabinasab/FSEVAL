"""FSEVAL dashboard: benchmark results of feature selection methods, evaluated with FSEVAL.

Result files are read from resources/unsupervised/ and resources/supervised/ (files placed directly in
resources/ appear in the "All methods" view only). Imported files are added to every view for the session.
Statistics are computed on demand with the MARS engine (mars.py, an unchanged copy).
"""
import base64
import dataclasses
import io
import os
import re
import time
import uuid

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import colors as mcolors
from matplotlib.lines import Line2D
from matplotlib.text import Text
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np
import pandas as pd
import plotly.graph_objs as go
from dash import Dash, dcc, html, Input, Output, State
from dash.exceptions import PreventUpdate
from flask import send_from_directory

import mars  # MARS engine: ranks, Nemenyi/MARS CD, Wilcoxon-Holm, CD diagrams

# Scripts for the static pages only (they would clash with the Dash callbacks).
app = Dash(__name__, title="FSEVAL · Feature Selection Evaluation", update_title=None,
           assets_ignore=r'static-.*\.js')
server = app.server

# The theme is set on <html> before the first paint, from the same key the static pages use.
THEME_SCRIPT = """<script>(function(){try{var t=localStorage.getItem('fseval-theme');
if(t!=='dark'&&t!=='light'){t=(window.matchMedia&&window.matchMedia('(prefers-color-scheme: dark)').matches)?'dark':'light';}
document.documentElement.setAttribute('data-theme',t);}catch(e){document.documentElement.setAttribute('data-theme','light');}})();</script>"""
app.index_string = """<!DOCTYPE html>
<html lang="en">
<head>
""" + THEME_SCRIPT + """
{%metas%}
<title>{%title%}</title>
{%favicon%}
<link rel="icon" type="image/svg+xml" href="/assets/favicon.svg">
<link rel="apple-touch-icon" href="/assets/apple-touch-icon.png">
{%css%}
</head>
<body>
{%app_entry%}
<footer>{%config%}{%scripts%}{%renderer%}</footer>
</body>
</html>"""

STATIC_PAGES = ['about', 'citation', 'documentation', 'benchmarking', 'downloads', 'references']


def _static_page(name):
    return lambda: send_from_directory('.', f'{name}.html')


for _page in STATIC_PAGES:
    server.add_url_rule(f'/{_page}.html', f'page_{_page}', _static_page(_page))


@server.route('/random/')
@server.route('/random/index.html')
def serve_random_dir():
    return send_from_directory('random', 'index.html')


@server.route('/random/<path:filename>')
def serve_random_assets(filename):
    return send_from_directory('random', filename)


@server.route('/map/')
@server.route('/map/index.html')
def serve_map_dir():
    return send_from_directory('map', 'index.html')


@server.route('/map/<path:filename>')
def serve_map_assets(filename):
    return send_from_directory('map', filename)


@server.route('/files/<path:filename>')
def download_file(filename):
    return send_from_directory('files', filename, as_attachment=True)


# =================================================================================================
# Configuration
# =================================================================================================
RESOURCES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'resources')  # any working folder
# View -> folders of resources/ it shows ('' = files directly in resources/).
VIEWS = {
    'all': {'label': 'All methods', 'folders': ('', 'unsupervised', 'supervised')},
    'unsupervised': {'label': 'Unsupervised', 'folders': ('unsupervised',)},
    'supervised': {'label': 'Supervised', 'folders': ('supervised',)},
}
FOLDERS = ('', 'unsupervised', 'supervised')

BENCHMARK_METRICS = ['CLSACC', 'NMI', 'ACC', 'AUC', 'MAP']
RETIRED_METRICS = {'AAD'}  # written by FSEVAL < 1.4 (replaced by MAP); its files are ignored
METRIC_NAMES = {
    'CLSACC': 'Clustering accuracy', 'NMI': 'Normalized mutual information', 'ACC': 'Classification accuracy',
    'AUC': 'Area under the ROC curve', 'MAP': 'Mean angular preservation',
}
LOWER_IS_BETTER = set()  # all current metrics are higher-is-better
SUPERVISED_METRICS = {'ACC', 'AUC'}

CLASSIFIER_LABELS = {
    'MEAN': 'Mean of 5 classifiers',
    'RANDOMFOREST': 'Random Forest', 'SVM': 'SVM', 'KNN': 'KNN', 'XGBOOST': 'XGBoost', 'DECISIONTREE': 'Decision Tree',
}
MEAN_CLASSIFIER = 'MEAN'  # ACC/AUC averaged over FSEVAL's five default classifiers (files without a classifier)
SINGLE_CLASSIFIERS = [c for c in CLASSIFIER_LABELS if c != MEAN_CLASSIFIER]
DEFAULT_CLASSIFIER = 'RANDOMFOREST'

# Critical difference diagrams (MARS engine)
CD_ALPHA = 0.05
STANDARD_TESTS = {'nemenyi': 'Nemenyi', 'holm': 'Wilcoxon-Holm'}
CD_COLOR_MODE = 'color'

PERCENTAGE_RANGES = {
    '10Percent': {'label': '0.5% to 10%', 'cols': [str(np.round(p, 3)) for p in np.arange(0.005, 0.1001, 0.005)]},
    '100Percent': {'label': '5% to 100%', 'cols': [str(np.round(p, 2)) for p in np.arange(0.05, 1.001, 0.05)]},
}

# Display order of the benchmark methods (others follow alphabetically).
BENCHMARK_METHODS = ['Variance', 'Correlation', 'Laplacian', 'Random', 'VCSDFS', 'LIDFS', 'MCFS', 'SCFS', 'SOGFS',
                     'LLSRFS', 'BLUFS', 'Fisher', 'MutualInfo', 'RandomForest', 'ReliefF', 'mRMR', 'STG', 'LassoNet',
                     'HSICLasso', 'GiniDC', 'KFilter']

# Method colours: mid-luminance, distinguishable on light and dark backgrounds and in print.
PALETTE = ['#4E79A7', '#F28E2B', '#E15759', '#59A14F', '#B07AA1', '#76B7B2', '#EDC948', '#FF9DA7', '#9C755F',
           '#7F7F7F', '#1F77B4', '#D62728', '#2CA02C', '#9467BD', '#17BECF', '#BCBD22', '#E377C2', '#8C564B']
PLOTLY_MARKERS = ['circle', 'square', 'diamond', 'triangle-up', 'triangle-down', 'pentagon', 'hexagon', 'star',
                  'cross', 'x', 'triangle-left', 'triangle-right', 'hourglass', 'bowtie']
MPL_MARKERS = ['o', 's', 'D', '^', 'v', 'p', 'h', '*', 'P', 'X', '<', '>', 'd', '8']
MPL_DASHES = ['-', (0, (4, 1.6)), (0, (1, 1.2)), (0, (5, 1.5, 1, 1.5))]

THEMES = {
    'light': {'text': '#0f172a', 'muted': '#64748b', 'grid': 'rgba(100,116,139,0.16)', 'axis': '#cbd5e1',
              'hover_bg': '#ffffff', 'hover_border': '#e3e8ef', 'accent': '#4f46e5', 'band': 0.16},
    'dark': {'text': '#e6eaf2', 'muted': '#8b97ab', 'grid': 'rgba(139,151,171,0.14)', 'axis': '#2d3a52',
             'hover_bg': '#111827', 'hover_border': '#2d3a52', 'accent': '#818cf8', 'band': 0.22},
}
UI_FONT = 'Inter, ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif'
GRAPH_CONFIG = {'displaylogo': False, 'responsive': True,
                'modeBarButtonsToRemove': ['lasso2d', 'select2d', 'autoScale2d', 'toggleSpikelines']}

# Figure geometry in pixels. Figures grow with their content, so any number of methods fits: the plot area keeps
# its size and the legend rows (below the plot) or the bars add height. Legend rows are estimated from the method
# names at a conservative plot width; on narrower screens Plotly's automatic margins make room.
TOOLBAR_PX = 34                       # top margin: the figure toolbar sits above the plot area, not on the data
AXIS_PX = 62                          # below the plot area: tick labels and axis title
LEGEND_ROW_PX = 22
LINE_PLOT_PX, RUNTIME_PLOT_PX = 400, 320
BAR_PX = 22                           # per bar of the stability chart
FULL_WIDTH_PX, HALF_WIDTH_PX = 1100, 500   # plot widths of a full-width and a half-width card on a laptop screen
PLOTLY_DASHES = ['solid', 'dash', 'dot', 'dashdot']


# =================================================================================================
# Result files
# =================================================================================================
# FSEVAL >= 1.3 file names:
#   {method}_{metric}_{range}_{signature}.csv               (ACC/AUC: mean of the five default classifiers)
#   {method}_{metric}_Stability_{range}_{signature}.csv
#   {method}_{classifier}_{metric}_{range}_{signature}.csv
# With a custom classifier (FSEVAL.run(classifier=...)), ACC/AUC signatures end in _{Class}-{hash8}; the classifier
# is then identified by that tag, and its per-classifier and averaged files hold the same values.
# Custom metrics (FSEVAL.run(custom_metrics={name: f})) use the plain RS signature: {method}_{name}_{range}_RS{seed}.csv.
# Their name is the last part before the range, so a custom metric name must not contain '_'. They are taken as
# higher-is-better, like every built-in metric.
CUSTOM_CLASSIFIER_TAG = r'[A-Za-z_]\w*-[0-9a-f]{8}'
RESULT_PATTERN = re.compile(
    r'^(?P<head>.+?)'
    r'_(?P<metric>' + '|'.join(BENCHMARK_METRICS) + r'|[A-Za-z0-9]+)'
    r'(?P<stab>_Stability)?'
    r'_(?P<rng>10Percent|100Percent)'
    r'_(?P<sig>SI\d+_CV\d+_RS\d+|USI\d+_RS\d+|RS\d+)'
    r'(?:_(?P<tag>' + CUSTOM_CLASSIFIER_TAG + r'))?\.csv$'
)
RUNTIME_FILES = {'time_analysis_features.csv': 'features', 'time_analysis_instances.csv': 'instances'}


def metric_key(metric, clf):
    """Internal metric key: ACC/AUC are stored per classifier as 'ACC@RANDOMFOREST'."""
    return f"{metric}@{clf}" if metric in SUPERVISED_METRICS else metric


def classifier_label(clf):
    """Display name: the default classifiers by name, a custom one as 'Class (hash)'."""
    if clf in CLASSIFIER_LABELS:
        return CLASSIFIER_LABELS[clf]
    cls, _, digest = str(clf).rpartition('-')
    return f"{cls} ({digest})" if cls else str(clf)


def metric_label(metric, clf):
    return f"{metric} ({classifier_label(clf)})" if metric in SUPERVISED_METRICS else metric


def parse_result_filename(fname):
    """Return (data key, signature) for a usable result file, else None.
    ACC/AUC files averaged over the default classifiers are keyed by the MEAN classifier.
    Files of a custom classifier are keyed by its tag (per-classifier and averaged file alike)."""
    m = RESULT_PATTERN.match(fname)
    if not m:
        return None
    head, metric, tag = m['head'], m['metric'], m['tag']
    if metric in RETIRED_METRICS or (metric not in BENCHMARK_METRICS and not m['sig'].startswith('RS')):
        return None  # custom metrics only come with the RS signature
    if metric not in SUPERVISED_METRICS:
        if tag:
            return None
        method, clf = head, None
    elif tag:
        cls = tag.rsplit('-', 1)[0]
        method = head[:-len(cls) - 1] if head.endswith('_' + cls) else head
        clf = tag
    else:
        method, _, clf = head.rpartition('_')
        if not method or clf not in SINGLE_CLASSIFIERS:
            method, clf = head, MEAN_CLASSIFIER
    if not method:
        return None
    mkey = metric_key(metric, clf)
    if m['stab']:
        mkey = f"Stability_{mkey}"
    sig = f"{m['sig']}_{tag}" if tag else m['sig']
    return f"{method}|{mkey}|{m['rng']}", sig


# pandas < 3 reads many floats one ulp off unless asked for round-trip parsing; pandas 3 is exact.
_EXACT_CSV = {} if int(pd.__version__.split(".")[0]) >= 3 else {"float_precision": "round_trip"}


def read_result_csv(source):
    df = pd.read_csv(source, **_EXACT_CSV)  # exact values for the statistics
    df.columns = [str(c).strip() for c in df.columns]
    return df.to_dict('records')


def read_runtime_csv(source):
    df = pd.read_csv(source, **_EXACT_CSV)
    df.columns = [str(c).strip() for c in df.columns]
    if 'Method' not in df.columns:
        raise ValueError("runtime files need a Method column")
    return df.set_index('Method').to_dict('index')


def load_folder(folder):
    """Result records, their file times and runtime tables of one folder of resources/."""
    path = os.path.join(RESOURCES_DIR, folder)
    data, mtimes, runtime = {}, {}, {'features': {}, 'instances': {}}
    if not os.path.isdir(path):
        return data, mtimes, runtime
    files = [f for f in os.listdir(path) if os.path.isfile(os.path.join(path, f))]
    # Newest files first: if several runs (signatures) exist for one key, the latest wins.
    files.sort(key=lambda f: os.path.getmtime(os.path.join(path, f)), reverse=True)
    for f in files:
        full = os.path.join(path, f)
        if f in RUNTIME_FILES:
            runtime[RUNTIME_FILES[f]] = read_runtime_csv(full)
            continue
        parsed = parse_result_filename(f)
        if parsed is None:
            continue
        key, sig = parsed
        if key in data:
            print(f"WARNING: {os.path.join(folder, f)} ignored, a newer file for {key} was loaded")
            continue
        data[key], mtimes[key] = read_result_csv(full), os.path.getmtime(full)
    return data, mtimes, runtime


def build_views():
    """Data and runtimes of every view; a method in several folders keeps its newest file."""
    folders = {f: load_folder(f) for f in FOLDERS}
    data, runtime = {}, {}
    for view, spec in VIEWS.items():
        merged, newest = {}, {}
        rt = {'features': {}, 'instances': {}}
        for f in spec['folders']:
            d, mt, r = folders[f]
            for k, v in d.items():
                if k not in merged or mt[k] > newest[k]:
                    merged[k], newest[k] = v, mt[k]
            for rtype in rt:
                rt[rtype].update(r[rtype])
        data[view], runtime[view] = merged, rt
    return data, runtime


VIEW_DATA, VIEW_RUNTIME = build_views()


def methods_in(data):
    return {k.split('|')[0] for k in data if k.count('|') == 2}


# =================================================================================================
# Sessions (imported files)
# =================================================================================================
CUSTOM_DATA_SERVER = {}
SESSION_TTL_SECONDS = 24 * 60 * 60


def new_session_state():
    session_id = uuid.uuid4().hex
    CUSTOM_DATA_SERVER[session_id] = {'data': {}, 'last_seen': time.time()}
    return {'session_id': session_id, 'version': 0}


def get_session_id(custom):
    if isinstance(custom, dict) and custom.get('session_id'):
        session_id = custom['session_id']
        CUSTOM_DATA_SERVER.setdefault(session_id, {'data': {}, 'last_seen': time.time()})['last_seen'] = time.time()
    else:
        session_id = uuid.uuid4().hex
        CUSTOM_DATA_SERVER[session_id] = {'data': {}, 'last_seen': time.time()}
    cleanup_sessions(session_id)
    return session_id


def get_session_data(custom):
    return CUSTOM_DATA_SERVER[get_session_id(custom)]['data']


def cleanup_sessions(active_session_id=None):
    now = time.time()
    for sid in [s for s, p in CUSTOM_DATA_SERVER.items()
                if s != active_session_id and now - p.get('last_seen', now) > SESSION_TTL_SECONDS]:
        CUSTOM_DATA_SERVER.pop(sid, None)


IMPORT_SCOPES = {'both': 'Both groups', 'unsupervised': 'Unsupervised', 'supervised': 'Supervised'}


def get_session_scopes(custom):
    """Group of each imported method ('both', 'unsupervised' or 'supervised'), chosen when it was imported."""
    return CUSTOM_DATA_SERVER[get_session_id(custom)].setdefault('scopes', {})


def imported_in_view(method, view, scopes):
    """All methods shows every import; a group view shows imports of that group and of both groups."""
    return (view or 'all') == 'all' or scopes.get(method, 'both') in ('both', view)


def imported_results(view, custom):
    scopes = get_session_scopes(custom)
    return {k: v for k, v in get_session_data(custom).items()
            if not k.startswith('custom_runtime_') and imported_in_view(k.split('|')[0], view, scopes)}


def view_data(view, custom):
    """Results of a view plus the session's imported results of that view."""
    return {**VIEW_DATA.get(view or 'all', {}), **imported_results(view, custom)}


def imported_runtime(rtype, view, custom):
    scopes = get_session_scopes(custom)
    return {m: v for m, v in get_session_data(custom).get(f'custom_runtime_{rtype}', {}).items()
            if imported_in_view(m, view, scopes)}


def get_filtered_data(metric, rng, exclusion, custom, clf=DEFAULT_CLASSIFIER, view='all'):
    full = view_data(view, custom)
    ex_methods = set((exclusion or {}).get('methods', []))
    mkey = metric_key(metric, clf or DEFAULT_CLASSIFIER)
    perf_keys, stability_keys = [], []
    for k in full:
        parts = k.split('|')
        if len(parts) != 3:
            continue
        method, key_metric, key_rng = parts
        if method in ex_methods or key_rng != rng:
            continue
        if key_metric == mkey:
            perf_keys.append(k)
        elif key_metric == f"Stability_{mkey}":
            stability_keys.append(k)
    return full, perf_keys, stability_keys


def get_effective_runtime_data(rtype, exclusion, custom, view='all'):
    merged = {**VIEW_RUNTIME.get(view or 'all', {}).get(rtype, {}), **imported_runtime(rtype, view, custom)}
    excluded = set((exclusion or {}).get('methods', []))
    filtered = {m: v for m, v in merged.items() if m not in excluded}
    if not filtered:
        return pd.DataFrame()
    return pd.DataFrame.from_dict(filtered, orient='index').reset_index(names='Method')


def datasets_in(data):
    return {str(r['Dataset']).strip() for recs in data.values() if isinstance(recs, list)
            for r in recs if isinstance(r, dict) and r.get('Dataset') is not None}


VIEW_ITEMS = {view: (datasets_in(d), methods_in(d) | set(VIEW_RUNTIME[view]['features'])
                     | set(VIEW_RUNTIME[view]['instances'])) for view, d in VIEW_DATA.items()}


def view_items(view, custom):
    """Datasets and methods of a view, the session's imported results included."""
    datasets, methods = VIEW_ITEMS.get(view or 'all', (set(), set()))
    results = imported_results(view, custom)
    runtime = set().union(*(imported_runtime(r, view, custom) for r in RUNTIME_FILES.values()))
    return datasets | datasets_in(results), methods | methods_in(results) | runtime


def active_exclusion(exclusion, view, custom):
    """The excluded datasets and methods that the view contains; the others have no effect there."""
    datasets, methods = view_items(view, custom)
    excl = exclusion or {}
    return ([d for d in excl.get('datasets', []) if d in datasets],
            [m for m in excl.get('methods', []) if m in methods])


def exclusion_text(exclusion, view, custom):
    """'Excluded: colon, SOGFS' for notes and exports, '' when nothing in the view is excluded."""
    ds, me = active_exclusion(exclusion, view, custom)
    return f"Excluded: {', '.join(ds + me)}" if ds or me else ''


def metric_ranges(view, custom):
    """{metric: ranges} of the performance results of a view, imported results included."""
    found = {}
    for k in view_data(view, custom):
        parts = k.split('|')
        if len(parts) == 3 and not parts[1].startswith('Stability_'):
            found.setdefault(parts[1].split('@')[0], set()).add(parts[2])
    return found


def metric_order(metrics):
    """Built-in metrics in their fixed order, then custom ones."""
    return [m for m in BENCHMARK_METRICS if m in metrics] + sorted(set(metrics) - set(BENCHMARK_METRICS))


def classifier_options(data):
    """Classifiers that have result files: the default ones (default classifier included), then custom ones."""
    found = {k.split('|')[1].split('@')[1] for k in data if k.count('|') == 2 and '@' in k.split('|')[1]}
    found.add(DEFAULT_CLASSIFIER)
    ordered = [c for c in CLASSIFIER_LABELS if c in found] + sorted(found - set(CLASSIFIER_LABELS))
    return [{'label': classifier_label(c), 'value': c} for c in ordered]


# =================================================================================================
# Method styles: fixed per method across views and figures
# =================================================================================================
def ordered_methods(methods):
    methods = set(methods)
    ordered = [m for m in BENCHMARK_METHODS if m in methods]
    return ordered + sorted(methods - set(ordered))


_KNOWN_METHODS = {}


def known_methods():
    """Methods of the installed results (computed once per result set) plus the benchmark's."""
    data = VIEW_DATA['all']
    if id(data) not in _KNOWN_METHODS:
        _KNOWN_METHODS.clear()
        _KNOWN_METHODS[id(data)] = methods_in(data) | set(BENCHMARK_METHODS)
    return _KNOWN_METHODS[id(data)]


def method_index(method, custom=None):
    """Position of a method among all known methods (benchmark order, then imported ones)."""
    universe = ordered_methods(known_methods() | methods_in(get_session_data(custom) if custom is not None else {})
                               | {method})
    return universe.index(method)


def method_style(method, custom=None):
    """Colour, marker and line style of a method, the same in every view and figure. Past the palette's 18 colours
    the line style changes too, so colour, marker and line style together tell many methods apart."""
    i = method_index(method, custom)
    cycle = i // len(PALETTE)
    return {'color': PALETTE[i % len(PALETTE)], 'marker': PLOTLY_MARKERS[i % len(PLOTLY_MARKERS)],
            'mpl_marker': MPL_MARKERS[i % len(MPL_MARKERS)], 'dash': MPL_DASHES[cycle % len(MPL_DASHES)],
            'plotly_dash': PLOTLY_DASHES[cycle % len(PLOTLY_DASHES)]}


def lighten(color, amount):
    r, g, b = mcolors.to_rgb(color)
    return mcolors.to_hex((r + (1 - r) * amount, g + (1 - g) * amount, b + (1 - b) * amount))


def screen_color(color, theme):
    """Method colour on screen: slightly lighter on the dark background."""
    return lighten(color, 0.18) if theme == 'dark' else color


def rgba(color, alpha):
    r, g, b = mcolors.to_rgb(color)
    return f'rgba({int(r * 255)},{int(g * 255)},{int(b * 255)},{alpha})'


# =================================================================================================
# Plotly theming
# =================================================================================================
def theme_of(theme):
    return THEMES['dark' if theme == 'dark' else 'light']


def themed(fig, theme, **layout):
    """Transparent backgrounds (the card shows through), theme colours for text, axes, grid and hover."""
    t = theme_of(theme)
    axis = dict(showgrid=True, gridcolor=t['grid'], zeroline=False, linecolor=t['axis'], showline=True,
                tickfont=dict(color=t['muted'], size=12), title_font=dict(color=t['muted'], size=13),
                ticks='outside', tickcolor=t['axis'], ticklen=4)
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        font=dict(family=UI_FONT, color=t['text'], size=13),
        hoverlabel=dict(bgcolor=t['hover_bg'], bordercolor=t['hover_border'], font=dict(color=t['text'], family=UI_FONT)),
        legend=dict(bgcolor='rgba(0,0,0,0)', font=dict(color=t['text'], size=12.5)),
        modebar=dict(bgcolor='rgba(0,0,0,0)', color=t['muted'], activecolor=t['accent']),
        margin=dict(l=60, r=24, t=16, b=56),
        xaxis=axis, yaxis=axis,
    )
    fig.update_layout(**layout)
    return fig


def legend_rows(names, width_px, font_px=12.5):
    """Rows of a horizontal legend: entries (text, symbol and gap) wrapped at the plot width."""
    rows, used = 1, 0.0
    for name in names:
        w = 0.6 * font_px * len(str(name)) + 46
        if used and used + w > width_px:
            rows, used = rows + 1, 0.0
        used += w
    return rows


def sized_legend(fig, names, plot_px, width_px, theme):
    """Legend in rows below the axis title; returns the figure height in pixels. Plotly's automatic margins make
    room for the legend; the height estimated here is corrected in the browser for the real screen width."""
    t = theme_of(theme)
    legend_px = legend_rows(names, width_px) * LEGEND_ROW_PX + 6 if len(names) > 1 else 0
    fig.update_layout(
        showlegend=len(names) > 1,
        meta={'fit': {'top': TOOLBAR_PX, 'plot': plot_px}},  # assets/fseval-figures.js refits to the real width
        legend=dict(orientation='h', xanchor='center', x=0.5, yanchor='top', y=-AXIS_PX / plot_px,
                    maxheight=10000,  # in pixels: never a scrolling legend (Plotly's default: half the figure)
                    font=dict(color=t['text'], size=12.5), bgcolor='rgba(0,0,0,0)'),
        margin=dict(l=64, r=20, t=TOOLBAR_PX, b=AXIS_PX))
    return TOOLBAR_PX + plot_px + AXIS_PX + legend_px


def graph_style(height_px):
    return {'height': f'{int(height_px)}px'}


def empty_figure(theme, message, height=None):
    fig = go.Figure()
    themed(fig, theme, xaxis=dict(visible=False), yaxis=dict(visible=False), margin=dict(l=0, r=0, t=0, b=0),
           annotations=[dict(text=message, showarrow=False, xref='paper', yref='paper', x=0.5, y=0.5,
                             font=dict(color=theme_of(theme)['muted'], size=14))])
    if height:
        fig.update_layout(height=height)
    return fig


def empty_state(title, text):
    return html.Div(className='empty-state', children=[html.Div([html.Strong(title), html.Span(text)])])


# =================================================================================================
# Publication figures (PDF): Times New Roman, 9 pt and larger, sized for print
# =================================================================================================
PUB_FONTS = ['Times New Roman', 'Liberation Serif', 'TeX Gyre Termes', 'Nimbus Roman', 'Times', 'DejaVu Serif']
PUB_FONT_SIZE = 9
PUB_WIDTH = 6.5        # inches: full text width
PUB_WIDTH_SMALL = 3.3  # inches: one column
PUB_RC = {
    'font.family': 'serif', 'font.serif': PUB_FONTS, 'mathtext.fontset': 'stix',
    'font.size': PUB_FONT_SIZE, 'axes.labelsize': PUB_FONT_SIZE, 'axes.titlesize': PUB_FONT_SIZE,
    'xtick.labelsize': PUB_FONT_SIZE, 'ytick.labelsize': PUB_FONT_SIZE, 'legend.fontsize': PUB_FONT_SIZE,
    'legend.title_fontsize': PUB_FONT_SIZE, 'text.color': 'black', 'axes.labelcolor': 'black',
    'xtick.color': 'black', 'ytick.color': 'black', 'axes.edgecolor': 'black',
    'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.minor.width': 0.4,
    'ytick.minor.width': 0.4, 'xtick.major.size': 3, 'ytick.major.size': 3, 'xtick.minor.size': 1.6,
    'ytick.minor.size': 1.6, 'xtick.direction': 'out', 'ytick.direction': 'out',
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': False,
    'lines.linewidth': 1.1, 'lines.markersize': 3.6, 'legend.frameon': False, 'legend.handlelength': 2.6,
    'legend.handletextpad': 0.5, 'legend.columnspacing': 1.4, 'legend.borderaxespad': 0.2,
    'figure.facecolor': 'white', 'axes.facecolor': 'white', 'savefig.facecolor': 'white',
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02,
}
PUB_GRID = dict(color='#d9d9d9', linewidth=0.5, linestyle='-')


def _text_width_in(fig, text):
    t = fig.text(0, 0, text, fontsize=PUB_FONT_SIZE)
    w = t.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi
    t.remove()
    return w


def _pdf_bytes(fig, note=''):
    """Saved at the exact figure size (constrained layout fills it), fonts embedded as TrueType.
    note (e.g. the exclusions) goes into the PDF's Subject field, not into the figure."""
    buf = io.BytesIO()
    fig.savefig(buf, format='pdf', bbox_inches=None, metadata={'Subject': note} if note else None)
    plt.close(fig)
    return buf.getvalue()


def _power_of_ten(values):
    """Exponent e such that values / 10**e have one to three integer digits (0 if not needed)."""
    top = max(abs(v) for v in values) if values else 0.0
    if top == 0:
        return 0
    e = int(np.floor(np.log10(top)))
    return e if (e < -2 or e > 3) else 0


def publication_curves(series, x_vals, xlabel, ylabel, logy=False, xfmt=None, custom=None, note=''):
    """Curves of several methods; series: list of (method, y, band or None). Full text width (6.5 in);
    the legend below takes as many columns as fit and the figure grows by its rows, so the axes keep their
    size for any number of methods. Colour, marker and (beyond the palette) dash pattern differ per method."""
    with matplotlib.rc_context(PUB_RC):
        probe = plt.figure()
        item = max(_text_width_in(probe, m) for m, _, _ in series) + 0.5   # handle, gap and spacing (inches)
        plt.close(probe)
        ncol = max(1, min(len(series), int((PUB_WIDTH - 0.1) // item)))
        rows = int(np.ceil(len(series) / ncol))
        ncol = int(np.ceil(len(series) / rows))  # balanced rows
        height = 2.45 + 0.2 + rows * PUB_FONT_SIZE * 1.5 / 72
        fig, ax = plt.subplots(figsize=(PUB_WIDTH, height), layout='constrained')
        fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02)
        every = max(1, int(np.ceil(len(x_vals) / 10)))
        handles, labels = [], []
        for method, y, band in series:
            st = method_style(method, custom)
            if band is not None:
                ax.fill_between(x_vals, y - band, y + band, color=st['color'], alpha=0.16, linewidth=0, zorder=1)
            (line,) = ax.plot(x_vals, y, color=st['color'], linestyle=st['dash'], marker=st['mpl_marker'],
                              markevery=every, markersize=3.6, markeredgewidth=0.5, markerfacecolor=st['color'],
                              markeredgecolor='white', zorder=3)
            handles.append(line)
            labels.append(method)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        if logy:
            ax.set_yscale('log')
        else:
            ax.yaxis.set_major_locator(MaxNLocator(6))
        if xfmt:
            ax.xaxis.set_major_formatter(FuncFormatter(xfmt))
        ax.margins(x=0.01)
        ax.grid(axis='y', which='major', **PUB_GRID)
        ax.set_axisbelow(True)
        fig.legend(handles, labels, loc='outside lower center', ncol=ncol)
        return _pdf_bytes(fig, note)


def publication_bars(methods, values, xlabel, custom=None, note=''):
    """Horizontal bars, best on top, one column wide (3.3 in); the height grows with the number of methods, and
    the width with long method names (up to the text width, 6.5 in) so the bars keep at least 2.1 in.
    Small values are shown scaled, with the power of ten in the axis label."""
    order = np.argsort(values)[::-1]
    methods = [methods[i] for i in order]
    e = _power_of_ten(values)
    vals = [values[i] / 10.0 ** e for i in order]
    if e:
        xlabel = f"{xlabel} ($\\times 10^{{{e}}}$)"
    with matplotlib.rc_context(PUB_RC):
        probe = plt.figure()
        names_w = max(_text_width_in(probe, m) for m in methods)
        plt.close(probe)
        width = min(PUB_WIDTH, max(PUB_WIDTH_SMALL, names_w + 0.15 + 2.1))
        height = 0.55 + 0.17 * len(methods)
        fig, ax = plt.subplots(figsize=(width, height), layout='constrained')
        fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02)
        y = np.arange(len(methods))
        ax.barh(y, vals, color=[method_style(m, custom)['color'] for m in methods], height=0.64, zorder=2)
        ax.set_yticks(y, methods)
        ax.invert_yaxis()
        ax.tick_params(axis='y', length=0)
        ax.spines['left'].set_visible(False)
        ax.axvline(0, color='black', linewidth=0.6, zorder=3)
        ax.set_xlabel(xlabel)
        ax.grid(axis='x', **PUB_GRID)
        ax.set_axisbelow(True)
        lo, hi = min(0.0, min(vals)), max(0.0, max(vals))
        span = (hi - lo) or 1.0
        for yi, v in zip(y, vals):
            ax.text(v + (span * 0.02 if v >= 0 else -span * 0.02), yi, f"{v:.2f}", va='center',
                    ha='left' if v >= 0 else 'right', fontsize=PUB_FONT_SIZE)
        ax.set_xlim(lo - (0.22 * span if lo < 0 else 0), hi + 0.22 * span)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        return _pdf_bytes(fig, note)


# =================================================================================================
# Statistics and critical difference diagrams
# =================================================================================================
_MEANS_CACHE = {}


def method_means(records, cols):
    """{dataset: mean over the subset sizes (and repetitions)} of one result file, finite values only. Computed
    per dataset exactly as the score table always has (same floating-point result), once per file and range."""
    key = (id(records), tuple(cols))
    hit = _MEANS_CACHE.get(key)
    if hit is not None and hit[0] is records:
        return hit[1]
    df = pd.DataFrame(records)
    means = {}
    present = [c for c in cols if c in df.columns]
    if 'Dataset' in df.columns and present:
        values = df[present].apply(pd.to_numeric, errors='coerce')  # once per file
        for ds, sub in values.groupby(df['Dataset'].astype(str).str.strip(), sort=False):
            val = sub.mean(axis=1).mean()
            if np.isfinite(val):
                means[ds] = val
    if len(_MEANS_CACHE) > 50000:
        _MEANS_CACHE.clear()
    _MEANS_CACHE[key] = (records, means)  # the records are kept, so their id cannot be reused while cached
    return means


def performance_matrix(full_data, keys, rng, excluded_ds):
    """Datasets x methods matrix of the mean value over the range, on the datasets every method has (methods may
    cover different datasets; the statistics need complete blocks)."""
    key_of = {k.split('|')[0]: k for k in keys}
    methods = sorted(key_of)
    cols = PERCENTAGE_RANGES[rng]['cols']
    excluded = {str(d).strip() for d in excluded_ds or []}
    means = {m: method_means(full_data[key_of[m]], cols) for m in methods}
    common = set.intersection(*(set(s) for s in means.values())) - excluded if methods else set()
    datasets = sorted(common)
    X = np.array([[means[m][d] for m in methods] for d in datasets], dtype=float).reshape(len(datasets), len(methods))
    return X, methods, datasets


def cd_analysis(X, methods, standard_test='nemenyi', alpha=CD_ALPHA):
    """Standard ranks and MARS, computed on demand with the MARS engine as in mars.run_analysis.
    X: datasets x methods, higher is better. There are no run-to-run deviations in the result files, so
    delta = 0 (the engine's 'auto' without runs)."""
    pivot = pd.DataFrame(X, columns=methods)
    R = mars.rank_matrix(X)
    std = {'scores': pd.Series(R.mean(axis=0), index=methods).sort_values(ascending=False),
           'test': standard_test, 'p_friedman': mars.friedman_p(pivot)}
    if standard_test == 'nemenyi':
        std.update(gate=True, cd=mars.cd_analytic(R, alpha), p_values=None)
    else:
        # Holm cliques follow the Friedman gate, as in the engine: without a significant Friedman test no pair
        # differs, so every pair is drawn as not significant (all methods joined by one bar).
        p_values = mars.wilcoxon_holm(pivot, alpha)
        gate = std['p_friedman'] < alpha
        if not gate:
            p_values = [[a, b, p, False] for a, b, p, _ in p_values]
        std.update(gate=gate, cd=None, p_values=p_values)
    U, P = mars.components(X, 0.0)
    gamma, are_u, are_p = mars.select_gamma(U, P)
    C = U * (1.0 + gamma * P)
    mrs = {'scores': pd.Series(C.mean(axis=0), index=methods).sort_values(ascending=False),
           'cd': mars.cd_analytic(C, alpha), 'gamma': gamma, 'are': (are_u, are_p)}
    return {'standard': std, 'mars': mrs, 'n_datasets': X.shape[0], 'n_methods': X.shape[1], 'alpha': alpha}


def cd_notes(res):
    """One line per diagram with the statistics behind it."""
    std, mrs, n, k, a = res['standard'], res['mars'], res['n_datasets'], res['n_methods'], res['alpha']
    total = res.get('n_total', n)
    size = (f"N = {n} of {total} datasets (those every method has)" if total > n else f"N = {n} datasets") + \
        f", k = {k} methods, \u03b1 = {a:g}"
    if std['test'] == 'nemenyi':
        note_std = f"Nemenyi CD = {std['cd']:.3f} · Friedman p = {std['p_friedman']:.2g} · {size}"
    elif std['gate']:
        note_std = (f"Friedman p = {std['p_friedman']:.2g} · cliques from pairwise Wilcoxon signed-rank tests "
                    f"with Holm correction · {size}")
    else:
        note_std = (f"Friedman p = {std['p_friedman']:.2g} \u2265 {a:g}: no significant differences, "
                    f"all methods joined · {size}")
    note_mars = (f"MARS CD = {mrs['cd']:.3f} · \u03b3 = {mrs['gamma']:.3f} (maximin ARE: "
                 f"{mrs['are'][0]:.2f} rank, {mrs['are'][1]:.2f} magnitude) · {size}")
    return note_std, note_mars


def _theme_cd(fig, theme):
    """Screen version of an engine diagram: black lines and text in the theme's text colour, label colours
    lightened on the dark background. The PDF downloads keep the engine's look."""
    fg = theme_of(theme)['text']
    for obj in fig.findobj(lambda a: isinstance(a, (Line2D, Text))):
        color = obj.get_color()
        if mcolors.to_hex(color) == '#000000':
            obj.set_color(fg)
        elif theme == 'dark':
            obj.set_color(lighten(color, 0.25))


CD_MAX_WIDTH = 7.0  # inches


def graph_ranks_fitted(scores, **kw):
    """The engine's CD diagram at its default width, widened in 0.2 in steps when the labels do not fit. Label
    widths depend on the installed fonts: without Times New Roman or a metric-compatible font (e.g. Liberation
    Serif), matplotlib falls back to the wider DejaVu Serif."""
    style = mars.STYLE
    while True:
        try:
            return mars.UnifiedPlotter.graph_ranks(scores.values, scores.index, style=style, **kw)
        except ValueError as err:
            if 'too narrow' not in str(err) or style.width >= CD_MAX_WIDTH:
                raise
            style = dataclasses.replace(style, width=round(style.width + 0.2, 1))


def render_cd(full_data, keys, metric, rng, excluded_ds, label, standard_test='nemenyi', fmt='png', dpi=300,
              theme=None, note=''):
    """Standard and MARS CD diagrams rendered to bytes (None without enough data), with their notes.
    theme=None gives the engine's print version; 'light'/'dark' a transparent screen version.
    Drawn inside an rc_context, since the engine sets matplotlib rcParams for its figure style."""
    empty = {'standard': None, 'mars': None, 'notes': ("No data", "No data")}
    if not keys:
        return empty
    X, methods, _ = performance_matrix(full_data, keys, rng, excluded_ds)
    n_total = len(datasets_of(full_data, keys, excluded_ds))
    if len(methods) < 2:
        return dict(empty, notes=("Needs at least 2 methods",) * 2)
    if X.shape[0] < 3:
        why = (f"Needs at least 3 datasets that every method has; {X.shape[0]} of {n_total} are shared. "
               "Excluding methods with few results helps.") if n_total >= 3 else "Needs at least 3 datasets"
        return dict(empty, notes=(why,) * 2)
    if metric in LOWER_IS_BETTER:
        X = -X
    res = dict(cd_analysis(X, methods, standard_test), n_total=n_total)
    out = {'notes': cd_notes(res)}
    with matplotlib.rc_context():
        for which in ('standard', 'mars'):
            part = res[which]
            kw = dict(cd=part['cd']) if part.get('cd') is not None else dict(p_values=part['p_values'])
            fig = graph_ranks_fitted(part['scores'], title="Standard" if which == 'standard' else "MARS",
                                     name=label or metric, color_mode=CD_COLOR_MODE, **kw)
            if theme:
                _theme_cd(fig, theme)
            buf = io.BytesIO()
            meta = {'Subject': note} if note and fmt == 'pdf' else None
            fig.savefig(buf, format=fmt, bbox_inches='tight', dpi=dpi, transparent=bool(theme), metadata=meta)
            plt.close(fig)
            out[which] = buf.getvalue()
    return out


# =================================================================================================
# Score table
# =================================================================================================
def score_table(rows, columns):
    """Score table in plain HTML. Cells hold '**v**' (best, bold) and '<u>v</u>' (second, underlined), the form
    the LaTeX export converts."""
    def cell(value):
        value = str(value)
        if value.startswith('**') and value.endswith('**'):
            return html.B(value[2:-2])
        if value.startswith('<u>') and value.endswith('</u>'):
            return html.U(value[3:-4])
        return value

    if not rows:
        return empty_state("No results", "There are no results for this selection.")
    head = html.Tr([html.Th(c) for c in columns])
    body = [html.Tr([html.Td(cell(r.get(c, ''))) for c in columns]) for r in rows]
    return html.Div(className='table-wrap',
                    children=html.Table(className='score-table', children=[html.Thead(head), html.Tbody(body)]))


def table_rows(full_data, perf_keys, datasets, methods, p_cols, lower_better):
    means = {}
    for k in perf_keys:
        for ds, val in method_means(full_data[k], p_cols).items():
            means[(k.split('|')[0], ds)] = val
    ranked = {}  # per dataset: its distinct values, best first
    for (_, ds), v in means.items():
        ranked.setdefault(ds, set()).add(v)
    ranked = {ds: sorted(vs, reverse=not lower_better) for ds, vs in ranked.items()}
    rows = []
    for m in methods:
        row = {'Method': m}
        for ds in datasets:
            vals = ranked.get(ds, [])
            val = means.get((m, ds))
            if val is None:
                row[ds] = "—"
            elif vals and val == vals[0]:
                row[ds] = f"**{val:.4f}**"
            elif len(vals) > 1 and val == vals[1]:
                row[ds] = f"<u>{val:.4f}</u>"
            else:
                row[ds] = f"{val:.4f}"
        rows.append(row)
    return rows


# =================================================================================================
# Layout
# =================================================================================================
NAV = [('About', '/about.html'), ('Benchmarking', '/benchmarking.html'), ('Documentation', '/documentation.html'),
       ('Downloads', '/downloads.html'), ('References', '/references.html'), ('Cite', '/citation.html')]


def topbar():
    return html.Header(className='topbar', children=[
        html.A(className='brand', href='/', children=[
            html.Img(src='/assets/logo/fseval-mark.svg', alt='FSEVAL', className='brand-mark theme-light-only'),
            html.Img(src='/assets/logo/fseval-mark-white.svg', alt='FSEVAL', className='brand-mark theme-dark-only'),
            html.Div([html.Div('FSEVAL', className='brand-name'),
                      html.Div('University of Southern Denmark', className='brand-sub')]),
        ]),
        html.Nav(className='nav', children=[html.A(name, href=href) for name, href in NAV] + [
            html.Button(id='theme-toggle', className='icon-btn', n_clicks=0, title='Switch light or dark theme',
                        children=[html.Span(className='icon icon-moon theme-light-only'),
                                  html.Span(className='icon icon-sun theme-dark-only')]),
        ]),
    ])


def exclude_label(n):
    return [html.Span(className='icon icon-filter'), f'Exclude ({n})' if n else 'Exclude']


def control(label, component, wide=False):
    return html.Div(className='control control-wide' if wide else 'control',
                    children=[html.Span(label, className='control-label'), component])


def card(title, body, sub=None, actions=None, title_id=None, sub_id=None, class_name='card'):
    ids = lambda i: {'id': i} if i else {}
    head = html.Div(className='card-head', children=[
        html.Div([html.H2(title, className='card-title', **ids(title_id)),
                  html.P(sub, className='card-sub', **ids(sub_id)) if (sub is not None or sub_id) else None]),
        html.Div(actions or [], className='card-actions'),
    ])
    return html.Section(className=class_name, children=[head] + (body if isinstance(body, list) else [body]))


def download_button(text, btn_id):
    return html.Button(id=btn_id, className='btn btn-sm', n_clicks=0,
                       children=[html.Span(className='icon icon-download'), text])


def view_options():
    opts = []
    for view, spec in VIEWS.items():
        n = len(methods_in(VIEW_DATA[view]))
        opts.append({'label': html.Span([spec['label'], html.Span(f" {n}", className='count')]), 'value': view})
    return opts


def serve_layout():
    n_datasets = len({str(r.get('Dataset')) for k, recs in VIEW_DATA['all'].items() for r in recs})
    return html.Div([
        dcc.Store(id='theme-store'),
        dcc.Store(id='exclusion-store', data={'datasets': [], 'methods': []}),
        dcc.Store(id='custom-data-store', data=new_session_state(), storage_type='memory'),
        dcc.Store(id='state-for-download'),
        dcc.Store(id='score-table-data'),
        dcc.Store(id='upload-reset'),
        dcc.Download(id='download-line-plot'),
        dcc.Download(id='download-cd-standard'),
        dcc.Download(id='download-cd-mars'),
        dcc.Download(id='download-runtime-plot'),
        dcc.Download(id='download-stability-plot'),
        topbar(),
        html.Main(className='shell', children=[
            html.Div(className='hero', children=[
                html.Div([
                    html.Div('Benchmark', className='eyebrow'),
                    html.H1('Feature Selection Evaluation'),
                    html.P(f"Performance curves, statistical rankings, stability and runtime of feature selection "
                           f"methods on {n_datasets} datasets, evaluated with FSEVAL. Import your own results to "
                           f"compare them with the benchmark."),
                ]),
                dcc.RadioItems(id='view-select', className='segmented', value='all', inline=True,
                               options=view_options()),
            ]),
            html.Div(className='controls', children=[
                html.Div(className='control-group', children=[
                    control('Dataset', dcc.Dropdown(id='dataset-dropdown', clearable=False, placeholder='Dataset',
                                                    maxHeight=380), wide=True),
                    control('Metric', dcc.Dropdown(id='metric-dropdown', value='CLSACC', clearable=False, maxHeight=360,
                                                   options=[{'label': m, 'value': m} for m in BENCHMARK_METRICS])),
                    control('Classifier', dcc.Dropdown(id='classifier-dropdown', value=DEFAULT_CLASSIFIER, maxHeight=360,
                                                       clearable=False, options=classifier_options(VIEW_DATA['all'])), wide=True),
                    control('Range', dcc.Dropdown(id='range-dropdown', value='10Percent', clearable=False,
                                                  options=[{'label': v['label'], 'value': k}
                                                           for k, v in PERCENTAGE_RANGES.items()])),
                ]),
                html.Div(className='actions', children=[
                    control('Import into', dcc.Dropdown(
                        id='import-scope', value='both', clearable=False, searchable=False,
                        options=[{'label': v, 'value': k} for k, v in IMPORT_SCOPES.items()])),
                    dcc.Upload(id='upload-data', multiple=True, children=html.Button(
                        className='btn', children=[html.Span(className='icon icon-upload'), 'Import results'])),
                    html.Button(id='btn-exclude-toggle', className='btn', n_clicks=0,
                                children=exclude_label(0)),
                ]),
            ]),
            html.Div(id='exclude-container', className='exclude-panel', style={'display': 'none'}, children=[
                html.Div(className='exclude-head', children=[
                    html.P("Hidden from every chart, table, diagram and download. The selection is kept when you "
                           "switch views; items a view does not contain have no effect there.", className='hint'),
                    html.Button('Clear all', id='btn-exclude-clear', className='btn btn-sm', n_clicks=0)]),
                html.Div(className='exclude-fields', children=[
                    control('Datasets', dcc.Dropdown(id='exclude-datasets', multi=True, value=[], searchable=True, maxHeight=380,
                                                     placeholder='Search datasets')),
                    control('Methods', dcc.Dropdown(id='exclude-methods', multi=True, value=[], searchable=True, maxHeight=380,
                                                    placeholder='Search methods')),
                ]),
            ]),
            html.Div(id='exclude-summary', className='exclude-summary'),
            html.Div(className='grid', children=[
                card('Performance curves', dcc.Loading(type='dot', color='#6366f1', children=dcc.Graph(
                    id='line-plot', className='graph', style=graph_style(TOOLBAR_PX + LINE_PLOT_PX + AXIS_PX + 72),
                    config=GRAPH_CONFIG)),
                    sub_id='line-sub', sub='',
                    actions=[download_button('PDF', 'btn-download-line')]),
                card('Scores per dataset', [
                    html.Div(id='score-table'),
                    html.Div(className='legend-note', children=[
                        html.Span([html.B('Bold'), ': best']), html.Span([html.U('Underlined'), ': second best']),
                        html.Span('Mean over all subset sizes of the range')]),
                    html.Div(className='latex-box', children=dcc.Textarea(id='latex-output', className='textarea',
                                                                          style={'display': 'none', 'height': '240px'})),
                ], title_id='table-title', sub='',
                    actions=[html.Button(id='btn-latex', className='btn btn-sm', n_clicks=0,
                                         children=[html.Span(className='icon icon-code'), 'LaTeX table'])]),
                html.Div(className='grid-2', children=[
                    card('Standard ranks', [
                        dcc.Loading(type='dot', color='#6366f1', children=html.Div(id='cd-standard', className='cd-figure')),
                        html.Div(id='cd-standard-note', className='cd-note')],
                        sub='Average ranks over all datasets; methods joined by a bar do not differ significantly.',
                        actions=[dcc.Dropdown(id='standard-test-dropdown', value='nemenyi', clearable=False,
                                              searchable=False,
                                              options=[{'label': v, 'value': k} for k, v in STANDARD_TESTS.items()]),
                                 download_button('PDF', 'btn-download-cd-standard')],
                        class_name='card cd-panel'),
                    card('MARS', [
                        dcc.Loading(type='dot', color='#6366f1', children=html.Div(id='cd-mars', className='cd-figure')),
                        html.Div(id='cd-mars-note', className='cd-note')],
                        sub='Magnitude-aware ranks: losing by much weighs more than losing by little.',
                        actions=[download_button('PDF', 'btn-download-cd-mars')],
                        class_name='card cd-panel'),
                ]),
                html.Div(className='grid-2', children=[
                    card('Stability', dcc.Loading(type='dot', color='#6366f1', children=dcc.Graph(
                        id='stability-bar-plot', className='graph', style=graph_style(460), config=GRAPH_CONFIG)),
                        title_id='stability-title', sub='FSDEM stability of each performance curve on the selected dataset.',
                        actions=[download_button('PDF', 'btn-download-stability')]),
                    card('Runtime', dcc.Loading(type='dot', color='#6366f1', children=dcc.Graph(
                        id='runtime-plot', className='graph', style=graph_style(460), config=GRAPH_CONFIG)),
                        sub='Runtime as the data grows; runs over the time limit are not shown.',
                        actions=[dcc.Dropdown(id='runtime-type-dropdown', value='features', clearable=False,
                                              searchable=False,
                                              options=[{'label': 'Number of features', 'value': 'features'},
                                                       {'label': 'Number of instances', 'value': 'instances'}]),
                                 download_button('PDF', 'btn-download-runtime')]),
                ]),
            ]),
        ]),
        html.Footer(className='footer', children=[
            html.Span(['FSEVAL · University of Southern Denmark · ',
                       html.A('pip install sdufseval', href='https://pypi.org/project/sdufseval/', target='_blank')]),
            html.Span([html.A('GitHub', href='https://github.com/mrajabinasab/FSEVAL', target='_blank'), ' · ',
                       html.A('Cite FSEVAL', href='/citation.html')]),
        ]),
    ])


app.layout = serve_layout


# =================================================================================================
# Callbacks
# =================================================================================================
# Theme: flips on click, otherwise takes the theme set before the first paint; no reload needed.
app.clientside_callback(
    """function(n, current) {
        var root = document.documentElement;
        var t = current || root.getAttribute('data-theme') || 'light';
        var ctx = window.dash_clientside && window.dash_clientside.callback_context;
        var clicked = n > 0 && ctx && (ctx.triggered || []).some(function (x) {
            return x.prop_id === 'theme-toggle.n_clicks'; });
        if (clicked) { t = (t === 'dark') ? 'light' : 'dark'; }
        root.setAttribute('data-theme', t);
        try { localStorage.setItem('fseval-theme', t); } catch (e) {}
        return t;
    }""",
    Output('theme-store', 'data'),
    Input('theme-toggle', 'n_clicks'),
    State('theme-store', 'data'),
)


def datasets_of(full_data, keys, excluded):
    found = set()
    for k in keys:
        df = pd.DataFrame(full_data[k])
        if 'Dataset' in df.columns:
            found.update(df['Dataset'].dropna().astype(str).str.strip().unique())
    return sorted(found - set(excluded or []))


@app.callback(
    [Output('line-plot', 'figure'), Output('line-sub', 'children'),
     Output('score-table', 'children'), Output('score-table-data', 'data'),
     Output('dataset-dropdown', 'options'), Output('dataset-dropdown', 'value'),
     Output('table-title', 'children'),
     Output('cd-standard', 'children'), Output('cd-mars', 'children'),
     Output('cd-standard-note', 'children'), Output('cd-mars-note', 'children'), Output('line-plot', 'style')],
    [Input('view-select', 'value'), Input('dataset-dropdown', 'value'), Input('metric-dropdown', 'value'),
     Input('range-dropdown', 'value'), Input('exclusion-store', 'data'), Input('custom-data-store', 'data'),
     Input('classifier-dropdown', 'value'), Input('standard-test-dropdown', 'value'), Input('theme-store', 'data')]
)
def update_all_views(view, selected_ds, metric, rng, exclusion, custom, clf, standard_test, theme):
    exclusion = exclusion or {'datasets': [], 'methods': []}
    full_data, perf_keys, stability_keys = get_filtered_data(metric, rng, exclusion, custom or {}, clf, view)
    label = metric_label(metric, clf)
    range_label = PERCENTAGE_RANGES.get(rng, {}).get('label', rng)
    title = f"Scores per dataset · {label}"
    if not perf_keys and not stability_keys:
        msg = f"No {label} results for {range_label} in this view."
        none = empty_state("No results", f"{msg} Import FSEVAL result files or choose another view.")
        return (empty_figure(theme, msg), '', none, [], [], None, title, none, none, '', '',
                graph_style(TOOLBAR_PX + LINE_PLOT_PX + AXIS_PX))

    datasets = datasets_of(full_data, perf_keys + stability_keys, exclusion.get('datasets'))
    active_ds = selected_ds if selected_ds in datasets else (datasets[0] if datasets else None)
    methods = ordered_methods({k.split('|')[0] for k in perf_keys})
    p_cols = PERCENTAGE_RANGES[rng]['cols']
    x_labels = [f'{float(c) * 100:g}%' for c in p_cols]

    line_fig = go.Figure()
    t = theme_of(theme)
    shown = []
    for key in sorted(perf_keys, key=lambda k: methods.index(k.split('|')[0])):
        method = key.split('|')[0]
        df = pd.DataFrame(full_data[key])
        df['Dataset'] = df['Dataset'].astype(str).str.strip()
        sub = df[df['Dataset'] == str(active_ds)]
        if sub.empty:
            continue
        vals = sub[p_cols].apply(pd.to_numeric, errors='coerce')
        y = vals.mean().values
        st = method_style(method, custom)
        color = screen_color(st['color'], theme)
        if len(sub) > 1:  # repetitions in the file: band of one standard deviation
            sd = vals.std().values
            line_fig.add_trace(go.Scatter(x=x_labels + x_labels[::-1], y=np.concatenate([y + sd, (y - sd)[::-1]]),
                                          fill='toself', fillcolor=rgba(color, t['band']), line=dict(width=0),
                                          hoverinfo='skip', showlegend=False, legendgroup=method))
        line_fig.add_trace(go.Scatter(
            x=x_labels, y=y, mode='lines+markers', name=method, legendgroup=method,
            line=dict(color=color, width=2.4, dash=st['plotly_dash']),
            marker=dict(symbol=st['marker'], size=7, color=color, line=dict(width=0)),
            hovertemplate=f'<b>{method}</b><br>%{{x}}: %{{y:.4f}}<extra></extra>'))
        shown.append(method)
    themed(line_fig, theme, xaxis_title='Selected features', yaxis_title=label, hovermode='closest')
    line_height = sized_legend(line_fig, shown, LINE_PLOT_PX, FULL_WIDTH_PX, theme)
    line_fig.update_xaxes(showgrid=False)
    line_sub = f"{active_ds} · {label} · {range_label}"
    if len(shown) < len(methods):
        line_sub += f" · {len(shown)} of {len(methods)} methods have results on this dataset"

    rows = table_rows(full_data, perf_keys, datasets, methods, p_cols, metric in LOWER_IS_BETTER) if perf_keys else []
    columns = ['Method'] + datasets

    cd = render_cd(full_data, perf_keys, metric, rng, exclusion.get('datasets', []), label,
                   standard_test or 'nemenyi', dpi=220, theme=theme or 'light')
    excluded = exclusion_text(exclusion, view, custom or {})

    def note(i, png):
        if png is None:
            return ''
        return [cd['notes'][i], html.Br(), html.Span(excluded, className='cd-excluded')] if excluded else cd['notes'][i]

    def cd_view(png, note):
        if png is None:
            return empty_state("No diagram", note)
        return html.Img(src='data:image/png;base64,' + base64.b64encode(png).decode(), className='cd-img',
                        alt='Critical difference diagram')

    return (line_fig, line_sub, score_table(rows, columns), rows, [{'label': d, 'value': d} for d in datasets],
            active_ds, title, cd_view(cd['standard'], cd['notes'][0]), cd_view(cd['mars'], cd['notes'][1]),
            note(0, cd['standard']), note(1, cd['mars']), graph_style(line_height))


def stability_values(full_data, stability_keys, ds, custom=None):
    key_of = {k.split('|')[0]: k for k in stability_keys}
    methods, values = [], []
    for m in ordered_methods(key_of):
        df = pd.DataFrame(full_data[key_of[m]])
        if 'Dataset' not in df.columns or 'Stability' not in df.columns:
            continue
        sub = df[df['Dataset'].astype(str).str.strip() == str(ds).strip()]
        if sub.empty:
            continue
        val = pd.to_numeric(sub['Stability'].iloc[0], errors='coerce')
        if not pd.isna(val):
            methods.append(m)
            values.append(float(val))
    return methods, values


@app.callback(
    [Output('stability-bar-plot', 'figure'), Output('stability-title', 'children'),
     Output('stability-bar-plot', 'style')],
    [Input('view-select', 'value'), Input('dataset-dropdown', 'value'), Input('metric-dropdown', 'value'),
     Input('range-dropdown', 'value'), Input('exclusion-store', 'data'), Input('custom-data-store', 'data'),
     Input('classifier-dropdown', 'value'), Input('theme-store', 'data')]
)
def update_stability_view(view, active_ds, metric, rng, exclusion, custom, clf, theme):
    full_data, _, stability_keys = get_filtered_data(metric, rng, exclusion, custom or {}, clf, view)
    title = f"Stability · {metric_label(metric, clf)}"
    empty_height = graph_style(TOOLBAR_PX + 8 * BAR_PX + 50)
    if not active_ds:
        return empty_figure(theme, "No dataset selected"), title, empty_height
    methods, values = stability_values(full_data, stability_keys, active_ds, custom)
    if not methods:
        return empty_figure(theme, f"No stability results for {active_ds}"), title, empty_height
    order = np.argsort(values)[::-1]
    methods, values = [methods[i] for i in order], [values[i] for i in order]
    colors = [screen_color(method_style(m, custom)['color'], theme) for m in methods]
    fig = go.Figure(go.Bar(x=values, y=methods, orientation='h', marker=dict(color=colors, line=dict(width=0)),
                           text=[f"{v:.3g}" for v in values], textposition='outside', cliponaxis=False,
                           textfont=dict(color=theme_of(theme)['text'], size=12),
                           hovertemplate='<b>%{y}</b><br>Stability: %{x:.4f}<extra></extra>'))
    lo, hi = min(0.0, min(values)), max(0.0, max(values))
    pad = 0.3 * ((hi - lo) or 1.0)  # room for the value labels on both sides
    plot_px = max(6, len(methods)) * BAR_PX                  # one row per method, so every name shows
    themed(fig, theme, xaxis_title='Stability', bargap=0.28, margin=dict(l=8, r=24, t=TOOLBAR_PX, b=50))
    fig.update_xaxes(exponentformat='power', showexponent='all', range=[lo - pad if lo < 0 else lo, hi + pad])
    fig.update_yaxes(autorange='reversed', showgrid=False, showline=False, ticks='', automargin=True,
                     tickmode='array', tickvals=methods, ticktext=methods)
    return fig, title, graph_style(TOOLBAR_PX + plot_px + 50)


@app.callback(
    [Output('runtime-plot', 'figure'), Output('runtime-plot', 'style')],
    [Input('view-select', 'value'), Input('runtime-type-dropdown', 'value'), Input('exclusion-store', 'data'),
     Input('custom-data-store', 'data'), Input('theme-store', 'data')]
)
def update_runtime_view(view, rtype, exclusion, custom, theme):
    df = get_effective_runtime_data(rtype, exclusion, custom or {}, view)
    if df.empty:
        return empty_figure(theme, "No runtime results in this view"), graph_style(TOOLBAR_PX + RUNTIME_PLOT_PX + AXIS_PX)
    x_cols = [c for c in df.columns if c != 'Method']
    try:  # sizes in increasing order (imported tables may add sizes)
        x_cols = sorted(x_cols, key=float)
        x_vals = np.array([int(float(c)) for c in x_cols])
    except ValueError:
        x_vals = np.arange(len(x_cols))
    fig = go.Figure()
    shown = []
    for method in ordered_methods(df['Method'].dropna().astype(str)):
        row = df[df['Method'].astype(str) == method].iloc[0]
        y = row[x_cols].astype(float).values
        valid = ~pd.isna(y) & (y != -1)
        if not valid.any():
            continue
        st = method_style(method, custom)
        color = screen_color(st['color'], theme)
        fig.add_trace(go.Scatter(x=x_vals[valid], y=y[valid], name=method, mode='lines+markers', legendgroup=method,
                                 line=dict(color=color, width=2.2, dash=st['plotly_dash']),
                                 marker=dict(symbol=st['marker'], size=7, color=color),
                                 hovertemplate=f'<b>{method}</b><br>%{{x:,}} {rtype}: %{{y:.3g}} s<extra></extra>'))
        shown.append(method)
    if not shown:
        return empty_figure(theme, "Every runtime run in this view hit the time limit"), \
            graph_style(TOOLBAR_PX + RUNTIME_PLOT_PX + AXIS_PX)
    themed(fig, theme, yaxis_type='log', yaxis_exponentformat='power', xaxis_title=f'Number of {rtype}',
           yaxis_title='Runtime (s)')
    height = sized_legend(fig, shown, RUNTIME_PLOT_PX, HALF_WIDTH_PX, theme)
    fig.update_xaxes(showgrid=False)
    return fig, graph_style(height)


@app.callback(
    [Output('metric-dropdown', 'options'), Output('metric-dropdown', 'value'),
     Output('range-dropdown', 'options'), Output('range-dropdown', 'value')],
    [Input('view-select', 'value'), Input('custom-data-store', 'data'), Input('metric-dropdown', 'value')],
    State('range-dropdown', 'value'))
def update_metric_range(view, custom, metric, rng):
    """Metrics and ranges follow the data of the view: missing built-in metrics and ranges are shown greyed out,
    custom metrics are added, and a choice the view does not have moves to one it has."""
    found = metric_ranges(view, custom or {})
    metrics = metric_order(set(BENCHMARK_METRICS) | set(found))
    if found and metric not in found:
        metric = metric_order(found)[0]
    metric_opts = [{'label': m, 'value': m, 'disabled': bool(found) and m not in found} for m in metrics]
    ranges = found.get(metric, set())
    if ranges and rng not in ranges:
        rng = next(r for r in PERCENTAGE_RANGES if r in ranges)
    range_opts = [{'label': v['label'], 'value': k, 'disabled': bool(ranges) and k not in ranges}
                  for k, v in PERCENTAGE_RANGES.items()]
    return metric_opts, metric, range_opts, rng


@app.callback(
    [Output('classifier-dropdown', 'options'), Output('classifier-dropdown', 'disabled'),
     Output('classifier-dropdown', 'value')],
    [Input('view-select', 'value'), Input('metric-dropdown', 'value'), Input('custom-data-store', 'data')],
    State('classifier-dropdown', 'value')
)
def update_classifier_dropdown(view, metric, custom, current):
    options = classifier_options(view_data(view, custom or {}))
    values = [o['value'] for o in options]
    return options, metric not in SUPERVISED_METRICS, current if current in values else DEFAULT_CLASSIFIER


@app.callback(
    Output('state-for-download', 'data'),
    [Input('view-select', 'value'), Input('metric-dropdown', 'value'), Input('range-dropdown', 'value'),
     Input('dataset-dropdown', 'value'), Input('exclusion-store', 'data'), Input('custom-data-store', 'data'),
     Input('classifier-dropdown', 'value'), Input('standard-test-dropdown', 'value'),
     Input('runtime-type-dropdown', 'value')]
)
def sync_state_for_download(view, metric, rng, ds, exclusion, custom, clf, standard_test, rtype):
    return {'view': view or 'all', 'metric': metric, 'range': rng, 'classifier': clf, 'selected_dataset': ds,
            'exclusion': exclusion, 'standard_test': standard_test or 'nemenyi', 'runtime': rtype or 'features'}


def _state(state):
    if not state:
        raise PreventUpdate
    return (state.get('view', 'all'), state['metric'], state['range'], state.get('classifier', DEFAULT_CLASSIFIER),
            state.get('exclusion') or {'methods': [], 'datasets': []})


@app.callback(
    Output('download-line-plot', 'data'), Input('btn-download-line', 'n_clicks'),
    [State('state-for-download', 'data'), State('custom-data-store', 'data')], prevent_initial_call=True)
def download_line_plot(n, state, custom):
    if not n:
        raise PreventUpdate
    view, metric, rng, clf, excl = _state(state)
    ds = state.get('selected_dataset')
    full, perf_keys, _ = get_filtered_data(metric, rng, excl, custom, clf, view)
    if not ds or not perf_keys:
        raise PreventUpdate
    p_cols = PERCENTAGE_RANGES[rng]['cols']
    x_vals = np.array([float(c) * 100 for c in p_cols])
    series = []
    for key in sorted(perf_keys, key=lambda k: ordered_methods({p.split('|')[0] for p in perf_keys}).index(k.split('|')[0])):
        df = pd.DataFrame(full[key])
        sub = df[df['Dataset'].astype(str).str.strip() == str(ds).strip()]
        if sub.empty:
            continue
        vals = sub[p_cols].apply(pd.to_numeric, errors='coerce')
        series.append((key.split('|')[0], vals.mean().values, vals.std().values if len(sub) > 1 else None))
    if not series:
        raise PreventUpdate
    pdf = publication_curves(series, x_vals, 'Selected features', metric_label(metric, clf),
                             xfmt=lambda v, _: f'{v:g}%', custom=custom, note=exclusion_text(excl, view, custom))
    return dcc.send_bytes(pdf, filename=f"curves_{ds}_{metric_key(metric, clf).replace('@', '_')}_{rng}.pdf")


@app.callback(
    Output('download-stability-plot', 'data'), Input('btn-download-stability', 'n_clicks'),
    [State('state-for-download', 'data'), State('custom-data-store', 'data')], prevent_initial_call=True)
def download_stability_plot(n, state, custom):
    if not n:
        raise PreventUpdate
    view, metric, rng, clf, excl = _state(state)
    ds = state.get('selected_dataset')
    full, _, stability_keys = get_filtered_data(metric, rng, excl, custom, clf, view)
    methods, values = stability_values(full, stability_keys, ds, custom)
    if not methods:
        raise PreventUpdate
    pdf = publication_bars(methods, values, f"Stability ({metric_label(metric, clf)})", custom=custom,
                           note=exclusion_text(excl, view, custom))
    return dcc.send_bytes(pdf, filename=f"stability_{ds}_{metric_key(metric, clf).replace('@', '_')}_{rng}.pdf")


def _download_cd(which, state, custom):
    view, metric, rng, clf, excl = _state(state)
    full, perf_keys, _ = get_filtered_data(metric, rng, excl, custom, clf, view)
    if not perf_keys:
        raise PreventUpdate
    cd = render_cd(full, perf_keys, metric, rng, excl.get('datasets', []), metric_label(metric, clf),
                   state.get('standard_test', 'nemenyi'), fmt='pdf', note=exclusion_text(excl, view, custom))
    if cd[which] is None:
        raise PreventUpdate
    name = 'Standard' if which == 'standard' else 'MARS'
    return dcc.send_bytes(cd[which], filename=f"CD_{name}_{metric_key(metric, clf).replace('@', '_')}_{rng}.pdf")


@app.callback(
    Output('download-cd-standard', 'data'), Input('btn-download-cd-standard', 'n_clicks'),
    [State('state-for-download', 'data'), State('custom-data-store', 'data')], prevent_initial_call=True)
def download_cd_standard(n, state, custom):
    if not n:
        raise PreventUpdate
    return _download_cd('standard', state, custom)


@app.callback(
    Output('download-cd-mars', 'data'), Input('btn-download-cd-mars', 'n_clicks'),
    [State('state-for-download', 'data'), State('custom-data-store', 'data')], prevent_initial_call=True)
def download_cd_mars(n, state, custom):
    if not n:
        raise PreventUpdate
    return _download_cd('mars', state, custom)


@app.callback(
    Output('download-runtime-plot', 'data'), Input('btn-download-runtime', 'n_clicks'),
    [State('state-for-download', 'data'), State('custom-data-store', 'data')], prevent_initial_call=True)
def download_runtime_plot(n, state, custom):
    if not n or not state:
        raise PreventUpdate
    rtype = state.get('runtime', 'features')
    df = get_effective_runtime_data(rtype, state.get('exclusion'), custom or {}, state.get('view', 'all'))
    if df.empty:
        raise PreventUpdate
    x_cols = [c for c in df.columns if c != 'Method']
    try:  # sizes in increasing order (imported tables may add sizes), as on screen
        x_cols = sorted(x_cols, key=float)
        x_vals = np.array([int(float(c)) for c in x_cols], dtype=float)
    except ValueError:
        x_vals = np.arange(len(x_cols), dtype=float)
    series = []
    for method in ordered_methods(df['Method'].dropna().astype(str)):
        y = df[df['Method'].astype(str) == method].iloc[0][x_cols].astype(float).values
        valid = ~pd.isna(y) & (y != -1)
        if valid.any():
            series.append((method, np.where(valid, y, np.nan), None))
    if not series:
        raise PreventUpdate
    pdf = publication_curves(series, x_vals, f'Number of {rtype}', 'Runtime (s)', logy=True,
                             xfmt=lambda v, _: f'{v:,.0f}', custom=custom,
                             note=exclusion_text(state.get('exclusion'), state.get('view', 'all'), custom or {}))
    return dcc.send_bytes(pdf, filename=f"runtime_{rtype}.pdf")


@app.callback(
    [Output('latex-output', 'value'), Output('latex-output', 'style')],
    Input('btn-latex', 'n_clicks'),
    [State('score-table-data', 'data'), State('state-for-download', 'data'), State('custom-data-store', 'data')],
    prevent_initial_call=True)
def generate_latex(n, table_data, state, custom):
    if not n or not table_data:
        raise PreventUpdate
    df = pd.DataFrame(table_data)
    for col in df.columns[1:]:
        df[col] = df[col].astype(str).str.replace(r'\*\*(.*?)\*\*', r'\\textbf{\1}', regex=True)
        df[col] = df[col].astype(str).str.replace(r'<u>(.*?)</u>', r'\\underline{\1}', regex=True)
    latex = df.to_latex(index=False, escape=False, column_format='l' + 'c' * (len(df.columns) - 1))
    excluded = exclusion_text((state or {}).get('exclusion'), (state or {}).get('view', 'all'), custom or {})
    if excluded:
        latex = f"% {excluded}\n" + latex
    return latex, {'display': 'block', 'height': '240px'}


@app.callback(
    Output('exclude-container', 'style'), Input('btn-exclude-toggle', 'n_clicks'),
    State('exclude-container', 'style'), prevent_initial_call=True)
def toggle_exclude_panel(n, style):
    hidden = (style or {}).get('display') == 'none'
    return {'display': 'block' if hidden else 'none'}


def exclude_options(present, selected):
    """Options of one exclusion list: what the view contains, then selected items it does not contain."""
    selected = selected or []
    opts = [{'label': x, 'value': x} for x in present]
    return opts + [{'label': f'{x} (not in this view)', 'value': x} for x in selected if x not in present]


@app.callback(
    [Output('exclude-datasets', 'options'), Output('exclude-methods', 'options')],
    [Input('view-select', 'value'), Input('custom-data-store', 'data'),
     Input('exclude-datasets', 'value'), Input('exclude-methods', 'value')])
def update_exclude_options(view, custom, ds, me):
    datasets, methods = view_items(view, custom or {})
    return (exclude_options(sorted(datasets, key=str.lower), ds),
            exclude_options(ordered_methods(methods), me))


@app.callback(
    [Output('exclude-datasets', 'value'), Output('exclude-methods', 'value')],
    Input('btn-exclude-clear', 'n_clicks'), prevent_initial_call=True)
def clear_exclusion(n):
    return [], []


@app.callback(
    [Output('exclusion-store', 'data'), Output('btn-exclude-toggle', 'children')],
    [Input('exclude-datasets', 'value'), Input('exclude-methods', 'value')])
def update_exclusion(ds, me):
    ds, me = list(ds or []), list(me or [])
    return {'datasets': ds, 'methods': me}, exclude_label(len(ds) + len(me))


@app.callback(
    Output('exclude-summary', 'children'),
    [Input('exclusion-store', 'data'), Input('view-select', 'value'), Input('custom-data-store', 'data')])
def update_exclude_summary(exclusion, view, custom):
    text = exclusion_text(exclusion, view, custom or {})
    return [html.Span(className='icon icon-filter'), text] if text else None


# The browser keeps the chosen files in the upload field and ignores choosing the same files again; clearing it
# after every import lets the same files be imported again (e.g. into another group).
app.clientside_callback(
    """function(store) {
        const input = document.querySelector('#upload-data input[type=file]');
        if (input) { input.value = ''; }
        return window.dash_clientside.no_update;
    }""",
    Output('upload-reset', 'data'), Input('custom-data-store', 'data'), prevent_initial_call=True)


@app.callback(
    [Output('custom-data-store', 'data'), Output('upload-data', 'contents')], Input('upload-data', 'contents'),
    [State('upload-data', 'filename'), State('custom-data-store', 'data'), State('import-scope', 'value')],
    prevent_initial_call=True)
def store_uploaded_data(contents, filenames, current, scope):
    """Imports a batch of files; their methods get the group chosen in 'Import into' (a later import of the same
    method changes it). The upload is cleared afterwards, so the same files can be imported again."""
    if not contents:
        raise PreventUpdate
    session_id = get_session_id(current)
    session_data = CUSTOM_DATA_SERVER[session_id]['data']
    scopes = CUSTOM_DATA_SERVER[session_id].setdefault('scopes', {})
    scope = scope if scope in IMPORT_SCOPES else 'both'
    for content, fname in zip(contents, filenames):
        if not content or not fname:
            continue
        text = base64.b64decode(content.split(',', 1)[1]).decode('utf-8-sig')
        parsed = parse_result_filename(fname)
        if parsed:
            session_data[parsed[0]] = read_result_csv(io.StringIO(text))
            scopes[parsed[0].split('|')[0]] = scope
        elif fname in RUNTIME_FILES:
            key = f"custom_runtime_{RUNTIME_FILES[fname]}"
            rows = read_runtime_csv(io.StringIO(text))
            session_data[key] = {**session_data.get(key, {}), **rows}
            scopes.update({str(m): scope for m in rows})
    version = current.get('version', 0) if isinstance(current, dict) else 0
    return {'session_id': session_id, 'version': version + 1}, None


if __name__ == '__main__':
    app.run(debug=False, port=8000)
