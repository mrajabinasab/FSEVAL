"""
fseval.py: feature-selection evaluation with parallel, crash-safe, tidy result files.

Design notes
------------
* Workers compute only. They return their result tables to the main process,
  which is the single writer of every CSV (no races, no file locks).
* All percentage column labels are strings (see _col_label), so merging with
  existing files never creates duplicate column blocks.
* Every write is atomic (temp file + os.replace).
* Rows in every result file follow the order of the `datasets` list given to
  run() (or refine()). refine() also normalises all existing files post hoc.
* A small manifest (.fseval_manifest.json) records the settings each
  (method, dataset) result was produced with, so changed parameters are
  detected instead of silently skipped.
* Feature scores are cached per (function, parameters, data, seed if stochastic)
  in ranking_cache, so a method is not rerun under the same settings. Rankings
  are derived from the cached scores with the seeded tie-break (FSEVAL.rank).
* Every run(), timer() and load_rankings() call is a session with its own log files
  in output_dir/logs, named {kind}_{UTC start}_{settings hash}: the hash identifies
  the settings that determine the results, the header records them in full together
  with the environment (see _Session).
* Do not run two FSEVAL processes into the same output_dir at the same time.
"""

import os
import re
import sys
import glob
import json
import math
import pickle
import random
import time
import hashlib
import inspect
import threading
import codecs
import socket
import logging
import platform
import warnings
import contextlib
import importlib.metadata
from datetime import datetime, timezone
from collections import defaultdict
from multiprocessing import Manager

import numpy as np
import pandas as pd
import fsdem
from joblib import Parallel, delayed, parallel_config
from .eval import unsupervised_eval_batch, supervised_eval_batch, route_warnings
from .map import MAP
from .loader import _load, _shape, read_csv_exact

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False


_BAR_WIDTH = 30
_EIGHTHS = " \u258f\u258e\u258d\u258c\u258b\u258a\u2589"
_BAR_TRACK = (48, 48, 48), 236  # dark grey track behind the bar: RGB and xterm-256
# The logo's red, orange and yellow; nearest xterm-256 colours for terminals without 24-bit colour.
_BAR_STOPS = ((208, 90, 87), (224, 126, 60), (242, 199, 92))
_BAR_256 = (167, 209, 215, 221)


def _gradient(width=_BAR_WIDTH):
    """Per-cell RGB colours running through _BAR_STOPS."""
    out = []
    for i in range(width):
        t = 2 * i / max(width - 1, 1)
        lo, hi = (_BAR_STOPS[0], _BAR_STOPS[1]) if t <= 1 else (_BAR_STOPS[1], _BAR_STOPS[2])
        t = t if t <= 1 else t - 1
        out.append(tuple(round(x + (y - x) * t) for x, y in zip(lo, hi)))
    return out


_BAR_RGB = _gradient()


_ASCII_FALLBACK = {"╔": "+", "╗": "+", "╚": "+", "╝": "+", "═": "=", "║": "|", "─": "-", "·": "-"}


def _ascii_fallback(err):
    """Codec error handler: box-drawing characters as ASCII, anything else as '?'."""
    text = err.object[err.start:err.end]
    return "".join(_ASCII_FALLBACK.get(c, "?") for c in text), err.end


codecs.register_error("sdufseval_ascii", _ascii_fallback)


def _console_safe():
    """Consoles that cannot encode FSEVAL's box-drawing characters (Windows with output
    redirected to a file uses cp1252) get ASCII equivalents instead of a UnicodeEncodeError.
    Only unencodable characters are affected; nothing changes where they can be shown."""
    for stream in (sys.stdout, sys.stderr):
        try:
            "╔═║─·".encode(getattr(stream, "encoding", None) or "ascii")
        except (UnicodeEncodeError, LookupError):
            try:
                stream.reconfigure(errors="sdufseval_ascii")
            except (AttributeError, ValueError, OSError):
                pass


def _in_notebook():
    """True inside a Jupyter kernel (JupyterLab, Notebook, VS Code notebooks)."""
    ipython = sys.modules.get("IPython")
    if ipython is None:
        return False
    try:
        shell = ipython.get_ipython()
    except Exception:
        return False
    return shell is not None and type(shell).__name__ == "ZMQInteractiveShell"


def _interactive():
    """Output is watched live: a terminal or a notebook (not a file or a pipe)."""
    return sys.stderr.isatty() or _in_notebook()


def _bar_style():
    """'truecolour' in a notebook or a terminal announcing 24-bit colour (COLORTERM),
    'colour' (xterm-256) in other terminals, 'unicode' with NO_COLOR set, and 'ascii' when
    output goes to a file or the output encoding has no block characters."""
    stream = sys.stderr
    notebook = _in_notebook()
    if not (stream.isatty() or notebook):
        return "ascii"
    try:
        "\u2588\u258f".encode(getattr(stream, "encoding", None) or "utf-8")
    except (UnicodeEncodeError, LookupError):
        return "ascii"
    if os.environ.get("NO_COLOR"):
        return "unicode"
    if notebook or os.environ.get("COLORTERM", "").lower() in ("truecolor", "24bit"):
        return "truecolour"
    return "colour"


def _track(frac, style, width=_BAR_WIDTH):
    """A fixed-width bar filled to frac, in eighths of a cell outside of 'ascii'."""
    frac = min(max(frac, 0.0), 1.0)
    if style == "ascii":
        full = int(frac * width)
        return "[" + "#" * full + "." * (width - full) + "]"
    full, part = divmod(int(frac * width * 8), 8)
    fill = "\u2588" * full + (_EIGHTHS[part] if full < width and part else "")
    fill += " " * (width - len(fill))
    if style == "unicode":
        return "[" + fill + "]"
    if style == "truecolour":
        track = "\x1b[48;2;{};{};{}m".format(*_BAR_TRACK[0])
        colours = ["\x1b[38;2;{};{};{}m".format(*_BAR_RGB[i * _BAR_WIDTH // width]) for i in range(width)]
    else:
        track = f"\x1b[48;5;{_BAR_TRACK[1]}m"
        colours = [f"\x1b[38;5;{_BAR_256[i * len(_BAR_256) // width]}m" for i in range(width)]
    out, last = [track], None
    for ch, colour in zip(fill, colours):
        if ch != " " and colour != last:
            out.append(colour)
            last = colour
        out.append(ch)
    return "".join(out) + "\x1b[0m"


if HAS_TQDM:
    class _ProgressBar(tqdm):
        """tqdm with a narrow gradient bar; the redraw interval is set by the caller."""

        monitor_interval = 0  # no tqdm monitor thread (timer() forks its children)

        def __init__(self, *args, style="ascii", **kwargs):
            self._style = style
            super().__init__(*args, **kwargs)

        @property
        def format_dict(self):
            d = super().format_dict
            d["track"] = _track(d["n"] / d["total"] if d["total"] else 0.0, self._style)
            return d


def _progress_bar(total, unit, mininterval):
    """Narrow progress bar: "  42% [##########..........] 12/24 ..."; in a terminal a smoothly
    filled bar in the logo's red-orange-yellow gradient, in log files plain text."""
    style = _bar_style()
    pct = "{percentage:3.0f}%"
    if style in ("colour", "truecolour"):
        pct = "\x1b[1m" + pct + "\x1b[0m"
    sep = " \u00b7 " if style != "ascii" else ", "
    return _ProgressBar(
        total=total,
        unit=unit,
        leave=True,
        style=style,
        dynamic_ncols=sys.stderr.isatty() and style != "ascii",
        ncols=None if style != "ascii" else 120,
        mininterval=mininterval,
        bar_format=(f"  {pct} {{track}} {{n_fmt}}/{{total_fmt}}{sep}"
                    f"{{elapsed}} elapsed{sep}{{remaining}} left{sep}{{rate_fmt}}"),
    )


_LOG_PACKAGES = ("numpy", "scipy", "pandas", "scikit-learn", "xgboost", "joblib", "threadpoolctl",
                 "fsdem", "tqdm", "torch", "scikit-fuzzy", "skrebate", "mrmr_selection", "stg",
                 "lassonet", "pyHSICLasso")
_LOG_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "LOKY_MAX_CPU_COUNT", "PYTHONHASHSEED", "CUDA_VISIBLE_DEVICES")
_PROGRESS_LOG_EVERY = 300.0  # seconds between progress lines in the session log
# Identifies the Python process (one script run): UTC time sdufseval was imported and the PID.
# Every session log of the process records it, with the sessions logged before it.
_SCRIPT_RUN = {"id": f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{os.getpid()}", "pid": os.getpid(),
               "sessions": []}
_SCRIPT_RUN_LIST = 5  # earlier sessions named in a header; older ones are counted


def _settings_hash(record):
    """sha1 of the canonical JSON of a settings record (sorted keys, no spaces)."""
    blob = json.dumps(record, sort_keys=True, separators=(",", ":"), default=FSEVAL._key_value)
    return hashlib.sha1(blob.encode()).hexdigest()


def _pretty_json(o, ind=0):
    """JSON with nested objects indented and lists of plain values kept on one line."""
    pad = " " * ind
    if isinstance(o, dict) and o:
        items = [f"{pad} {json.dumps(k)}: {_pretty_json(v, ind + 1).lstrip()}" for k, v in sorted(o.items())]
        return pad + "{\n" + ",\n".join(items) + "\n" + pad + "}"
    if isinstance(o, list) and any(isinstance(x, (dict, list)) and x for x in o):
        return pad + "[\n" + ",\n".join(_pretty_json(x, ind + 1) for x in o) + "\n" + pad + "]"
    return pad + json.dumps(o)


def _source_sha1(func):
    try:
        return hashlib.sha1(inspect.getsource(func).encode()).hexdigest()
    except (OSError, TypeError):
        return None


def _method_record(m_info):
    """What a method dict contributes to the settings: its function by name and source."""
    func = m_info.get("func")
    return {"name": m_info["name"], "type": m_info["type"],
            "func": f"{getattr(func, '__module__', '')}.{getattr(func, '__qualname__', type(func).__name__)}",
            "source_sha1": _source_sha1(func), "params": m_info.get("params", {}),
            "stochastic": bool(m_info.get("stochastic", False))}


def _environment(n_jobs):
    """Lines describing the machine and software, for the session header."""
    try:
        version = sys.modules[__package__].__version__
    except (KeyError, AttributeError):
        try:
            version = importlib.metadata.version("sdufseval")
        except importlib.metadata.PackageNotFoundError:
            version = "unknown"
    cpu = platform.processor() or platform.machine()
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as fh:
            cpu = next(l.split(":", 1)[1].strip() for l in fh if l.startswith("model name"))
    except (OSError, StopIteration):
        pass
    try:
        memory = f"{os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / 1024 ** 3:.0f} GB"
    except (ValueError, OSError, AttributeError):
        memory = "unknown"
    try:
        usable = len(os.sched_getaffinity(0))
    except AttributeError:
        usable = os.cpu_count()
    lines = [f"sdufseval    : {version}",
             f"Python       : {platform.python_version()} ({platform.python_implementation()})",
             f"Platform     : {platform.platform()}",
             f"Host         : {socket.gethostname()}",
             f"CPU          : {cpu}; {os.cpu_count()} logical CPUs, {usable} usable, n_jobs={n_jobs}",
             f"Memory       : {memory}",
             f"Command      : {' '.join(sys.argv) or '(interactive)'}",
             f"Directory    : {os.getcwd()}"]
    packages = []
    for name in _LOG_PACKAGES:
        try:
            packages.append(f"{name} {importlib.metadata.version(name)}")
        except importlib.metadata.PackageNotFoundError:
            pass
    lines.append(f"Packages     : {', '.join(packages)}")
    try:
        from threadpoolctl import threadpool_info
        pools = sorted({f"{p.get('internal_api')} {p.get('version')} ({p.get('num_threads')} threads)"
                        for p in threadpool_info()})
        if pools:
            lines.append(f"Thread pools : {'; '.join(pools)}")
    except Exception:
        pass
    env = [f"{k}={os.environ[k]}" for k in _LOG_ENV if k in os.environ]
    lines.append(f"Environment  : {' '.join(env) if env else '(no thread or seed variables set)'}")
    return lines


class _Session:
    """
    Log files of one run(), timer() or load_rankings() call, in output_dir/logs:

        {kind}_{UTC start, YYYYMMDDTHHMMSSZ}_{first 8 hex digits of the settings hash}.log
        the same name ending in _warnings.log (only when there were warnings)

    The settings hash is the sha1 of the canonical JSON of the settings record: everything
    that determines the results (FSEVAL settings, datasets, methods with the sha1 of their
    source, classifier). Equal settings give equal hashes, so the logs of an experiment and
    of its resumed runs share the hash, and the time orders them. The header of the .log file
    holds the full record (to recompute the hash), the session options that do not change
    results, and the environment (versions, CPU, thread settings, command line).
    """

    def __init__(self, output_dir, kind, record, options, n_jobs, write_log=True):
        self.dir = os.path.join(output_dir, "logs")
        os.makedirs(self.dir, exist_ok=True)
        self.kind, self.start = kind, time.time()
        record = json.loads(json.dumps(record, default=FSEVAL._key_value))  # plain JSON values
        self.hash = _settings_hash(record)
        stamp = datetime.fromtimestamp(self.start, timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        base, k = f"{kind}_{stamp}_{self.hash[:8]}", 1
        self.name = base
        while (os.path.exists(os.path.join(self.dir, self.name + ".log"))
               or os.path.exists(os.path.join(self.dir, self.name + "_warnings.log"))):
            k += 1
            self.name = f"{base}-{k}"
        self.log_path = os.path.join(self.dir, self.name + ".log") if write_log else None
        self.warnings_path = os.path.join(self.dir, self.name + "_warnings.log")
        self.raw_path = os.path.join(self.dir, f".{self.name}.warnings.raw")
        self.n_warnings = 0
        self._logger = None
        if _SCRIPT_RUN["pid"] != os.getpid():  # a forked process starts its own script run
            _SCRIPT_RUN.update(id=f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{os.getpid()}",
                               pid=os.getpid(), sessions=[])
        self.script_run = _SCRIPT_RUN["id"]
        if not write_log:
            return
        earlier = _SCRIPT_RUN["sessions"]
        _SCRIPT_RUN["sessions"] = earlier + [self.name]
        script = os.path.basename(sys.argv[0]) if sys.argv and sys.argv[0] else "interactive"
        shown = earlier[-_SCRIPT_RUN_LIST:]
        more = f" (and {len(earlier) - len(shown)} earlier)" if len(earlier) > len(shown) else ""
        calls = (f"session {len(earlier) + 1} of this script run; earlier: {', '.join(shown)}{more}"
                 if earlier else "first session of this script run")
        local = datetime.fromtimestamp(self.start).astimezone()
        offset = local.strftime("%z")
        title = f"FSEVAL {kind} log"
        head = [title, "=" * len(title),
                f"Session      : {self.name}",
                f"Started      : {local:%Y-%m-%d %H:%M:%S} {local.tzname()} (UTC{offset[:3]}:{offset[3:]})",
                f"Settings hash: {self.hash}",
                f"Script run   : {self.script_run}  ({script}; {calls})",
                "",
                "[Settings]  determine the results. Settings hash = sha1 of this record written",
                "            as JSON with sorted keys and no spaces, i.e. of",
                "            json.dumps(record, sort_keys=True, separators=(',', ':'))",
                _pretty_json(record),
                "",
                "[Options]  do not change the results",
                *[f"{k:<13}: {v}" for k, v in options.items()],
                "",
                "[Environment]",
                *_environment(n_jobs),
                "",
                "[Log]  times are local"]
        with open(self.log_path, "x", encoding="utf-8") as fh:
            fh.write("\n".join(head) + "\n")
        handler = logging.FileHandler(self.log_path, mode="a", encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s  %(message)s", "%Y-%m-%d %H:%M:%S"))
        self._logger = logging.Logger(f"sdufseval.{self.name}")
        self._logger.addHandler(handler)

    def __getstate__(self):
        state = dict(self.__dict__)
        state["_logger"] = None  # file handlers stay in the main process
        return state

    def log(self, msg):
        if self._logger is not None:
            self._logger.info(msg.rstrip())

    def progress(self, done, total, unit):
        """Log a progress line; done and total are counted in `unit`."""
        elapsed = time.time() - self.start
        left = elapsed * (total - done) / done if done else float("nan")
        pct = 100.0 * done / total if total else 100.0
        self.log(f"PROGRESS {pct:5.1f}%  {done}/{total} {unit}  elapsed {FSEVAL._fmt_time(elapsed)}  "
                 f"left {FSEVAL._fmt_time(left) if done else '?'}")

    @staticmethod
    def rel(path):
        """The path relative to the working directory when it lies below it, else absolute."""
        if not path:
            return path
        try:
            rel = os.path.relpath(path)
        except ValueError:  # Windows: path on another drive than the working directory
            return os.path.abspath(path)
        return os.path.abspath(path) if rel.startswith("..") else rel

    def collect_warnings(self):
        """Move the warnings written by all processes into the warnings log, grouped by
        warning (messages that differ only in their numbers count as one)."""
        try:
            with open(self.raw_path, encoding="utf-8") as fh:
                lines = fh.read().splitlines()
        except OSError:
            return self.n_warnings
        try:
            os.remove(self.raw_path)
        except OSError:  # Windows: briefly open elsewhere; the lines read are still recorded
            pass
        groups, examples = defaultdict(set), {}
        number = re.compile(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")
        for line in lines:
            parts = line.split("\t")
            if len(parts) == 4:
                category, where, text, context = parts
                key = (category, where, number.sub("#", text))
                groups[key].add(context or "main process")
                examples.setdefault(key, set()).add(text)
        if not groups:
            return self.n_warnings
        noun = "warning" if len(groups) == 1 else "warnings"
        out = []
        if not os.path.exists(self.warnings_path):
            title = f"FSEVAL warnings of session {self.name}"
            out += [title, "=" * len(title),
                    f"Settings hash: {self.hash}" + ("" if self.log_path is None else
                                                    f"  (settings in {os.path.basename(self.log_path)})"),
                    f"Script run   : {self.script_run}",
                    ""]
        out.append(f"== {time.strftime('%Y-%m-%d %H:%M:%S')}  {len(groups)} distinct {noun} ==")
        for key, contexts in sorted(groups.items()):
            texts = sorted(examples[key])
            variants = f"  (and {len(texts) - 1} more with other numbers)" if len(texts) > 1 else ""
            out += [f"{key[0]} ({key[1]})", f"  {texts[0]}{variants}", f"  in: {', '.join(sorted(contexts))}"]
        with open(self.warnings_path, "a", encoding="utf-8") as fh:
            fh.write("\n".join(out) + "\n\n")
        self.n_warnings += len(groups)
        return self.n_warnings

    def close(self, status):
        self.collect_warnings()
        if self.n_warnings:
            self.log(f"Warnings: {self.n_warnings} distinct, see {os.path.basename(self.warnings_path)}")
        else:
            self.log("Warnings: none")
        self.log(f"Session {status} after {FSEVAL._fmt_time(time.time() - self.start)}")
        if self._logger is not None:
            for h in list(self._logger.handlers):
                h.close()
                self._logger.removeHandler(h)
            self._logger = None


class FSEVAL:
    MANIFEST = ".fseval_manifest.json"

    def __init__(
        self,
        output_dir="results",
        cv=5,
        avg_steps=10,
        supervised_iter=5,
        unsupervised_iter=10,
        random_state=0,
        n_jobs=-1,
        eval_type=["unsupervised", "supervised", "model_agnostic"],
        metrics=None,
        stability=True,
        custom_metrics=None,
        experiments=None,
        save_all=False,
        save_classifier_results=False,
        data_dir=None,
        max_subset_gb=2.0,
        ranking_cache=True,
    ):
        def positive_int(name, value, minimum=1):
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
            return int(value)

        self.output_dir = output_dir
        self.cv = positive_int("cv", cv, 2)
        self.avg_steps = positive_int("avg_steps", avg_steps)
        self.supervised_iter = positive_int("supervised_iter", supervised_iter)
        self.unsupervised_iter = positive_int("unsupervised_iter", unsupervised_iter)
        self.random_state = positive_int("random_state", random_state, 0)
        if isinstance(n_jobs, bool) or not isinstance(n_jobs, (int, np.integer)) or n_jobs == 0:
            raise ValueError(f"n_jobs must be a non-zero integer (-1 for all CPUs), got {n_jobs!r}")
        self.n_jobs = int(n_jobs)
        self.eval_type = list(eval_type) if isinstance(eval_type, (list, tuple)) else [eval_type]
        unknown = [e for e in self.eval_type if e not in ("unsupervised", "supervised", "model_agnostic", "custom")]
        if unknown or not self.eval_type:
            raise ValueError(f"unknown eval_type {unknown}; use any of 'unsupervised', 'supervised', "
                             f"'model_agnostic', 'custom'")
        self.save_all = save_all
        self.save_classifier_results = save_classifier_results
        self.custom_metrics = dict(custom_metrics) if custom_metrics else {}
        if "custom" in self.eval_type and not self.custom_metrics:
            raise ValueError("eval_type 'custom' needs custom_metrics={name: f(X_full, X_subset, y)}")
        bad = [k for k, f in self.custom_metrics.items() if not callable(f)]
        if bad:
            raise ValueError(f"custom metrics must be callables: {bad}")
        if not max_subset_gb > 0:
            raise ValueError(f"max_subset_gb must be positive, got {max_subset_gb!r}")
        # Folder the datasets are loaded from.
        self.data_dir = data_dir if data_dir else "datasets"
        # Upper bound for the feature-subset copies one worker holds at once.
        self.max_subset_bytes = int(max_subset_gb * 1024 ** 3)
        # Folder of cached feature scores: True uses <output_dir>/rankings, a path may be
        # shared between output folders, False disables the cache.
        if ranking_cache is True:
            ranking_cache = os.path.join(self.output_dir, "rankings")
        self.ranking_cache = ranking_cache or None

        self.metric_map = {
            "unsupervised": ["CLSACC", "NMI"],
            "supervised": ["ACC", "AUC"],
            "model_agnostic": ["MAP"],
            "custom": list(self.custom_metrics.keys()),
        }

        available = [m for etype in self.eval_type for m in self.metric_map[etype]]
        if metrics:
            self.selected_metrics = [metrics] if isinstance(metrics, str) else list(metrics)
            missing = [m for m in self.selected_metrics if m not in available]
            if missing:
                raise ValueError(f"metrics {missing} are not computed by eval_type {self.eval_type} "
                                 f"(available: {available})")
        else:
            self.selected_metrics = available

        self.stability_metrics = stability
        if self.stability_metrics is True:
            self.stability_metrics = list(self.selected_metrics)
        elif self.stability_metrics is False or self.stability_metrics is None:
            self.stability_metrics = []
        else:
            self.stability_metrics = ([stability] if isinstance(stability, str) else list(stability))
            missing = [m for m in self.stability_metrics if m not in self.selected_metrics]
            if missing:
                raise ValueError(f"stability metrics {missing} are not among the selected metrics "
                                 f"{self.selected_metrics}")

        self.scales = {}
        target_exps = ([experiments] if isinstance(experiments, str) else list(experiments)) \
            if experiments else ["10Percent", "100Percent"]
        unknown = [e for e in target_exps if e not in ("10Percent", "100Percent")]
        if unknown:
            raise ValueError(f"unknown experiments {unknown}; use '10Percent' and/or '100Percent'")
        if "10Percent" in target_exps:
            self.scales["10Percent"] = np.round(np.arange(0.005, 0.1001, 0.005), 3)
        if "100Percent" in target_exps:
            self.scales["100Percent"] = np.round(np.arange(0.05, 1.001, 0.05), 2)

        os.makedirs(self.output_dir, exist_ok=True)

        # Logical CPUs; negative values count back from all CPUs as in joblib (-1 all, -2 all but one)
        detected = os.cpu_count() or 1
        if self.n_jobs < 0:
            self.n_cores = max(1, detected + 1 + self.n_jobs)
        else:
            self.n_cores = min(self.n_jobs, detected)

        # Number of subset sizes (for progress accounting)
        self._n_subsets = sum(len(p) for p in self.scales.values())

        # Dataset -> position, taken from the list passed to run() / refine().
        self._ds_order = {}
        # Classifier of the current run(); see _set_classifier.
        self._clf_desc = None
        self._clf_tag = ""

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def random_baseline(self, X, **kwargs):
        return np.random.rand(X.shape[1])

    def _set_classifier(self, classifier):
        """Record the classifier passed to run(). A custom classifier (class and parameters)
        enters the fingerprint, and its tag (class name and a short hash) the ACC/AUC file names
        and the manifest key, so its results never mix with those of the default classifiers."""
        self._clf_desc, self._clf_tag = None, ""
        if classifier is not None:
            params = classifier.get_params(deep=False) if hasattr(classifier, "get_params") else {}
            self._clf_desc = {"class": self._key_value(type(classifier)), "params": params}
            blob = json.dumps(self._clf_desc, sort_keys=True, default=self._key_value)
            self._clf_tag = f"{type(classifier).__name__}-{self._digest(blob.encode())[:8]}"

    def _manifest_key(self, method_name):
        return f"{method_name}@{self._clf_tag}" if self._clf_tag else method_name

    def _result_signature(self, metric):
        if metric in ["ACC", "AUC"]:
            tag = f"_{self._clf_tag}" if self._clf_tag else ""
            return f"SI{self.supervised_iter}_CV{self.cv}_RS{self.random_state}{tag}"
        if metric in ["CLSACC", "NMI"]:
            return f"USI{self.unsupervised_iter}_RS{self.random_state}"
        return f"RS{self.random_state}"

    @staticmethod
    def _key(ds_name, method_name):
        return f"{ds_name}|{method_name}"

    @staticmethod
    def _col_label(p):
        """Canonical string header for a percentage (matches what to_csv writes for floats)."""
        return str(float(p))

    def _pct_cols(self, scale_name):
        return [self._col_label(p) for p in self.scales[scale_name]]

    def _metric_path(self, method_name, metric, scale_name):
        return os.path.join(
            self.output_dir,
            f"{method_name}_{metric}_{scale_name}_{self._result_signature(metric)}.csv",
        )

    def _classifier_path(self, method_name, clf_name, metric, scale_name):
        return os.path.join(
            self.output_dir,
            f"{method_name}_{clf_name}_{metric}_{scale_name}_{self._result_signature(metric)}.csv",
        )

    def _stability_path(self, method_name, metric, scale_name, clf_name=None):
        prefix = f"{method_name}_{clf_name}" if clf_name else method_name
        return os.path.join(
            self.output_dir,
            f"{prefix}_{metric}_Stability_{scale_name}_{self._result_signature(metric)}.csv",
        )

    @staticmethod
    def _fmt_time(seconds):
        seconds = int(max(0, seconds))
        h, rem = divmod(seconds, 3600)
        m, s = divmod(rem, 60)
        return f"{h:02d}:{m:02d}:{s:02d}"

    def _units_per_repeat(self):
        """How many progress units one stochastic repeat is worth."""
        u = 1  # ranking itself
        if "unsupervised" in self.eval_type:
            u += self._n_subsets
        if "supervised" in self.eval_type:
            # 5 default classifiers x subsets (approx; exact count not critical)
            u += self._n_subsets * 5
        if "model_agnostic" in self.eval_type:
            u += self._n_subsets
        return u

    @staticmethod
    def _inner_share(n_cores, inner_jobs, n_outer, unfinished):
        """Inner workers for an item's next evaluation: the CPUs divided among the items not yet
        finished, of which at most n_outer run at a time; never below the static share. The
        number of unfinished items only falls, so a share read earlier is never larger than
        a current one, and the shares of the running items add up to at most n_cores."""
        return max(inner_jobs, n_cores // max(1, min(n_outer, unfinished)))

    def _allocate_cores(self, n_work):
        """
        Split logical CPUs between outer workers and inner joblib jobs.
          outer ~ cores/4,  inner = cores/outer,  outer*inner <= cores
        """
        if n_work <= 0:
            return 1, self.n_cores
        if n_work == 1:
            return 1, self.n_cores
        max_outer = max(1, self.n_cores // 4)
        n_outer = min(n_work, max_outer, self.n_cores)
        inner_jobs = max(1, self.n_cores // n_outer)
        return n_outer, inner_jobs

    # ------------------------------------------------------------------
    # Manifest and resume logic
    # ------------------------------------------------------------------

    _SAVING = "saving"  # manifest entry while an item's result files are being written

    def _manifest_path(self):
        return os.path.join(self.output_dir, self.MANIFEST)

    def _load_manifest(self):
        try:
            with open(self._manifest_path(), encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}

    def _save_manifest(self, manifest):
        tmp = self._manifest_path() + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=1, sort_keys=True)
        os.replace(tmp, self._manifest_path())

    def _fingerprint(self, m_info):
        """Hash of everything that influences a method's results."""
        stochastic = bool(m_info.get("stochastic", False))
        func = m_info.get("func")
        payload = {
            "name": m_info["name"],
            "type": m_info["type"],
            "func": getattr(func, "__qualname__", type(func).__name__),
            "params": m_info.get("params", {}),
            "stochastic": stochastic,
            "avg_steps": self.avg_steps if stochastic else 1,
            "supervised_iter": self.supervised_iter,
            "unsupervised_iter": self.unsupervised_iter,
            "cv": self.cv,
            "random_state": self.random_state,
            "eval_type": sorted(self.eval_type),
            "metrics": list(self.selected_metrics),
            "stability": list(self.stability_metrics),
            "save_all": self.save_all,
            "save_classifier_results": self.save_classifier_results,
            "scales": {k: [self._col_label(p) for p in v] for k, v in self.scales.items()},
            "tie_break": "random",
        }
        if self._clf_desc is not None and "supervised" in self.eval_type:
            payload["classifier"] = self._clf_desc
        blob = json.dumps(
            payload,
            sort_keys=True,
            default=lambda o: getattr(o, "__qualname__", type(o).__name__),
        )
        return hashlib.sha1(blob.encode()).hexdigest()[:16]

    # ------------------------------------------------------------------
    # Checkpoints of stochastic items (one per repetition)
    # ------------------------------------------------------------------

    def _checkpoint_path(self, method_name, ds_name):
        """output_dir/partial/{method}_{dataset}_{tag}.json; the tag keeps names unique."""
        tag = hashlib.sha1(f"{method_name}\0{ds_name}".encode()).hexdigest()[:8]
        safe = re.sub(r"[^\w.-]+", "-", f"{method_name}_{ds_name}")
        return os.path.join(self.output_dir, "partial", f"{safe}_{tag}.json")

    def _checkpoint_fingerprint(self, m_info, ds_name, X, y):
        """Everything a checkpoint's repetitions depend on: the item's settings, the method's
        source code, the custom metrics and the content of the data."""
        payload = {
            "version": 1, "item": self._fingerprint(m_info), "dataset": ds_name,
            "source_sha1": _source_sha1(m_info.get("func")),
            "custom_metrics": {k: self._key_value(v) for k, v in self.custom_metrics.items()},
            "X": self._digest(np.ascontiguousarray(X).tobytes()),
            "y": self._digest(pd.util.hash_pandas_object(y, index=False).values.tobytes()),
        }
        blob = json.dumps(payload, sort_keys=True, default=self._key_value)
        return hashlib.sha1(blob.encode()).hexdigest()

    def _pack_reps(self, ds_results, clf_results):
        """Per-repetition values as lists in the order of self.scales (JSON keys are text)."""
        def vals(row, pcts):
            return [float("nan") if row.get(p) is None else float(row.get(p)) for p in pcts]
        packed = {"metrics": {}, "classifiers": {}}
        for s, pcts in self.scales.items():
            packed["metrics"][s] = {met: [vals(row, pcts) for row in rows]
                                    for met, rows in ds_results[s].items()}
            packed["classifiers"][s] = {clf: {met: [vals(row, pcts) for row in rows]
                                              for met, rows in mets.items()}
                                        for clf, mets in clf_results[s].items()}
        return packed

    def _unpack_reps(self, packed, ds_name):
        """Inverse of _pack_reps: the rows exactly as the repetitions produced them."""
        ds_results = {s: {met: [] for met in self.selected_metrics} for s in self.scales}
        clf_results = {s: {} for s in self.scales}
        for s, pcts in self.scales.items():
            for met, reps in packed["metrics"].get(s, {}).items():
                ds_results[s][met] = [{"Dataset": ds_name, **dict(zip(pcts, v))} for v in reps]
            for clf, mets in packed["classifiers"].get(s, {}).items():
                clf_results[s][clf] = {met: [{"Dataset": ds_name, **dict(zip(pcts, v))} for v in reps]
                                       for met, reps in mets.items()}
        return ds_results, clf_results

    @staticmethod
    def _write_checkpoint(path, state):
        """Atomic: written to a temporary file, flushed to disk, then renamed over the old one."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = f"{path}.{os.getpid()}.tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(state, fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)

    @staticmethod
    def _read_checkpoint(path, fingerprint, repeats):
        """(state, note): the checkpoint if it belongs to this item and these settings, else None
        with the reason it was not used (None when there is no checkpoint)."""
        if not os.path.exists(path):
            return None, None
        try:
            with open(path, encoding="utf-8") as fh:
                state = json.load(fh)
        except (OSError, ValueError):
            return None, "unreadable checkpoint ignored, started at repetition 1"
        if state.get("fingerprint") != fingerprint:
            return None, "checkpoint of other settings, data or code ignored, started at repetition 1"
        if state.get("repeats") != repeats or not 0 < state.get("done", 0) <= repeats:
            return None, "incomplete checkpoint ignored, started at repetition 1"
        return state, None

    # ------------------------------------------------------------------
    # Ranking cache
    # ------------------------------------------------------------------

    @staticmethod
    def rank(scores, seed):
        """Feature indices by decreasing score. NaN scores are ranked last; ties are
        ordered by a random permutation seeded with `seed`."""
        scores = np.asarray(scores, dtype=float).ravel()
        scores = np.where(np.isnan(scores), -np.inf, scores)
        tie_key = np.random.default_rng(seed).permutation(scores.size)
        return np.lexsort((tie_key, -scores))

    @staticmethod
    def _digest(b):
        return hashlib.sha1(b).hexdigest()

    @classmethod
    def _key_value(cls, o):
        """JSON fallback for parameter values: arrays by content, callables by name.
        Values whose repr is not stable (e.g. it shows a memory address) never match,
        so they cause recomputation, not a wrong cache hit."""
        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return {"array": cls._digest(np.ascontiguousarray(o).tobytes()),
                    "dtype": str(o.dtype), "shape": list(o.shape)}
        if callable(o) and hasattr(o, "__qualname__"):
            return f"{getattr(o, '__module__', '')}.{o.__qualname__}"
        return repr(o)

    def _score_key(self, m_info, data_id, seed):
        """Cache key of one score vector and the JSON record of what it depends on."""
        func = m_info["func"]
        try:
            source = self._digest(inspect.getsource(func).encode())
        except (OSError, TypeError):
            source = None
        # The seed is part of every key: a method not marked stochastic may still draw from
        # the global RNGs that FSEVAL seeds (MutualInfo does), so its scores depend on it too.
        payload = {
            "func": self._key_value(func),
            "source": source,
            "type": m_info["type"],
            "params": m_info.get("params", {}),
            "data": data_id,
            "seed": int(seed),
        }
        blob = json.dumps(payload, sort_keys=True, default=self._key_value)
        return self._digest(blob.encode())[:20], blob

    def _score_path(self, method_name, ds_name, key):
        safe = lambda s: str(s).replace(os.sep, "_")
        return os.path.join(self.ranking_cache, safe(method_name), safe(ds_name), f"{key}.npz")

    @staticmethod
    def _load_scores(path, n_features):
        """Cached scores, or None if missing or unreadable (then they are recomputed)."""
        try:
            with np.load(path, allow_pickle=False) as f:
                scores = f["scores"]
        except (OSError, KeyError, ValueError, EOFError):
            return None
        return scores if scores.shape == (n_features,) else None

    @staticmethod
    def _store_scores(path, scores, blob, seconds):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = f"{path}.{os.getpid()}.tmp"
        with open(tmp, "wb") as f:
            np.savez(f, scores=scores, settings=np.array(blob), seconds=np.array(seconds))
        os.replace(tmp, path)

    def _data_id(self, X, y, fs_type):
        """Data identity for the score cache: content of X (and of y for supervised methods)."""
        data_id = {"X": [self._digest(np.ascontiguousarray(X).tobytes()), str(X.dtype), list(X.shape)]}
        if fs_type == "supervised":
            data_id["y"] = self._digest(pd.util.hash_pandas_object(y, index=False).values.tobytes())
        return data_id

    def _method_scores(self, m_info, ds_name, X, y, seed, data_id, compute=True):
        """Scores of one repetition, from the cache if present, else computed (and cached).
        The global RNGs are seeded with `seed` first. Returns (scores or None, from_cache)."""
        np.random.seed(seed)
        random.seed(seed)
        name, fs_type = m_info["name"], m_info["type"]
        if fs_type not in ("unsupervised", "supervised"):
            raise ValueError("Feature selection algorithm type is not valid.")
        path = None
        if self.ranking_cache:
            key, blob = self._score_key(m_info, data_id, seed)
            path = self._score_path(name, ds_name, key)
            scores = self._load_scores(path, X.shape[1])
            if scores is not None:
                return scores, True
        if not compute:
            return None, False
        t0 = time.time()
        params = m_info.get("params", {})
        if fs_type == "unsupervised":
            scores = m_info["func"](X, **params)
        else:
            scores = m_info["func"](X, y, **params)
        scores = np.asarray(scores, dtype=float).ravel()
        if scores.shape[0] != X.shape[1]:
            raise ValueError(f"{name} returned {scores.shape[0]} scores for {X.shape[1]} features")
        if path:
            self._store_scores(path, scores, blob, time.time() - t0)
        return scores, False

    def load_rankings(self, dataset, method, compute=False):
        """Rankings of `method` (a method dict as in run()) on `dataset`: one row of feature
        indices per repetition (seed random_state + r), most important first, exactly as run()
        uses them. Scores are read from the ranking cache; missing ones raise KeyError, or are
        computed and cached with compute=True."""
        with self._session("load_rankings", {"fseval": self._settings_record(), "dataset": dataset,
                   "method": _method_record(method), "compute": compute},
                   self._options(), write_log=False):
            X, y_raw, msgs = _load(dataset, self.data_dir)
            if X is None:
                raise ValueError(f"cannot load {dataset}: {msgs[-1] if msgs else 'unknown error'}")
            y = pd.Series(np.asarray(y_raw).ravel())
            data_id = self._data_id(X, y, method["type"]) if self.ranking_cache else None
            repeats = self.avg_steps if method.get("stochastic", False) else 1
            rankings = []
            for r in range(repeats):
                seed = (self.random_state + r) % (2 ** 32)
                scores, _ = self._method_scores(method, dataset, X, y, seed, data_id, compute=compute)
                if scores is None:
                    raise KeyError(f"no cached scores for {method['name']} on {dataset} (seed {seed}); "
                                   "run() it first or pass compute=True")
                rankings.append(self.rank(scores, seed))
            return np.vstack(rankings)

    def _datasets_in(self, fname, cache):
        if fname not in cache:
            try:
                cache[fname] = set(self._read_csv_clean(fname)["Dataset"].astype(str))
            except Exception:
                cache[fname] = set()
        return cache[fname]

    def _method_is_complete(self, ds_name, m_info, manifest, cache):
        """Return (complete, reason)."""
        if not self.selected_metrics:
            return False, "no metrics selected"
        name = m_info["name"]
        for scale_name in self.scales:
            for met in self.selected_metrics:
                fname = self._metric_path(name, met, scale_name)
                if ds_name not in self._datasets_in(fname, cache):
                    return False, "results missing"
        recorded = manifest.get(self._manifest_key(name), {}).get(ds_name)
        if recorded is None:
            return True, "complete, predates manifest"
        if recorded == self._SAVING:
            return False, "interrupted while saving"
        if recorded != self._fingerprint(m_info):
            return False, "settings changed"
        return True, "complete"

    # ------------------------------------------------------------------
    # Single (dataset, method) worker (computes only, never writes CSVs)
    # ------------------------------------------------------------------

    def _run_one(self, ds_name, m_info, classifier, inner_jobs, *args):
        """Crash-proof wrapper: a failing pair is reported, it does not abort the run.
        The numeric thread pools (BLAS, OpenMP) of this process are limited to the item's
        share of the CPUs, also when it runs in the main process."""
        t0 = time.time()
        try:
            try:
                from threadpoolctl import threadpool_limits
                limit = threadpool_limits(limits=inner_jobs)
            except ImportError:
                limit = contextlib.nullcontext()
            with limit:
                return self._run_one_inner(ds_name, m_info, classifier, inner_jobs, *args)
        except Exception as e:
            return {
                "ds": ds_name,
                "method": m_info["name"],
                "status": "error",
                "detail": f"{type(e).__name__}: {e}",
                "elapsed": time.time() - t0,
            }

    def _subset_chunks(self, subset_info, n_samples, itemsize):
        """Group subset names so one group's copies stay under max_subset_bytes."""
        chunk, size = [], 0
        for name, (_, _, k) in subset_info.items():
            nbytes = n_samples * k * itemsize
            if chunk and size + nbytes > self.max_subset_bytes:
                yield chunk
                chunk, size = [], 0
            chunk.append(name)
            size += nbytes
        if chunk:
            yield chunk

    def _run_one_inner(self, ds_name, m_info, classifier, inner_jobs,
                       progress, key, units_per_repeat, sched=None, n_outer=1):
        warn = (self._warnings_raw, f"{m_info['name']} on {ds_name}")

        def inner_share():
            try:
                unfinished = sched["unfinished"] if sched is not None else n_outer
            except Exception:  # manager gone: keep the static share
                unfinished = n_outer
            return self._inner_share(self.n_cores, inner_jobs, n_outer, unfinished)

        route_warnings(*warn)
        t0 = time.time()

        # Workers load silently; printing here would break the progress bar.
        X, y_raw, load_msgs = _load(ds_name, self.data_dir)
        if X is None:
            return {
                "ds": ds_name,
                "method": m_info["name"],
                "status": "load_failed",
                "detail": load_msgs[-1],
                "elapsed": time.time() - t0,
            }

        y = pd.Series(np.asarray(y_raw).ravel())
        n_samples, n_features = X.shape
        # One DataFrame per work item: MAP(benchmark=True) caches the per-feature
        # angles of this object, so later subsets cost one mean each.
        X_df = pd.DataFrame(X) if "model_agnostic" in self.eval_type else None
        name = m_info["name"]
        fs_type = m_info["type"]
        repeats = self.avg_steps if m_info.get("stochastic", False) else 1
        item_total = repeats * units_per_repeat
        issues = set()
        cached = 0
        data_id = self._data_id(X, y, fs_type) if self.ranking_cache else None

        ds_results = {
            s: {met: [] for met in self.selected_metrics} for s in self.scales
        }
        classifier_results_all = {s: {} for s in self.scales}

        # Stochastic items keep a checkpoint after every repetition and continue from it.
        checkpoint = self._checkpoint_path(name, ds_name) if repeats > 1 else None
        start, notes = 0, []
        if checkpoint:
            ck_fingerprint = self._checkpoint_fingerprint(m_info, ds_name, X, y)
            state, why = self._read_checkpoint(checkpoint, ck_fingerprint, repeats)
            if why:
                notes.append(why)
            if state:
                ds_results, classifier_results_all = self._unpack_reps(state["reps"], ds_name)
                start, cached = state["done"], state.get("cached", 0)
                issues.update(state.get("issues", []))
                notes.append(f"resumed at repetition {start + 1}/{repeats} from checkpoint"
                             if start < repeats else "all repetitions from checkpoint")
                if progress is not None:
                    progress[key] = min(item_total, start * units_per_repeat)

        for r in range(start, repeats):
            # The global RNGs are seeded with this seed, so stochastic FS methods are reproducible.
            seed = (self.random_state + r) % (2 ** 32)
            scores, from_cache = self._method_scores(m_info, ds_name, X, y, seed, data_id)
            cached += from_cache

            n_nan = int(np.isnan(scores).sum())
            if n_nan:
                issues.add(f"{n_nan} NaN scores were ranked last")
            # Rank by decreasing score. Ties (NaN included) are broken by a random permutation
            # seeded like the repetition, instead of following the column order.
            n_tied = n_features - np.unique(np.where(np.isnan(scores), -np.inf, scores)).size
            if n_tied:
                issues.add(f"{n_tied} tied scores were ordered at random")
            indices = self.rank(scores, seed)

            subset_info = {}
            for scale_name, percentages in self.scales.items():
                for p in percentages:
                    k = max(1, min(math.ceil(p * n_features), n_features))
                    subset_info[f"{scale_name}_{p}"] = (scale_name, p, k)

            unsupervised_results = {}
            supervised_results = {}

            # Evaluate in memory-bounded chunks instead of materialising every subset.
            for names in self._subset_chunks(subset_info, n_samples, X.dtype.itemsize):
                X_chunk = {n: X[:, indices[:subset_info[n][2]]] for n in names}
                if "unsupervised" in self.eval_type:
                    unsupervised_results.update(
                        unsupervised_eval_batch(
                            X_chunk, y,
                            avg_steps=self.unsupervised_iter,
                            n_jobs=inner_share(),
                            random_state=self.random_state,
                            warn=warn,
                        )
                    )
                if "supervised" in self.eval_type:
                    supervised_results.update(
                        supervised_eval_batch(
                            X_chunk, y,
                            classifier=classifier,
                            cv=self.cv,
                            avg_steps=self.supervised_iter,
                            n_jobs=inner_share(),
                            random_state=self.random_state,
                            warn=warn,
                        )
                    )
                del X_chunk

            if "custom" in self.eval_type:
                # Custom metrics drawing from the global RNGs see the same state whether the
                # scores were computed, read from the cache or the item resumed from a checkpoint.
                np.random.seed(seed)
                random.seed(seed)

            for scale_name, percentages in self.scales.items():
                rows = {met: {"Dataset": ds_name} for met in self.selected_metrics}
                clf_rows = {}

                for p in percentages:
                    subset_name = f"{scale_name}_{p}"
                    k = subset_info[subset_name][2]
                    current_res = {met: np.nan for met in self.selected_metrics}

                    if "unsupervised" in self.eval_type:
                        result = unsupervised_results[subset_name]
                        if "CLSACC" in current_res:
                            current_res["CLSACC"] = result["clsacc"]
                        if "NMI" in current_res:
                            current_res["NMI"] = result["nmi"]

                    if "supervised" in self.eval_type:
                        classifier_res = supervised_results[subset_name]
                        acc = np.mean([v["acc"] for v in classifier_res.values()])
                        auc = np.mean([v["auc"] for v in classifier_res.values()])
                        if "ACC" in current_res:
                            current_res["ACC"] = acc
                        if "AUC" in current_res:
                            current_res["AUC"] = auc

                        if self.save_classifier_results:
                            for clf_name, clf_res in classifier_res.items():
                                if clf_name not in clf_rows:
                                    clf_rows[clf_name] = {
                                        "ACC": {"Dataset": ds_name},
                                        "AUC": {"Dataset": ds_name},
                                    }
                                clf_rows[clf_name]["ACC"][p] = clf_res["acc"]
                                clf_rows[clf_name]["AUC"][p] = clf_res["auc"]

                    if "model_agnostic" in self.eval_type:
                        try:
                            res_map = MAP(X_df, indices[:k], benchmark=True)
                            if "MAP" in current_res:
                                current_res["MAP"] = res_map
                        except Exception as e:
                            issues.add(f"MAP failed: {type(e).__name__}: {e}")

                    if "custom" in self.eval_type:
                        X_subset = X[:, indices[:k]]
                        for c_name, c_func in self.custom_metrics.items():
                            try:
                                val = c_func(X, X_subset, y)
                                if c_name in current_res:
                                    current_res[c_name] = val
                            except Exception as e:
                                issues.add(f"{c_name} failed: {type(e).__name__}: {e}")

                    for met in self.selected_metrics:
                        rows[met][p] = current_res[met]

                for met in self.selected_metrics:
                    ds_results[scale_name][met].append(rows[met])

                if self.save_classifier_results:
                    for clf_name, metric_dicts in clf_rows.items():
                        classifier_results_all[scale_name].setdefault(
                            clf_name, {"ACC": [], "AUC": []}
                        )
                        classifier_results_all[scale_name][clf_name]["ACC"].append(
                            metric_dicts["ACC"]
                        )
                        classifier_results_all[scale_name][clf_name]["AUC"].append(
                            metric_dicts["AUC"]
                        )

            # One repeat finished: advance this item's progress (one writer per key).
            if progress is not None:
                progress[key] = min(item_total, (r + 1) * units_per_repeat)
            if checkpoint:
                try:
                    self._write_checkpoint(checkpoint, {
                        "fingerprint": ck_fingerprint, "method": name, "dataset": ds_name,
                        "repeats": repeats, "done": r + 1, "cached": cached,
                        "issues": sorted(issues),
                        "reps": self._pack_reps(ds_results, classifier_results_all)})
                except Exception as e:  # never fail the item because of its checkpoint
                    issues.add(f"checkpoint not written: {type(e).__name__}: {e}")
                    checkpoint = None

        stability, clf_stability = {}, {}
        if self.stability_metrics:
            stability = self._compute_stability(ds_results, n_features, inner_jobs)
            if self.save_classifier_results:
                for clf_name in {c for clfs in classifier_results_all.values() for c in clfs}:
                    clf_results = {s: clfs.get(clf_name, {}) for s, clfs in classifier_results_all.items()}
                    clf_stability[clf_name] = self._compute_stability(clf_results, n_features, inner_jobs)

        return {
            "ds": ds_name,
            "method": name,
            "status": "ok",
            "elapsed": time.time() - t0,
            "n_samples": n_samples,
            "n_features": n_features,
            "repeats": repeats,
            "cached": cached,
            "issues": sorted(issues),
            "notes": notes,
            "checkpoint": checkpoint,
            "ds_results": ds_results,
            "clf_results": classifier_results_all,
            "stability": stability,
            "clf_stability": clf_stability,
        }

    # ------------------------------------------------------------------
    # Stability (computed in the worker, saved by the main process)
    # ------------------------------------------------------------------

    @staticmethod
    def _stability_step(ks, percentages, row):
        y_values = [row.get(p, np.nan) for p in percentages]
        if len(y_values) < 2 or any(np.isnan(yv) for yv in y_values):
            return np.nan
        try:
            _, df_der = fsdem.approx_func(ks, y_values)
            return fsdem.stability(df_der, start=min(ks), end=max(ks))
        except Exception:
            return np.nan

    def _compute_stability(self, ds_results, n_features, inner_jobs=1):
        """Mean stability of the metric curves, per (scale, metric)."""
        jobs, job_keys = [], []
        for scale_name, percentages in self.scales.items():
            ks = [
                max(1, min(math.ceil(p * n_features), n_features))
                for p in percentages
            ]
            for metric in self.stability_metrics:
                if metric not in ds_results[scale_name]:
                    continue
                for row in ds_results[scale_name][metric]:
                    jobs.append((ks, percentages, row))
                    job_keys.append((scale_name, metric))
        if not jobs:
            return {}

        # fsdem >= 1.1 needs well under a millisecond per curve: no worker processes.
        vals = [self._stability_step(ks, percentages, row) for ks, percentages, row in jobs]
        grouped = defaultdict(list)
        for key, v in zip(job_keys, vals):
            grouped[key].append(v)
        return {key: (np.nanmean(v) if v else np.nan) for key, v in grouped.items()}

    # ------------------------------------------------------------------
    # Persistence (main process only)
    # ------------------------------------------------------------------

    @staticmethod
    def _read_csv_clean(fname):
        """Read a result CSV and merge duplicated header blocks left by older versions."""
        raw = pd.read_csv(fname, header=None, dtype=str)
        labels = raw.iloc[0].tolist()
        body = raw.iloc[1:].reset_index(drop=True)
        cols = {}
        for pos, lab in enumerate(labels):
            s = body.iloc[:, pos]
            cols[lab] = s if lab not in cols else cols[lab].combine_first(s)
        df = pd.DataFrame(cols)
        for c in df.columns:
            if c != "Dataset":
                df[c] = FSEVAL._to_float(df[c])
        return df

    @staticmethod
    def _to_float(s):
        """Exact text-to-float conversion; anything unparsable becomes NaN. pd.to_numeric and
        read_csv's default parser are off by one unit in the last place for many values, so
        values would drift each time a result file is read and rewritten."""
        try:
            return s.astype(float)
        except (ValueError, TypeError):
            def conv(v):
                try:
                    return float(v)
                except (ValueError, TypeError):
                    return np.nan
            return s.map(conv).astype(float)

    def _order_rows(self, df):
        """Stable sort by position in the dataset list; unknown datasets go last."""
        n_unknown = len(self._ds_order)
        rank = df["Dataset"].map(lambda d: self._ds_order.get(d, n_unknown)).to_numpy()
        return df.iloc[np.argsort(rank, kind="stable")].reset_index(drop=True)

    @staticmethod
    def _atomic_write(df, fname):
        tmp = fname + ".tmp"
        df.to_csv(tmp, index=False)
        os.replace(tmp, fname)

    def _upsert(self, fname, new_df, value_cols):
        """Replace the rows of new_df's datasets in fname, keep the rest, reorder, write."""
        cols = ["Dataset"] + list(value_cols)
        new_df = new_df.reindex(columns=cols)
        out = new_df
        if os.path.exists(fname):
            try:
                old_df = self._read_csv_clean(fname).reindex(columns=cols)
            except Exception as e:
                print(f"  WARNING: unreadable {fname} ({e}); moved to .corrupt")
                os.replace(fname, fname + ".corrupt")
                old_df = None
            if old_df is not None:
                old_df = old_df[~old_df["Dataset"].isin(new_df["Dataset"])]
                if not old_df.empty:
                    out = pd.concat([old_df, new_df], ignore_index=True)
        self._atomic_write(self._order_rows(out), fname)

    def _tidy_rows(self, rows, value_cols):
        df = pd.DataFrame(rows).rename(
            columns=lambda c: c if c == "Dataset" else self._col_label(c)
        )
        df = df.reindex(columns=["Dataset"] + value_cols)
        if not self.save_all:
            df = df.groupby("Dataset", as_index=False, sort=False)[value_cols].mean()
        return df

    def _save_results(self, method_name, ds_results):
        for scale_name, metric_data in ds_results.items():
            value_cols = self._pct_cols(scale_name)
            for metric, rows in metric_data.items():
                if not rows:
                    continue
                fname = self._metric_path(method_name, metric, scale_name)
                self._upsert(fname, self._tidy_rows(rows, value_cols), value_cols)

    def _save_classifier_results(self, method_name, ds_name, classifier_results_all):
        for scale_name, classifiers in classifier_results_all.items():
            value_cols = self._pct_cols(scale_name)
            for clf_name, metric_data in classifiers.items():
                for metric, rows in metric_data.items():
                    if not rows:
                        continue
                    fname = self._classifier_path(method_name, clf_name, metric, scale_name)
                    self._upsert(fname, self._tidy_rows(rows, value_cols), value_cols)

    def _save_stability(self, method_name, ds_name, stability, clf_name=None):
        for (scale_name, metric), val in stability.items():
            fname = self._stability_path(method_name, metric, scale_name, clf_name)
            row = pd.DataFrame([{"Dataset": ds_name, "Stability": val}])
            self._upsert(fname, row, ["Stability"])

    def _persist(self, res):
        self._save_results(res["method"], res["ds_results"])
        if self.save_classifier_results:
            self._save_classifier_results(res["method"], res["ds"], res["clf_results"])
        self._save_stability(res["method"], res["ds"], res["stability"])
        for clf_name, stability in res.get("clf_stability", {}).items():
            self._save_stability(res["method"], res["ds"], stability, clf_name)

    def _dump_unsaved(self, res):
        """Last resort: keep a computed result if writing the CSVs failed."""
        try:
            d = os.path.join(self.output_dir, "_unsaved")
            os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, f"{res['method']}_{res['ds']}.pkl"), "wb") as f:
                pickle.dump(res, f)
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Post-hoc refinement
    # ------------------------------------------------------------------

    @property
    def _warnings_raw(self):
        """Raw warnings file of the current session (workers append to it)."""
        session = getattr(self, "_session_now", None)
        return session.raw_path if session else os.path.join(self.output_dir, ".warnings.raw")

    def _settings_record(self):
        """The FSEVAL settings that determine results (paths and parallelism excluded)."""
        return {"cv": self.cv, "avg_steps": self.avg_steps, "supervised_iter": self.supervised_iter,
                "unsupervised_iter": self.unsupervised_iter, "random_state": self.random_state,
                "eval_type": sorted(self.eval_type), "metrics": list(self.selected_metrics),
                "stability": list(self.stability_metrics),
                "custom_metrics": {k: self._key_value(v) for k, v in self.custom_metrics.items()},
                "scales": {k: [self._col_label(p) for p in v] for k, v in self.scales.items()},
                "save_all": self.save_all, "save_classifier_results": self.save_classifier_results,
                "tie_break": "random"}

    def _options(self, **extra):
        return {"output_dir": os.path.abspath(self.output_dir), "data_dir": os.path.abspath(self.data_dir),
                "n_jobs": self.n_jobs,
                "ranking_cache": os.path.abspath(self.ranking_cache) if self.ranking_cache else False,
                "max_subset_gb": round(self.max_subset_bytes / 1024 ** 3, 3), **extra}

    @contextlib.contextmanager
    def _session(self, kind, record, options, write_log=True):
        """Open a session: its log files, and all warnings of every process routed to it.
        The caller's warning settings are restored afterwards."""
        session = _Session(self.output_dir, kind, record, options, self.n_jobs, write_log)
        self._session_now = session
        status = "finished"
        with warnings.catch_warnings():
            route_warnings(session.raw_path)
            try:
                yield session
            except KeyboardInterrupt:
                status = "interrupted (KeyboardInterrupt)"
                raise
            except BaseException as e:
                status = f"failed ({type(e).__name__}: {e})"
                raise
            finally:
                route_warnings(None)
                self._session_now = None
                session.close(status)

    def refine(self, datasets=None, verbose=True):
        """
        Normalise every result CSV in output_dir:
          * merge duplicated header blocks left by older versions,
          * sort percentage columns numerically,
          * order rows like `datasets` (default: the list of the last run()).
        Datasets not in the list are kept and placed last. Timing files are untouched.
        """
        _console_safe()
        if datasets is not None:
            self._ds_order = {d: i for i, d in enumerate(datasets)}
        n_files = 0
        for fname in sorted(glob.glob(os.path.join(self.output_dir, "*.csv"))):
            if os.path.basename(fname).startswith("time_analysis"):
                continue
            try:
                df = self._read_csv_clean(fname)
            except Exception:
                continue
            if "Dataset" not in df.columns:
                continue
            value_cols = [c for c in df.columns if c != "Dataset"]
            try:
                value_cols.sort(key=float)
            except ValueError:
                pass  # e.g. Stability files
            df = self._order_rows(df[["Dataset"] + value_cols])
            self._atomic_write(df, fname)
            n_files += 1
        if verbose:
            print(f"  Refined {n_files} result files (headers, column and dataset order)")

    # ------------------------------------------------------------------
    # Main entry
    # ------------------------------------------------------------------

    def run(self, datasets, methods, classifier=None, force=False):
        """Evaluate every method on every dataset (see the README). Each call is a session
        with its own log in output_dir/logs (see _Session)."""
        _console_safe()
        datasets, methods = list(datasets), list(methods)
        self._check_run_args(datasets, methods)
        self._set_classifier(classifier)
        record = {"kind": "run", "fseval": self._settings_record(), "datasets": datasets,
                  "methods": [_method_record(m) for m in methods], "classifier": self._clf_desc}
        with self._session("run", record, self._options(force=force)) as session:
            return self._run(session, datasets, methods, classifier, force)

    @staticmethod
    def _check_run_args(datasets, methods):
        """Fail before any work for argument errors that would otherwise surface per item."""
        if not datasets or not methods:
            raise ValueError("run() needs at least one dataset and one method")
        names = [str(d) for d in datasets]
        if len(set(names)) != len(names):
            raise ValueError(f"datasets listed more than once: {sorted({d for d in names if names.count(d) > 1})}")
        seen = set()
        for m in methods:
            if not isinstance(m, dict) or not {"name", "type", "func"} <= set(m):
                raise ValueError(f"a method must be a dict with 'name', 'type' and 'func': {m!r}")
            if m["type"] not in ("unsupervised", "supervised"):
                raise ValueError(f"method {m['name']}: type must be 'unsupervised' or 'supervised', got {m['type']!r}")
            if not callable(m["func"]):
                raise ValueError(f"method {m['name']}: func is not callable")
            if not isinstance(m.get("params", {}), dict):
                raise ValueError(f"method {m['name']}: params must be a dict")
            if m["name"] in seen:
                raise ValueError(f"method name {m['name']!r} is used twice; names identify result files")
            seen.add(m["name"])

    def _run(self, session, datasets, methods, classifier=None, force=False):
        global_start = time.time()

        datasets = list(datasets)
        self._ds_order = {d: i for i, d in enumerate(datasets)}
        self._set_classifier(classifier)
        manifest = self._load_manifest()
        fingerprints = {m["name"]: self._fingerprint(m) for m in methods}
        cache = {}

        work, skipped = [], []
        for ds_name in datasets:
            for m_info in methods:
                if force:
                    done, why = False, "forced"
                else:
                    done, why = self._method_is_complete(ds_name, m_info, manifest, cache)
                if done:
                    skipped.append((ds_name, m_info["name"], why))
                else:
                    work.append((ds_name, m_info))

        # Longest items first: the estimated cost of an item is samples x features x repetitions
        # (the evaluation settings are the same for every item). Equal costs keep the list order.
        shapes = {ds: _shape(ds, self.data_dir) for ds in {ds for ds, _ in work}}

        def _cost(item):
            ds, m_info = item
            n_d = shapes[ds][0] * shapes[ds][1] if shapes[ds] else 0
            return n_d * (self.avg_steps if m_info.get("stochastic", False) else 1)

        work.sort(key=_cost, reverse=True)
        if force:  # forced items start from repetition 1
            for ds, m in work:
                try:
                    os.remove(self._checkpoint_path(m["name"], ds))
                except OSError:
                    pass
        n_work = len(work)
        n_skip = len(skipped)
        n_outer, inner_jobs = self._allocate_cores(n_work)

        units_per_repeat = self._units_per_repeat()
        item_units = {}
        for ds_name, m_info in work:
            repeats = self.avg_steps if m_info.get("stochastic", False) else 1
            item_units[self._key(ds_name, m_info["name"])] = repeats * units_per_repeat
        total_units = sum(item_units.values())

        print()
        print("╔══════════════════════════════════════════════════════════╗")
        print("║                    FSEVAL  -  Running                    ║")
        print("╚══════════════════════════════════════════════════════════╝")
        print(f"  Datasets     : {len(datasets)}")
        print(f"  Methods      : {len(methods)}  ({', '.join(m['name'] for m in methods)})")
        print(f"  Metrics      : {', '.join(self.selected_metrics)}")
        print(f"  Scales       : {', '.join(self.scales.keys())}")
        print(f"  Work items   : {n_work} to run,  {n_skip} already done")
        print(f"  Logical CPUs : {self.n_cores}  "
              f"(outer={n_outer},  inner/worker={inner_jobs}, more when items finish)")
        print("  Order        : largest first (samples x features x repetitions)")
        print(f"  Progress     : {total_units} steps  "
              f"({units_per_repeat} per method run)")
        print(f"  Output       : {self.output_dir}/")
        print(f"  Log          : {session.rel(session.log_path)}")
        print("────────────────────────────────────────────────────────────")
        session.log(f"Work items: {n_work} to run, {n_skip} already done; "
                    f"{len(datasets)} datasets x {len(methods)} methods")
        session.log(f"CPUs: {self.n_cores} (outer={n_outer}, inner/worker={inner_jobs} growing as items "
                    f"finish; {inner_jobs} threads per outer worker, 1 per inner worker); "
                    f"progress: {total_units} steps")
        session.log("Order (largest first): " + ", ".join(
            f"{m['name']}/{ds}" + ("" if shapes[ds] else " (shape unknown)") for ds, m in work))

        # Column widths for the per-item report lines.
        w_m = max([len(m["name"]) for m in methods] + [6])
        w_ds = max([len(str(d)) for d in datasets] + [7])

        for ds, m, why in skipped:
            line = f"{'SKIP':<4} {m:<{w_m}}  {ds:<{w_ds}}  {why}"
            print("  " + line)
            session.log(line)

        if n_work == 0:
            print("\n  Nothing left to do.")
            session.log("Nothing left to do")
            self.refine(datasets)
            print("════════════════════════════════════════════════════════════\n")
            return

        print()

        manager = Manager()
        progress = manager.dict()  # one writer per key, so no lock is needed
        # Items not finished yet, read by the workers to size their inner pools (see _run_one_inner).
        sched = manager.dict({"unfinished": n_work})

        if HAS_TQDM:
            bar = _progress_bar(total_units, "step", mininterval=0.5)
        else:
            bar = None
        last_print = [0]

        stop_poll = threading.Event()
        # Redraw often in a terminal or notebook; rarely when output goes to a file.
        poll_interval = 0.5 if _interactive() else 30.0
        last_log = [time.time()]

        def _poll():
            while not stop_poll.is_set():
                try:
                    cur = sum(progress.values())
                except Exception:
                    break
                if time.time() - last_log[0] >= _PROGRESS_LOG_EVERY:
                    session.progress(cur, total_units, "steps")
                    last_log[0] = time.time()
                if bar is not None:
                    bar.n = cur
                    bar.refresh()
                elif cur - last_print[0] >= max(1, total_units // 50):
                    pct = 100.0 * cur / total_units if total_units else 0
                    print(
                        f"\r  Progress  {cur}/{total_units} ({pct:.2f}%)  "
                        f"elapsed {self._fmt_time(time.time() - global_start)}",
                        end="",
                        flush=True,
                    )
                    last_print[0] = cur
                stop_poll.wait(poll_interval)

        poller = threading.Thread(target=_poll, daemon=True)
        poller.start()

        n_failed = [0]

        def _report(res):
            status = res.get("status", "?")
            if status != "ok":
                n_failed[0] += 1
            elapsed = self._fmt_time(res.get("elapsed", 0))
            total_so_far = self._fmt_time(time.time() - global_start)
            if status == "ok":
                shape = f"{res['n_samples']}x{res['n_features']}"
                cached = res.get("cached", 0)
                note = f", scores cached {cached}/{res['repeats']}" if cached else ""
                note += "".join(f", {n}" for n in res.get("notes", []))
                msg = (
                    f"  {'OK':<4} {res['method']:<{w_m}}  {res['ds']:<{w_ds}}  "
                    f"{shape:<12}  {elapsed}  (total {total_so_far}{note})"
                )
            else:
                detail = f" {res['detail']}" if res.get("detail") else ""
                detail += "".join(f"; {n}" for n in res.get("notes", []))
                msg = (
                    f"  {'FAIL':<4} {res['method']:<{w_m}}  {res['ds']:<{w_ds}}  "
                    f"{'':<12}  {elapsed}  ({status}){detail}"
                )
            for issue in res.get("issues", []):
                msg += f"\n       ! {issue}"
            session.log(msg.strip())
            if bar is not None:
                bar.write(msg)
            else:
                print()
                print(msg)

        def make_iter(mode):
            # One item per task, dispatched in the (largest-first) order of `work`.
            return Parallel(n_jobs=n_outer, batch_size=1, return_as=mode)(
                delayed(self._run_one)(
                    ds, m, classifier, inner_jobs,
                    progress, self._key(ds, m["name"]), units_per_repeat, sched, n_outer,
                )
                for ds, m in work
            )

        # Thread budget: an outer worker gets threads for its share of the CPUs (used while it
        # computes feature scores); inner workers get 1 thread each (see _run_one_inner).
        config = contextlib.ExitStack()
        config.enter_context(parallel_config(backend="loky", inner_max_num_threads=inner_jobs))
        n_received = 0
        try:
            try:
                results_iter = make_iter("generator_unordered")
            except (TypeError, ValueError):
                results_iter = make_iter("generator")  # older joblib

            for res in results_iter:
                n_received += 1
                sched["unfinished"] = n_work - n_received
                if res.get("status") == "ok":
                    try:
                        # Marked first, so an interruption while writing the result files makes
                        # the item incomplete instead of "complete, predates manifest".
                        manifest.setdefault(self._manifest_key(res["method"]), {})[res["ds"]] = self._SAVING
                        self._save_manifest(manifest)
                        self._persist(res)
                        manifest.setdefault(self._manifest_key(res["method"]), {})[res["ds"]] = \
                            fingerprints[res["method"]]
                        self._save_manifest(manifest)
                        if res.get("checkpoint"):  # saved: the checkpoint is no longer needed
                            try:
                                os.remove(res["checkpoint"])
                            except OSError:
                                pass
                    except Exception as e:
                        res["status"] = "save_failed"
                        res["detail"] = f"{type(e).__name__}: {e}"
                        self._dump_unsaved(res)
                # finished items count as fully done, even when they failed
                progress[self._key(res["ds"], res["method"])] = \
                    item_units.get(self._key(res["ds"], res["method"]), 0)
                _report(res)
        finally:
            config.close()
            stop_poll.set()
            poller.join(timeout=2.0)
            try:
                final = sum(progress.values())
            except Exception:
                final = total_units
            if bar is not None:
                bar.n = final
                bar.refresh()
                bar.close()
            else:
                print()
            manager.shutdown()

        print("────────────────────────────────────────────────────────────")
        self.refine(datasets)
        total_elapsed = time.time() - global_start
        print(f"  All done in {self._fmt_time(total_elapsed)}")
        kept = sorted(glob.glob(os.path.join(self.output_dir, "partial", "*.json")))
        if kept:
            print(f"  Checkpoints  : {len(kept)} kept in {_Session.rel(os.path.dirname(kept[0]))}/ "
                  f"(unfinished items continue from them)")
            session.log(f"Checkpoints kept for unfinished items: {', '.join(os.path.basename(p) for p in kept)}")
        session.log(f"Done: {n_work - n_failed[0]} of {n_work} work items ok, {n_failed[0]} failed")
        n_warn = session.collect_warnings()
        if n_warn:
            print(f"  Warnings     : {n_warn} distinct, see {session.rel(session.warnings_path)}")
        print(f"  Log          : {session.rel(session.log_path)}")
        print("════════════════════════════════════════════════════════════")
        print()

    # ------------------------------------------------------------------
    # Runtime analysis
    # ------------------------------------------------------------------

    def timer(self, methods, vary_param="both", time_limit=3600,
              sizes=(1000, 2000, 3000, 5000, 7500, 10000, 15000, 20000), fixed=100,
              threads=1, repeats=3, resume=True):
        """
        Runtime of each method as the data grows: the number of features (with `fixed`
        samples) and/or the number of samples (with `fixed` features) takes the values in
        `sizes`. Data: sklearn's make_classification with 5 classes, seeded with random_state;
        supervised methods also receive the labels.

        Every call runs in its own process, pinned to `threads` CPUs with BLAS, OpenMP,
        torch and joblib limited to `threads` threads, after one untimed warm-up call on
        small data. The series of different (method, direction) pairs run concurrently,
        each call on its own physical cores, as far as the CPUs allowed by n_jobs suffice;
        with too few CPUs they run one after another. A call still running after `time_limit` seconds is stopped; the method
        is marked -1 there and at larger sizes. A failed call is NaN, and larger sizes are
        not run. Calls are repeated while their total stays under 10 s (at most `repeats`
        runs) and the median is reported.

        Writes time_analysis_features.csv and time_analysis_instances.csv (seconds, one row
        per method) after every call, and time_analysis_exponents.csv: the slope of
        log(time) against log(size) per method, its empirical complexity exponent. With
        resume=True an interrupted analysis continues where it stopped.
        """
        _console_safe()
        experiments = [e for e in ("features", "instances") if vary_param in (e, "both")]
        if not experiments:
            raise ValueError("vary_param must be 'features', 'instances' or 'both'")
        sizes = sorted({int(v) for v in sizes})
        settings = {"sizes": sizes, "fixed": int(fixed), "threads": int(threads),
                    "repeats": int(repeats), "time_limit": float(time_limit),
                    "random_state": int(self.random_state), "data": "make_classification, 5 classes",
                    "methods": {m["name"]: self._timer_fingerprint(m) for m in methods}}
        record = {"kind": "timer", "experiments": experiments, **json.loads(json.dumps(settings))}
        settings_path = os.path.join(self.output_dir, "time_analysis_settings.json")
        tables, changed = {}, set()
        if resume and os.path.exists(settings_path):
            with open(settings_path, encoding="utf-8") as fh:
                old = json.load(fh)
            old_methods = old.pop("methods", {})
            new_core = {k: v for k, v in settings.items() if k != "methods"}
            if old != new_core:
                raise ValueError(f"{self.output_dir} holds a runtime analysis with other settings "
                                 f"(see {settings_path}); use another output_dir or resume=False")
            changed = {n for n, fp in settings["methods"].items() if n in old_methods and old_methods[n] != fp}
            settings["methods"] = {**old_methods, **settings["methods"]}
        for exp in experiments:
            path = os.path.join(self.output_dir, f"time_analysis_{exp}.csv")
            table = pd.DataFrame(index=pd.Index([], name="Method"), columns=sizes, dtype=float)
            if resume and os.path.exists(path):
                old_t = read_csv_exact(path, index_col="Method")
                old_t.columns = [int(float(c)) for c in old_t.columns]
                table = old_t.reindex(columns=sizes)
            for m in methods:
                if m["name"] not in table.index or m["name"] in changed:
                    table.loc[m["name"]] = np.nan
            tables[exp] = table
        with open(settings_path, "w", encoding="utf-8") as fh:
            json.dump(settings, fh, indent=1)

        with self._session("timer", record, self._options(resume=resume)) as session:
            ctx = _process_context()
            if ctx.get_start_method() != "fork":
                _check_spawnable(methods)
            n_threads = _os_threads()
            session.log(f"Timed calls start with multiprocessing '{ctx.get_start_method()}' "
                        f"from a process with {n_threads} thread(s)")
            if n_threads > 1 and ctx.get_start_method() == "fork":
                print(f"  Note         : this process runs {n_threads} threads (e.g. left by run()); forking it "
                      f"can rarely stall a timed call. For the cleanest timing, call timer() in its own script.")
            slots = _cpu_slots(self.n_cores, threads)
            w_m = max([len(m["name"]) for m in methods] + [6])
            print()
            print("╔══════════════════════════════════════════════════════════╗")
            print("║                FSEVAL  -  Runtime analysis               ║")
            print("╚══════════════════════════════════════════════════════════╝")
            print(f"  Methods      : {len(methods)}  ({', '.join(m['name'] for m in methods)})")
            print(f"  Varied       : {', '.join(experiments)}  (the other dimension fixed at {fixed})")
            print(f"  Sizes        : {', '.join(str(v) for v in sizes)}")
            print(f"  Threads      : {threads} per call;  time limit {self._fmt_time(time_limit)} per call")
            print(f"  Concurrent   : up to {len(slots)} calls, each on its own "
                  f"{'CPU' if threads == 1 else f'{threads} CPUs'}")
            print(f"  Output       : {self.output_dir}/")
            print(f"  Log          : {session.rel(session.log_path)}")
            print("────────────────────────────────────────────────────────────")
            start = time.time()
            paths = {exp: os.path.join(self.output_dir, f"time_analysis_{exp}.csv") for exp in experiments}
            # One series per (method, direction): its sizes run in increasing order, one at a time,
            # because a stopped or failed size ends the series. Different series run concurrently.
            series = [{"exp": exp, "m": m, "pos": 0, "busy": False}
                      for m in methods for exp in experiments]
            total = int(sum(tables[sr["exp"]].loc[sr["m"]["name"], sizes].isna().sum() for sr in series))
            session.log(f"Calls to time: {total}; up to {len(slots)} concurrent, {threads} thread(s) each")
            # Redraw often in a terminal or notebook; rarely when output goes to a file.
            redraw = 0.5 if _interactive() else 30.0
            last_log = [time.time()]
            bar = _progress_bar(total, "call", mininterval=redraw) if HAS_TQDM and total else None
            done = [0]

            def advance(k):
                done[0] += k
                if bar is not None:
                    bar.update(k)

            def report(msg):
                session.log(msg.strip())
                if bar is not None:
                    bar.write(msg)
                else:
                    print(f"{msg}   [{done[0]}/{total}]", flush=True)

            def fill(sr, value):
                table, name = tables[sr["exp"]], sr["m"]["name"]
                rest = sizes[sr["pos"]:]
                advance(int(table.loc[name, rest].isna().sum()))
                for size in rest:
                    table.loc[name, size] = value
                sr["pos"] = len(sizes)

            def next_size(sr):
                """The next size of a series still to time (None when the series is complete)."""
                table, name = tables[sr["exp"]], sr["m"]["name"]
                while sr["pos"] < len(sizes):
                    current = table.loc[name, sizes[sr["pos"]]]
                    if pd.isna(current):
                        return sizes[sr["pos"]]
                    sr["pos"] += 1
                    if current < 0:  # stopped in an earlier session
                        fill(sr, -1.0)
                return None

            free, running = list(slots), {}
            while True:
                for sr in series:
                    if not free:
                        break
                    if sr["busy"]:
                        continue
                    size = next_size(sr)
                    if size is None:
                        continue
                    n, d = (fixed, size) if sr["exp"] == "features" else (size, fixed)
                    slot = free.pop(0)
                    warn = (self._warnings_raw, f"{sr['m']['name']}, {n}x{d} (timer)")
                    route_warnings(*warn)
                    proc, conn = _start_call(ctx, sr["m"], n, d, self.random_state, threads, repeats,
                                             slot, warn)
                    running[conn] = {"sr": sr, "proc": proc, "slot": slot, "n": n, "d": d, "size": size,
                                     "deadline": time.time() + time_limit + _START_GRACE}
                    sr["busy"] = True
                if not running:
                    break
                wait_for = min(redraw, max(0.0, min(r["deadline"] for r in running.values()) - time.time()))
                if bar is not None:
                    bar.refresh()
                if time.time() - last_log[0] >= _PROGRESS_LOG_EVERY:
                    session.progress(done[0], total, "calls")
                    last_log[0] = time.time()
                finished = []
                for conn in _wait_connections(list(running), wait_for):
                    r = running[conn]
                    try:
                        status, value = conn.recv()
                    except EOFError:
                        r["proc"].join(5)
                        status, value = "error", f"process ended without a result (exit code {r['proc'].exitcode})"
                    if status == "started":  # imports done: the limit covers warm-up and data
                        r["deadline"] = time.time() + time_limit
                        continue
                    if status == "ready":  # setup done: the timed call gets its own allowance
                        r["deadline"] = time.time() + time_limit + _REPEAT_BUDGET
                        continue
                    finished.append((conn, status, value))
                now = time.time()
                finished += [(conn, "timeout", None) for conn, r in running.items()
                             if now >= r["deadline"] and all(conn is not f[0] for f in finished)]
                for conn, status, value in finished:
                    r = running.pop(conn)
                    if r["proc"].is_alive():
                        r["proc"].kill()
                    r["proc"].join(5)
                    conn.close()
                    free.append(r["slot"])
                    sr, name, exp = r["sr"], r["sr"]["m"]["name"], r["sr"]["exp"]
                    sr["busy"] = False
                    table = tables[exp]
                    if status == "ok":
                        table.loc[name, r["size"]] = value
                        sr["pos"] += 1
                        advance(1)
                        tag, text = "OK  ", f"{value:.3g} s"
                    elif status == "timeout":
                        fill(sr, -1.0)
                        tag, text = "STOP", f"over {self._fmt_time(time_limit)}, larger sizes not run"
                    else:
                        fill(sr, np.nan)
                        tag, text = "FAIL", f"{value}; larger sizes not run"
                    self._atomic_write(table.reset_index(), paths[exp])
                    report(f"  {tag} {name:<{w_m}}  {r['n']:>6} x {r['d']:<6}  {text}")
            if bar is not None:
                bar.close()
            for exp in experiments:
                self._atomic_write(tables[exp].reset_index(), paths[exp])

            rows = {}
            exp_path = os.path.join(self.output_dir, "time_analysis_exponents.csv")
            if os.path.exists(exp_path):
                rows = read_csv_exact(exp_path, index_col="Method").to_dict("index")
            for exp, table in tables.items():
                for name, row in table.iterrows():
                    ok = row[(row > 0) & row.notna()]
                    slope = (np.polyfit(np.log(ok.index.astype(float)), np.log(ok.to_numpy(float)), 1)[0]
                             if len(ok) >= 3 else np.nan)
                    rows.setdefault(name, {})[exp] = slope
            exps = pd.DataFrame.from_dict(rows, orient="index").reindex(columns=["features", "instances"])
            exps.index.name = "Method"
            self._atomic_write(exps.reset_index(), exp_path)
            print("────────────────────────────────────────────────────────────")
            print(f"  All done in {self._fmt_time(time.time() - start)}")
            print(f"  Results      : time_analysis_{{{','.join(experiments)}}}.csv, time_analysis_exponents.csv")
            session.log(f"Done: {done[0]} of {total} calls finished")
            n_warn = session.collect_warnings()
            if n_warn:
                print(f"  Warnings     : {n_warn} distinct, see {session.rel(session.warnings_path)}")
            print(f"  Log          : {session.rel(session.log_path)}")
            print("════════════════════════════════════════════════════════════")
            print()

    @staticmethod
    def _timer_fingerprint(m_info):
        func = m_info.get("func")
        try:
            source = hashlib.sha1(inspect.getsource(func).encode()).hexdigest()
        except (OSError, TypeError):
            source = None
        return {"type": m_info["type"], "func": getattr(func, "__qualname__", type(func).__name__),
                "source": source, "params": repr(sorted(m_info.get("params", {}).items()))}


# ----------------------------------------------------------------------
# Runtime analysis: one process per timed call
# ----------------------------------------------------------------------

_REPEAT_BUDGET = 10.0  # seconds: fast calls are repeated while their total stays below this
_START_GRACE = 120.0  # seconds for a timed process to start Python and import (spawn), not timed


def _os_threads():
    """Threads of this process as the OS counts them (BLAS and OpenMP pools included)."""
    try:
        return len(os.listdir("/proc/self/task"))
    except OSError:
        return threading.active_count()


def _process_context():
    """Linux: fork, so the timed calls inherit the parent's state (settings such as
    algs.set_solver, methods defined anywhere, lambdas and notebook functions included) and need
    no pickling. Elsewhere spawn, Python's default there: on macOS, system libraries (Accelerate)
    are not fork-safe, and Windows has no fork."""
    import multiprocessing as mp
    return mp.get_context("fork" if sys.platform.startswith("linux") else "spawn")


def _check_spawnable(methods):
    """With spawn, each timed call gets its method by pickling, so it must be a function that a
    new process can import: defined at module level in a .py file (a script's own functions work
    when the script guards its code with `if __name__ == "__main__":`)."""
    bad = []
    for m in methods:
        func = m["func"]
        try:
            pickle.dumps((func, m.get("params", {})))
            if getattr(func, "__module__", None) == "__main__" and _in_notebook():
                raise TypeError("defined in a notebook")
        except Exception as e:
            bad.append(f"{m['name']} ({type(e).__name__}: {str(e)[:80]})")
    if bad:
        raise ValueError(
            "On this platform timer() runs each call in a new Python process (spawn), which must be "
            "able to import the method: define it at module level in a .py file, not as a lambda, a "
            "nested function or in a notebook. Not importable: " + "; ".join(bad))


def _limit_threads(threads, cpus=None):
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "LOKY_MAX_CPU_COUNT"):
        os.environ[var] = str(threads)
    if hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, cpus or sorted(os.sched_getaffinity(0))[:threads])
    try:  # if memory runs out, the kernel stops a timed call, never FSEVAL or other programs
        with open("/proc/self/oom_score_adj", "w") as fh:
            fh.write("1000")
    except OSError:
        pass
    from threadpoolctl import threadpool_limits
    return threadpool_limits(threads)


def _timed_child(conn, func, fs_type, params, n, d, seed, threads, repeats, cpus=None, warn=None):
    """Runs in its own process: limits threads, builds the data, warms up, times the call."""
    try:
        if warn is not None:  # spawned processes do not inherit the warning routing
            route_warnings(*warn)
        limits = _limit_threads(threads, cpus)
        from sklearn.datasets import make_classification
        conn.send(("started", None))  # interpreter start and imports are not the method's time

        def data(n_, d_):
            return make_classification(n_samples=n_, n_features=d_, n_informative=min(d_, 10),
                                       n_redundant=0, n_classes=5, n_clusters_per_class=1,
                                       random_state=seed)

        def call(X, y):
            return func(X, **params) if fs_type == "unsupervised" else func(X, y, **params)

        try:
            call(*data(100, 100))  # warm-up: imports, thread pools, first-call costs
        except Exception:
            pass
        if "torch" in sys.modules:
            sys.modules["torch"].set_num_threads(threads)
        X, y = data(n, d)
        conn.send(("ready", None))
        runs = []
        while True:
            np.random.seed(seed)
            t0 = time.perf_counter()
            call(X, y)
            runs.append(time.perf_counter() - t0)
            if len(runs) >= repeats or sum(runs) >= _REPEAT_BUDGET:
                break
        conn.send(("ok", float(np.median(runs))))
        del limits
    except BaseException as e:
        conn.send(("error", f"{type(e).__name__}: {str(e)[:200]}"))
    finally:
        conn.close()


def _cpu_slots(n_cores, threads):
    """Disjoint CPU sets of `threads` CPUs, one per concurrent timed call, taken from the CPUs
    this process may use, one logical CPU per physical core (hyperthread siblings would share
    a core). Without CPU affinity (not Linux), calls are not pinned."""
    if not hasattr(os, "sched_getaffinity"):
        return [None] * max(1, n_cores // threads)
    cores = {}
    for cpu in sorted(os.sched_getaffinity(0)):
        try:
            with open(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list") as fh:
                key = fh.read().strip()
        except OSError:
            key = str(cpu)
        cores.setdefault(key, cpu)
    cpus = sorted(cores.values())[:n_cores]
    if len(cpus) < threads:
        return [cpus]
    return [cpus[i * threads:(i + 1) * threads] for i in range(len(cpus) // threads)]


def _start_call(ctx, m_info, n, d, seed, threads, repeats, cpus, warn=None):
    """Starts one timed call in a child process; returns (process, connection)."""
    recv, send = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=_timed_child, daemon=True,
                       args=(send, m_info["func"], m_info["type"], m_info.get("params", {}),
                             n, d, seed, threads, repeats, cpus, warn))
    proc.start()
    send.close()
    return proc, recv


def _wait_connections(conns, timeout):
    from multiprocessing.connection import wait
    return wait(conns, timeout)
