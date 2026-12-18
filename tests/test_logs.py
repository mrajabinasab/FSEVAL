import glob
import hashlib
import json
import os
import re
import sys
import types
import warnings

import numpy as np

from sdufseval import fseval as F

NAME = re.compile(r"^(run|timer|load_rankings)_\d{8}T\d{6}Z_[0-9a-f]{8}(-\d+)?(\.log|_warnings\.log)$")


def variance(X):
    return np.var(X, axis=0)


VAR = {"name": "Var", "type": "unsupervised", "func": variance}


def logs(fs, pattern="*"):
    """Session files matching pattern; "*.log" patterns leave out the warnings logs."""
    paths = sorted(glob.glob(os.path.join(fs.output_dir, "logs", pattern)))
    if pattern.endswith("*.log"):
        paths = [p for p in paths if not p.endswith("_warnings.log")]
    return paths


def settings_block(text):
    block = text.split("separators=(',', ':'))\n", 1)[1].split("\n\n[Options]", 1)[0]
    return json.loads(block)


def test_run_log_name_header_and_hash(make_fseval):
    fs = make_fseval()
    fs.run(["toy", "toy2"], [VAR])
    (path,) = logs(fs, "run_*.log")
    name = os.path.basename(path)
    assert NAME.match(name)
    text = open(path, encoding="utf-8").read()
    record = settings_block(text)
    digest = hashlib.sha1(json.dumps(record, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert f"Settings hash: {digest}" in text and name.endswith(f"_{digest[:8]}.log")
    assert record["datasets"] == ["toy", "toy2"] and record["methods"][0]["name"] == "Var"
    assert record["methods"][0]["source_sha1"]  # the method's code is part of the settings
    for section in ("[Options]", "[Environment]", "Packages     :", "[Log]"):
        assert section in text
    assert re.search(r"OK   Var\s+toy ", text) and "Session finished" in text
    warned = logs(fs, "*_warnings.log")
    assert ("Warnings: none" in text) == (not warned)
    if warned:  # the warnings log pairs with the session log
        assert warned == [path[:-len(".log")] + "_warnings.log"]


def test_equal_settings_share_the_hash_and_changes_alter_it(make_fseval):
    fs = make_fseval()
    fs.run(["toy"], [VAR])
    fs.run(["toy"], [VAR])  # resumed: nothing left to do
    make_fseval(random_state=7).run(["toy"], [VAR])
    paths = sorted(logs(fs, "run_*.log"), key=os.path.getmtime)  # same second: order by time
    names = [os.path.basename(p) for p in paths]
    assert len(names) == 3 and all(NAME.match(n) for n in names)
    hashes = [n.rsplit("_", 1)[1][:8] for n in names]
    assert len(set(hashes[:2])) == 1 and hashes[2] != hashes[0]
    assert "Nothing left to do" in open(paths[1], encoding="utf-8").read()


def test_timer_and_load_rankings_sessions(make_fseval):
    fs = make_fseval()
    fs.timer([VAR], vary_param="features", sizes=(30, 40), fixed=20, time_limit=30)
    (path,) = logs(fs, "timer_*.log")
    text = open(path, encoding="utf-8").read()
    assert settings_block(text)["sizes"] == [30, 40] and "OK   Var" in text
    fs.run(["toy"], [VAR])
    fs.load_rankings("toy", VAR)
    assert not logs(fs, "load_rankings_*")  # no log, and no warnings file without warnings

    def noisy(X):
        warnings.warn("noisy ranking", RuntimeWarning)
        return np.var(X, axis=0)

    fs.load_rankings("toy", {"name": "Noisy", "type": "unsupervised", "func": noisy}, compute=True)
    (wpath,) = logs(fs, "load_rankings_*")
    assert NAME.match(os.path.basename(wpath)) and "noisy ranking" in open(wpath, encoding="utf-8").read()


def test_interrupted_session_is_logged(make_fseval):
    fs = make_fseval()
    try:
        with fs._session("run", {"x": 1}, fs._options()) as s:
            s.log("working")
            raise KeyboardInterrupt
    except KeyboardInterrupt:
        pass
    assert "Session interrupted" in open(logs(fs, "run_*.log")[0], encoding="utf-8").read()


def test_notebook_gets_the_colour_bar(monkeypatch):
    class ZMQInteractiveShell:
        pass

    fake = types.SimpleNamespace(get_ipython=lambda: ZMQInteractiveShell())
    monkeypatch.setitem(sys.modules, "IPython", fake)
    monkeypatch.setattr(F.sys.stderr, "isatty", lambda: False, raising=False)
    monkeypatch.delenv("NO_COLOR", raising=False)
    assert F._interactive() and F._bar_style() == "truecolour"


def test_sessions_of_one_script_run_are_linked(make_fseval):
    fs = make_fseval()
    fs.run(["toy"], [VAR])
    fs.timer([VAR], vary_param="features", sizes=(30, 40), fixed=20, time_limit=30)
    run_log, = logs(fs, "run_*.log")
    timer_log, = logs(fs, "timer_*.log")
    ids = [re.search(r"Script run   : (\S+)", open(p, encoding="utf-8").read()).group(1) for p in (run_log, timer_log)]
    assert ids[0] == ids[1] and ids[0].endswith(f"-{os.getpid()}")
    assert os.path.basename(run_log)[:-len(".log")] in open(timer_log, encoding="utf-8").read().split("[Settings]")[0]
