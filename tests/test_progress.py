import re

from sdufseval import fseval as F

ANSI = re.compile(r"\x1b\[[0-9;]*m")


def test_bar_has_fixed_width_in_every_style():
    for style in ("ascii", "unicode", "colour", "truecolour"):
        widths = {len(ANSI.sub("", F._track(p, style))) for p in (0, 0.013, 0.42, 0.999, 1, 1.5)}
        assert len(widths) == 1, style


def test_plain_styles_have_no_escape_codes():
    for style in ("ascii", "unicode"):
        assert "\x1b" not in F._track(0.42, style)


def test_log_files_get_the_ascii_bar(monkeypatch):
    monkeypatch.setattr(F.sys.stderr, "isatty", lambda: False, raising=False)
    assert F._bar_style() == "ascii"


def test_console_without_box_characters_gets_ascii(monkeypatch):
    import io
    raw = io.BytesIO()
    # Windows, output redirected to a file; newline fixed so the check is the same on every platform
    stream = io.TextIOWrapper(raw, encoding="cp1252", newline="\n")
    monkeypatch.setattr(F.sys, "stdout", stream)
    F._console_safe()
    print("╔══ FSEVAL ══╗ ║ ─ ·")
    stream.flush()
    assert raw.getvalue().decode("cp1252") == "+== FSEVAL ==+ | - ·\n"  # · exists in cp1252
