"""MARS: Magnitude-Aware Rank Statistics.

Input: long-format CSV with columns observation (e.g. dataset), subject (e.g. method), value (higher is better)
and optionally run (repeated runs of the same subject on the same observation).
"""
import os
import math
import operator
import argparse
import warnings
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon, friedmanchisquare, studentized_range, rankdata

warnings.simplefilter(action="ignore", category=FutureWarning)
warnings.simplefilter(action="ignore", category=UserWarning)

GAMMA_MAX = 10.0


# ----------------------------------------------------------------------------------------------
# Figure style: every size is given at final print size (inches, points), so fonts print at exactly font_size
# when a figure is included without scaling, e.g. \\includegraphics{x_mars.pdf}. The default width of 3.2 in fits one
# column of a two-column format such as AAAI (3.3 in) and two figures side by side on a 6.5 in text width.
# ----------------------------------------------------------------------------------------------
from dataclasses import dataclass, replace as _replace
import matplotlib as mpl

SERIF = ["Times New Roman", "Liberation Serif", "TeX Gyre Termes", "Times", "Nimbus Roman", "DejaVu Serif"]


@dataclass
class FigStyle:
    width: float = 3.2            # figure width in inches
    font_size: float = 9.0        # all text (names, scores, ticks) in points
    title_size: float = 9.0       # title in points (bold)
    line_width: float = 0.8       # axis and connector lines in points
    clique_width: float = 2.6     # clique bars in points
    row_gap: float = 1.15         # vertical space per text line, in multiples of font_size
    show_title: bool = True
    score_label: str = ""         # prefix of the score line; "" = "Rank" (standard) or "MARS Score" (MARS)


STYLE = FigStyle()


def set_style(**kwargs):
    """Change the default figure style, e.g. set_style(width=3.3, font_size=9)."""
    global STYLE
    STYLE = _replace(STYLE, **{k: v for k, v in kwargs.items() if v is not None})
    return STYLE


def _rc(st):
    mpl.rcParams.update({"font.family": "serif", "font.serif": SERIF, "mathtext.fontset": "stix",
                         "font.size": st.font_size, "pdf.fonttype": 42, "ps.fonttype": 42,
                         "axes.linewidth": st.line_width, "savefig.pad_inches": 0.02})


# ----------------------------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------------------------
def to_matrix(df):
    """Return (X, names, run_sd): X is the (N, k) matrix of values (mean over runs if a run column is present),
    run_sd the (N, k) matrix of run-to-run standard deviations (None without runs). Observations without a value for
    every subject are dropped with a warning, since rank-based comparisons require complete blocks."""
    if "run" in df.columns and df.groupby(["observation", "subject"]).size().max() > 1:
        g = df.groupby(["observation", "subject"])["value"]
        X, S = g.mean().unstack(), g.std(ddof=1).unstack()
    else:
        X, S = df.pivot(index="observation", columns="subject", values="value"), None
    incomplete = X.index[X.isna().any(axis=1)]
    if len(incomplete):
        warnings.warn(f"dropping observations with missing values: {', '.join(map(str, incomplete))}", stacklevel=2)
        print(f"note: dropping observations with missing values: {', '.join(map(str, incomplete))}")
        X = X.drop(index=incomplete)
    names = list(X.columns)
    if S is not None:
        return X.values.astype(float), names, S.loc[X.index, names].values.astype(float)
    return X.values.astype(float), names, None


def resolve_delta(delta, run_sd):
    """delta = 'auto': median run-to-run standard deviation if runs are available, else 0."""
    if delta == "auto":
        return float(np.nanmedian(run_sd)) if run_sd is not None else 0.0
    return float(delta)


# ----------------------------------------------------------------------------------------------
# Scores
# ----------------------------------------------------------------------------------------------
def components(X, delta=0.0):
    """U: ranks (1 = best, ties averaged). P: mid-distribution function of the gap to the best method,
    over all strictly positive gaps pooled across observations (P = 0 for the best method).
    Values are first rounded to multiples of delta (differences below delta are ties); delta = 0 disables this."""
    X = np.round(X / delta) * delta if delta > 0 else X
    U = rankdata(-X, axis=1)
    gap = X.max(axis=1, keepdims=True) - X
    pos = gap > 1e-12
    P = np.zeros_like(gap)
    if pos.any():
        v = np.sort(gap[pos])
        lo, hi = np.searchsorted(v, gap, "left"), np.searchsorted(v, gap, "right")
        P = np.where(pos, (lo + hi) / 2.0 / len(v), 0.0)
    return U, P


def rank_matrix(X, delta=0.0):
    return components(X, delta)[0]


def _ip(A, B):
    """Pooled within-observation inner product; proportional to the permutation-null covariance of the means."""
    A = A - A.mean(axis=1, keepdims=True)
    B = B - B.mean(axis=1, keepdims=True)
    return float((A * B).sum())


def select_gamma(U, P, gamma_max=GAMMA_MAX):
    """Maximin asymptotic relative efficiency (ARE).

    rho_U(gamma) and rho_P(gamma) are the permutation-null correlations of the score C = U + gamma U*P with U
    (the locally optimal statistic for alternatives in which a method attains better ranks) and with P (locally
    optimal for alternatives in which a method attains smaller gaps); rho^2 is the Pitman ARE of the MARS test
    relative to each optimal test. The maximiser of min(rho_U, rho_P) is found exactly among four closed-form
    candidates (see below); when rho_P increases at 0 it equals min(gamma_peak, gamma_cross, gamma_max).
    The rule uses only within-observation multisets, so the permutation null and the critical difference are
    unaffected by it. Returns gamma, rho_U(gamma)^2, rho_P(gamma)^2."""
    V = U * P
    a, b, c = _ip(U, U), _ip(U, V), _ip(V, V)
    pu, pv, pp = _ip(P, U), _ip(P, V), _ip(P, P)
    if min(a, c, pp) <= 0:
        return 0.0, 1.0, 1.0

    def rho(g):
        sd = np.sqrt(a + 2 * g * b + g * g * c)
        return (a + g * b) / (np.sqrt(a) * sd), (pu + g * pv) / (np.sqrt(pp) * sd)
    # rho_U is non-increasing (its derivative is gamma (b^2 - ac) <= 0) and rho_P has a single critical point, so the
    # maximiser of min(rho_U, rho_P) on [0, gamma_max] is one of: 0, gamma_peak, gamma_cross, gamma_max.
    cand = [0.0, gamma_max]
    if pu * c - pv * b != 0:
        cand.append((pv * a - pu * b) / (pu * c - pv * b))                 # critical point of rho_P
    if pv * np.sqrt(a) - b * np.sqrt(pp) != 0:
        cand.append((a * np.sqrt(pp) - pu * np.sqrt(a)) / (pv * np.sqrt(a) - b * np.sqrt(pp)))   # rho_U = rho_P
    cand = [x for x in cand if np.isfinite(x) and 0 <= x <= gamma_max]
    g = float(max(cand, key=lambda x: (round(min(rho(x)), 12), -x)))
    ru, rp = rho(g)
    return g, float(ru ** 2), float(rp ** 2)


def mars_matrix(X, gamma="auto", delta=0.0):
    """MARS scores c_ij = r_ij (1 + gamma P_ij); lower is better. gamma = 0 gives the standard ranks."""
    U, P = components(X, delta)
    g = select_gamma(U, P)[0] if gamma == "auto" else float(gamma)
    return U * (1.0 + g * P)


# ----------------------------------------------------------------------------------------------
# Inference
# ----------------------------------------------------------------------------------------------
def cd_analytic(C, alpha=0.05):
    """Critical difference for any score matrix C whose rows are fixed functions of the observation's multiset of
    values (ranks, MARS, Quade, aligned ranks, raw values). Under H0 (values exchangeable within observations),
    Var(mean_j) = sum_i s_i^2 / N^2 and Cov = -Var/(k-1), with s_i^2 the within-observation variance of C.
    With the CLT, CD = q_{alpha,k,inf} sqrt(k sum_i s_i^2 / ((k-1) N^2)). For ranks this is the Nemenyi CD."""
    N, k = C.shape
    q = studentized_range.ppf(1 - alpha, k, np.inf)
    return q * np.sqrt(k * C.var(axis=1).sum() / ((k - 1) * N ** 2))


def permutation_test(C, alpha=0.05, n_perm=10_000, seed=0, exact_cd=False):
    """Exact global test with S = Var(mean scores): permuting C within rows is equivalent to permuting the
    values and recomputing the scores. Returns p, S_obs and, if exact_cd, the permutation CD."""
    rng = np.random.default_rng(seed)
    stat, rg = np.empty(n_perm), np.empty(n_perm)
    for b in range(n_perm):
        m = rng.permuted(C, axis=1).mean(axis=0)
        stat[b], rg[b] = m.var(), np.ptp(m)
    s_obs = C.mean(axis=0).var()
    p = (1 + np.sum(stat >= s_obs)) / (1 + n_perm)
    return p, s_obs, (np.quantile(rg, 1 - alpha) if exact_cd else None)


def wilcoxon_holm(pivot, alpha=0.05):
    """Pairwise Wilcoxon signed-rank tests on the raw values with Holm's step-down procedure."""
    names = list(pivot.columns)
    p_values = []
    for i in range(len(names) - 1):
        for j in range(i + 1, len(names)):
            try:
                _, p = wilcoxon(pivot[names[i]], pivot[names[j]], zero_method="pratt")
            except ValueError:
                p = 1.0
            p_values.append([names[i], names[j], p, False])
    p_values.sort(key=operator.itemgetter(2))
    for i in range(len(p_values)):
        if p_values[i][2] <= alpha / (len(p_values) - i):
            p_values[i][3] = True
        else:
            break
    return p_values


def friedman_p(pivot):
    return friedmanchisquare(*[pivot[c].values for c in pivot.columns])[1]


# ----------------------------------------------------------------------------------------------
# Frequency-magnitude trade-off diagram
# ----------------------------------------------------------------------------------------------
def plot_gamma_path(X, names, delta=0.0, gamma_hat=None, title="", gamma_max=GAMMA_MAX, color_mode="bw",
                    style=None, highlight=None):
    """Trade-off diagram: position of every method in the MARS order as gamma grows from 0 (standard ranks).
    Methods whose position changes are drawn in black, the others in grey; `highlight` overrides the selection."""
    st = style or STYLE
    _rc(st)
    U, P = components(X, delta)
    gammas = np.concatenate([[0.0], np.geomspace(0.05, gamma_max, 160)])
    pos = np.array([rankdata((U * (1 + g * P)).mean(axis=0), method="ordinal") for g in gammas])
    k = len(names)
    moving = {j for j in range(k) if len(set(pos[:, j])) > 1} if highlight is None else \
        {names.index(h) for h in highlight}
    fs, pt = st.font_size, 1.0 / 72.0
    tmp = plt.figure()
    r = tmp.canvas.get_renderer()
    lw_lab = max(tmp.text(0, 0, n, fontsize=fs).get_window_extent(r).width for n in names) / tmp.dpi
    plt.close(tmp)
    W = st.width
    H = 0.30 + k * fs * 1.45 * pt + 0.38
    fig = plt.figure(figsize=(W, H))
    left, right = (lw_lab + 0.08) / W, 1 - (lw_lab + 0.08) / W
    ax = fig.add_axes([left, 0.36 / H, right - left, 1 - (0.36 + 0.22) / H])
    xs = np.concatenate([[0.03], gammas[1:]])
    cmap = mpl.colormaps["Dark2"]
    for j in range(k):
        hi = j in moving
        col = (cmap(j % 8) if color_mode != "bw" else "black") if hi else "#9a9893"
        ax.plot(xs, pos[:, j], color=col, lw=st.line_width * (1.6 if hi else 1.0), zorder=3 if hi else 2,
                ls="-" if (j % 2 == 0 or not hi) else (0, (3, 1.5)), drawstyle="steps-post")
        ax.text(-0.02, 1 - (pos[0, j] - 0.5) / k, names[j], transform=ax.transAxes, ha="right", va="center",
                fontsize=fs, color="black" if hi else "#52514e")
        ax.text(1.02, 1 - (pos[-1, j] - 0.5) / k, names[j], transform=ax.transAxes, ha="left", va="center",
                fontsize=fs, color="black" if hi else "#52514e")
    if gamma_hat is not None and gamma_hat > 0:
        ax.axvline(gamma_hat, color="black", lw=st.line_width, ls=":")
        ax.text(gamma_hat, 1.02, f"$\\hat{{\\gamma}}={gamma_hat:.2f}$", transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", fontsize=fs)
    ax.set_xscale("log")
    ax.set_xlim(0.03, gamma_max)
    ax.set_xticks([0.03, 0.1, 1, 10], ["0", "0.1", "1", "10"])
    ax.minorticks_off()
    ax.set_ylim(k + 0.5, 0.5)
    ax.set_yticks([])
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(labelsize=fs, width=st.line_width, length=3)
    ax.set_xlabel("$\\gamma$ (0: standard ranks)", fontsize=fs, labelpad=2)
    if title:
        ax.set_title(title, fontsize=st.title_size, fontweight="bold")
    return fig


class UnifiedPlotter:

    @staticmethod
    def graph_ranks(avranks, names, p_values=None, cd=None, title="", name="", color_mode="bw", style=None):
        """Critical difference diagram drawn at print size. Lower values are better (best at the right)."""
        st = style or STYLE
        _rc(st)
        names = list(names)
        sums = np.asarray(avranks, dtype=float)
        k = len(sums)
        fs, pt = st.font_size, 1.0 / 72.0                       # font size in points, one point in inches
        colors = ["black"] * k if color_mode == "bw" else \
            [mpl.colormaps["Dark2"](i % 8) for i in range(k)]

        g = nx.Graph()
        g.add_nodes_from(names)
        if cd is not None:
            for i in range(k):
                for j in range(i + 1, k):
                    if abs(sums[i] - sums[j]) < cd:
                        g.add_edge(names[i], names[j])
        elif p_values is not None:
            for a, b, _, sig in p_values:
                if not sig:
                    g.add_edge(a, b)
        cliques = sorted([c for c in nx.find_cliques(g) if len(c) > 1],
                         key=lambda c: min(sums[names.index(n)] for n in c))

        is_std = title == "Standard"
        disp = (f"{name} - " if name else "") + ("Standard" if is_std else "MARS")
        prefix = st.score_label or ("Rank" if is_std else "MARS Score")
        score_lab = lambda v: f"{prefix}: {v:.2f}"

        # measure label widths with a scratch figure
        tmp = plt.figure()
        r = tmp.canvas.get_renderer()
        def width_of(txt, bold=False):
            t = tmp.text(0, 0, txt, fontsize=fs, fontweight="bold" if bold else "normal")
            w = t.get_window_extent(r).width / tmp.dpi
            t.remove()
            return w
        label_w = max(max(width_of(n, True) for n in names), max(width_of(score_lab(v)) for v in sums))
        plt.close(tmp)

        W = st.width
        pad = 0.02                                              # inches between figure edge and labels
        hook = 0.06                                             # horizontal connector length beyond the axis
        side = pad + label_w + 0.04
        x0, x1 = side + hook, W - side - hook                   # axis extent in inches
        if x1 - x0 < 0.6:
            raise ValueError(f"figure width {W} in is too narrow for the labels; increase width or reduce font_size")
        lowv = min(1, int(math.floor(sums.min())))
        highv = max(k, int(math.ceil(sums.max())))
        xpos = lambda v: x1 - (v - lowv) / (highv - lowv) * (x1 - x0) if highv > lowv else x1

        line = fs * st.row_gap * pt                             # one text line in inches
        y = 0.03
        y_title = None
        if st.show_title:
            y_title = y
            y += st.title_size * 1.35 * pt
        y_tick = y + fs * pt                                    # baseline of the tick labels
        y_axis = y_tick + 0.05
        y = y_axis + 0.08
        clq_y = []
        for _ in cliques:
            clq_y.append(y)
            y += max(st.clique_width * pt * 2.2, 0.055)
        mid = math.ceil(k / 2)
        order = np.argsort(sums)                                 # best first
        row0 = y + 0.04 + line                                   # first label row (connector height)
        step = 2 * line + 0.03                                   # name line and score line per method
        rows = [row0 + (i if i < mid else k - i - 1) * step for i in range(k)]
        H = max(rows) + line + 0.04

        fig = plt.figure(figsize=(W, H))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, W)
        ax.set_ylim(H, 0)
        ax.axis("off")
        lw = st.line_width
        if y_title is not None:
            ax.text(W / 2, y_title, disp, ha="center", va="top", fontsize=st.title_size, fontweight="bold")
        ax.plot([x0, x1], [y_axis, y_axis], color="black", lw=lw * 1.4, solid_capstyle="butt")
        midv = (lowv + highv) / 2.0
        for v in (lowv, midv, highv):
            ax.plot([xpos(v)] * 2, [y_axis - 0.045, y_axis], color="black", lw=lw * 1.2)
            lab = f"{v:.1f}" if v != int(v) else str(int(v))
            ax.text(xpos(v), y_axis - 0.06, lab, ha="center", va="bottom", fontsize=fs)
        for c, cy in zip(cliques, clq_y):
            vals = [sums[names.index(n)] for n in c]
            ax.plot([xpos(max(vals)) - 0.02, xpos(min(vals)) + 0.02], [cy, cy], color="black", lw=st.clique_width,
                    solid_capstyle="butt", zorder=5)
        for i, idx in enumerate(order):
            right = i < mid
            px, ly, col = xpos(sums[idx]), rows[i], colors[i]
            lx = W - pad - label_w - 0.04 if right else pad + label_w + 0.04
            ax.plot([px, px, lx], [y_axis, ly, ly], color=col, lw=lw, solid_capstyle="butt", zorder=3)
            tx = lx + 0.03 if right else lx - 0.03
            ha = "left" if right else "right"
            ax.text(tx, ly - 0.012, names[idx], ha=ha, va="bottom", fontsize=fs, fontweight="bold", color=col)
            ax.text(tx, ly + 0.012, score_lab(sums[idx]), ha=ha, va="top", fontsize=fs, color=col)
        return fig


def write_csv_report(path, mode, scores, p_values, p_friedman, p_perm, stat_obs, n_permutations,
                     alpha=0.05, cd=None, cd_exact=None, gamma=None, are=None, delta=None):
    rows = [["## GLOBAL SIGNIFICANCE", "", "", ""], ["Test", "Statistic / Info", "p-value", "Significant"]]
    rows.append(["Friedman (chi-square)", "-", f"{p_friedman:.6f}", "Yes" if p_friedman < alpha else "No"])
    rows.append([f"Permutation ({n_permutations:,} perms)", f"Var(mean score) = {stat_obs:.4f}",
                 f"{p_perm:.6f}", "Yes" if p_perm < alpha else "No"])
    rows.append(["", "", "", ""])
    label = "Avg Rank" if mode == "standard" else "MARS Weighted Rank"
    rows += [[f"## RANKINGS ({mode.upper()})", "", "", ""], ["Position", "Subject", label, ""]]
    if scores is not None:
        rows += [[str(i), n, f"{v:.4f}", ""] for i, (n, v) in enumerate(scores.items(), start=1)]
    else:
        rows.append(["-", "No significant result (Friedman gate)", "-", ""])
    rows.append(["", "", "", ""])
    if cd is not None:
        rows.append([f"## CRITICAL DIFFERENCE ({'Nemenyi' if mode == 'standard' else 'MARS'})", "", "", ""])
        rows.append(["Analytic CD", f"{cd:.4f}", "", ""])
        if cd_exact is not None:
            rows.append(["Permutation CD", f"{cd_exact:.4f}", "", ""])
        rows.append(["gamma", f"{gamma:.4f}", "ARE (rank, magnitude)", f"{are[0]:.3f}, {are[1]:.3f}" if are else "-"])
        rows.append(["delta", f"{delta:.4f}", "", ""])
        rows.append(["", "", "", ""])
    rows += [["## PAIRWISE TESTS (WILCOXON-HOLM, raw values)", "", "", ""],
             ["Subject A", "Subject B", "p-value (raw)", "Significant (after Holm)"]]
    rows += [[a, b, f"{p:.6f}", "Yes" if s else "No"] for a, b, p, s in p_values]
    pd.DataFrame(rows).to_csv(path, index=False, header=False)


def run_analysis(df, prefix, name="", standard=True, mars=True, alpha=0.05, gamma="auto", delta="auto",
                 perms=10_000, color_mode="bw", exact_cd=False, seed=0, path_plot=True, standard_test="nemenyi"):
    """Standard and/or MARS analysis of a long-format frame. Writes <prefix>_std.pdf, <prefix>_mars.pdf,
    <prefix>_path.pdf and the *_report.csv files. Returns a dict with the results."""
    X, names, run_sd = to_matrix(df)
    d = resolve_delta(delta, run_sd)
    pivot = pd.DataFrame(X, columns=names)
    p_friedman = friedman_p(pivot)
    p_values = wilcoxon_holm(pivot, alpha)
    out = {"delta": d}

    if standard:
        R = rank_matrix(X)
        avg = pd.Series(R.mean(axis=0), index=names).sort_values(ascending=False)
        p_perm, s_obs, _ = permutation_test(R, alpha, perms, seed)
        cd_std = cd_analytic(R, alpha)                     # = Nemenyi CD (gamma = 0 of the same procedure)
        gate = standard_test == "nemenyi" or p_friedman < alpha     # Holm cliques follow the Friedman gate
        if gate:
            kw = dict(cd=cd_std) if standard_test == "nemenyi" else dict(p_values=p_values)
            fig = UnifiedPlotter.graph_ranks(avg.values, avg.index, title="Standard", name=name,
                                             color_mode=color_mode, **kw)
            fig.savefig(f"{prefix}_std.pdf")
            plt.close(fig)
        write_csv_report(f"{prefix}_std_report.csv", "standard", avg if gate else None, p_values, p_friedman,
                         p_perm, s_obs, perms, alpha, cd=cd_std, gamma=0.0, delta=0.0)
        out["standard"] = dict(scores=avg, cd=cd_std, p_perm=p_perm, p_values=p_values, gate=gate)

    if mars:
        U, P = components(X, d)
        g, are_u, are_p = select_gamma(U, P) if gamma == "auto" else (float(gamma), None, None)
        C = U * (1.0 + g * P)
        sc = pd.Series(C.mean(axis=0), index=names).sort_values(ascending=False)
        cd = cd_analytic(C, alpha)
        p_perm, s_obs, cd_exact = permutation_test(C, alpha, perms, seed, exact_cd)
        fig = UnifiedPlotter.graph_ranks(sc.values, sc.index, cd=cd, title="MARS", name=name, color_mode=color_mode)
        fig.savefig(f"{prefix}_mars.pdf")
        plt.close(fig)
        if path_plot:
            fig = plot_gamma_path(X, names, d, g, color_mode=color_mode)
            fig.savefig(f"{prefix}_path.pdf")
            plt.close(fig)
        are = (are_u, are_p) if are_u is not None else None
        write_csv_report(f"{prefix}_mars_report.csv", "mars", sc, p_values, p_friedman, p_perm, s_obs, perms,
                         alpha, cd, cd_exact, g, are, d)
        out["mars"] = dict(scores=sc, cd=cd, cd_exact=cd_exact, p_perm=p_perm, gamma=g, are=are)
    return out


def main():
    ap = argparse.ArgumentParser(description="MARS: Magnitude-Aware Rank Statistics")
    ap.add_argument("--input", required=True, help="CSV with columns observation, subject, value[, run]; higher is better")
    ap.add_argument("--standard", action="store_true")
    ap.add_argument("--mars", action="store_true")
    ap.add_argument("--color", action="store_true")
    ap.add_argument("--bw", action="store_true")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--name", type=str, default="")
    ap.add_argument("--perms", type=int, default=10_000)
    ap.add_argument("--gamma", default="auto", help="'auto' (maximin ARE, default) or a number >= 0 (0 = standard ranks)")
    ap.add_argument("--delta", default="auto",
                    help="equivalence resolution in metric units; 'auto' = median run-to-run sd if runs are given, else 0")
    ap.add_argument("--exact-cd", action="store_true", help="also report the permutation CD")
    ap.add_argument("--standard-test", choices=["nemenyi", "holm"], default="nemenyi",
                    help="cliques of the standard diagram: Nemenyi CD (default) or Friedman-gated Wilcoxon-Holm")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fig-width", type=float, default=None, help="figure width in inches (default 3.2)")
    ap.add_argument("--font-size", type=float, default=None, help="font size of all labels in points (default 9)")
    ap.add_argument("--title-size", type=float, default=None, help="title font size in points (default 9)")
    ap.add_argument("--line-width", type=float, default=None, help="line width in points (default 0.8)")
    ap.add_argument("--no-title", action="store_true", help="omit the title of the diagrams")
    ap.add_argument("--score-label", default=None, help="prefix of the score line (default: Rank / MARS Score)")
    a = ap.parse_args()
    set_style(width=a.fig_width, font_size=a.font_size, title_size=a.title_size, line_width=a.line_width,
              show_title=False if a.no_title else None, score_label=a.score_label)
    if not (a.standard or a.mars):
        a.mars = True
    gamma = a.gamma if a.gamma == "auto" else float(a.gamma)
    delta = a.delta if a.delta == "auto" else float(a.delta)
    df = pd.read_csv(a.input)
    run_analysis(df, os.path.splitext(a.input)[0], a.name, a.standard, a.mars, a.alpha, gamma, delta,
                 a.perms, "color" if a.color else "bw", a.exact_cd, a.seed, True, a.standard_test)


if __name__ == "__main__":
    main()
