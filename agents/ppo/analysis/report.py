"""One self-contained HTML page per run (or a comparison of runs): what the agents learned, what
they build, and what the ghost pool looks like.

    python -m agents.ppo.report runs/baseline                       # -> runs/baseline/report.html
    python -m agents.ppo.report runs/a runs/b -o runs/compare.html  # several runs side by side
    make report RUN=baseline                                        # on the server

Sections: overview, learning curves, win rate by round, the meta (pet pick rates by round and
over training, team strength), action mix, most common compositions, the ghost pool (by round,
source and pet), and per-policy curves when a run trains several policies. Charts are matplotlib
PNGs embedded in the page (no extra dependencies); each has its numbers in a table underneath.
Data comes from agents/ppo/analysis/tables.py.
"""

import argparse
import base64
import html
import io
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from .tables import RANDOM_KIND, RunData, action_shares, ghost_teams, load_ghosts, load_run  # noqa: E402
from ..experiments import load_metrics, load_run_config  # noqa: E402

# --- look (dataviz reference palette, light mode) ---------------------------------------
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
OTHER = "#9c9c9c"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SEQ = LinearSegmentedColormap.from_list("seq", ["#f4f8fd", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced",
                                                "#2370cd", "#1757ac", "#0e3d7e"])
KIND_LABEL = {RANDOM_KIND: "vs random teams", "bench": "vs benchmark", "vs_ghosts": "vs ghost pool", "vs_imported": "vs imported ghosts",
              "h2h_p0_vs_p1": "p0 vs p1 ghosts"}
SOURCE_LABEL = {-1: "random", -2: "imported"}

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"], "font.size": 9,
    "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "legend.frameon": False, "legend.fontsize": 8, "lines.linewidth": 2, "figure.dpi": 110,
    "savefig.facecolor": "white", "axes.facecolor": "white",
})

CURVES = [
    ("eval/bench/win_rate", "Games won vs the benchmark (the objective, with eval.benchmark)", True),
    ("eval/battle_win_rate", "Battles won vs random teams (the objective without a benchmark)", True),
    ("eval/vs_ghosts/battle_win_rate", "Battles won vs the live ghost pool", True),
    ("eval/vs_imported/battle_win_rate", "Battles won vs imported ghosts", True),
    ("eval/h2h_p0_vs_p1/battle_win_rate", "Policy 0 vs policy 1's ghosts", True),
    ("eval/rounds", "Rounds survived per eval game", False),
    ("train/ret", "Training return per episode", False),
    ("loss/entropy", "Policy entropy", False),
    ("ghosts/pool_size", "Ghost pool size", False),
]
TOP_PETS = 25
POOL_EVALS = 3  # evals pooled for per-round win rates


# --- helpers -------------------------------------------------------------------------------
def _img(fig, alt: str) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    data = base64.b64encode(buf.getvalue()).decode()
    return f'<img src="data:image/png;base64,{data}" alt="{html.escape(alt)}">'


def _table(df: pd.DataFrame, fmt: dict | None = None, index: bool = True, caption: str = "Show the numbers") -> str:
    if df is None or df.empty:
        return ""
    df = df.copy()
    for col, f in (fmt or {}).items():
        if col in df:
            df[col] = df[col].map(lambda v: "" if pd.isna(v) else f.format(v))
    body = df.to_html(index=index, border=0, classes="data", na_rep="", escape=True)
    return f"<details><summary>{html.escape(caption)}</summary>{body}</details>"


def _pct_axis(ax) -> None:
    ax.set_ylim(0, 1.02)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))


def _legend(ax, n: int) -> None:
    if n >= 2:
        ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))


def _round_axis(ax) -> None:
    ax.set_xlabel("round")
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))


def _note(text: str) -> str:
    return f'<p class="note">{html.escape(text)}</p>'


def _source_name(s: int) -> str:
    return SOURCE_LABEL.get(int(s), f"policy {int(s)}")


def _heatmap(table: pd.DataFrame, title: str, xlabel: str, value_label: str) -> str:
    """Pets (rows) x columns, values as shares; sequential blue."""
    if table.empty:
        return ""
    h = max(2.5, 0.22 * len(table) + 1.2)
    w = min(12, max(5, 0.32 * len(table.columns) + 3))
    fig, ax = plt.subplots(figsize=(w, h))
    im = ax.imshow(table.values, aspect="auto", cmap=SEQ, vmin=0, interpolation="nearest")
    ax.set_yticks(range(len(table)), table.index)
    step = max(1, len(table.columns) // 20)
    ax.set_xticks(range(0, len(table.columns), step), [str(c) for c in table.columns[::step]])
    ax.set_xlabel(xlabel)
    ax.grid(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.set_title(title)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label(value_label, color=INK2)
    cb.outline.set_visible(False)
    cb.ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    return _img(fig, title)


def _pick_share(pets: pd.DataFrame, by: str) -> pd.DataFrame:
    """Share of team slots each pet fills, per value of `by` (rows: top pets overall)."""
    if pets.empty:
        return pd.DataFrame()
    counts = pets.groupby([by, "name"]).size().unstack(fill_value=0)
    shares = counts.div(counts.sum(axis=1), axis=0).T
    top = pets["name"].value_counts().index[:TOP_PETS]
    return shares.loc[[p for p in top if p in shares.index]]


# --- sections ------------------------------------------------------------------------------------
def overview(runs: list[Path], metrics: dict[str, pd.DataFrame], data: dict[str, RunData]) -> str:
    rows = []
    for run in runs:
        cfg = _run_config(run)
        m = metrics.get(run.name)
        by = cfg.get("eval_objective", "win_rate")  # runs from before eval.objective: games won
        key = f"eval/bench/{by}" if cfg.get("benchmark") else "eval/battle_win_rate"  # train.objective_for
        ev = m[key].dropna() if m is not None and key in m else pd.Series(dtype=float)
        rows.append({
            "run": run.name,
            "updates": int(m.index.max()) + 1 if m is not None and len(m) else 0,
            "of": cfg.get("n_updates"),
            "policies": cfg.get("n_policies", 1) if cfg.get("opponent", "ghosts") == "ghosts" else "vs random",
            "arch": f"{cfg.get('arch', 'mlp')} {tuple(cfg.get('hidden', ()))}"
                    + ("" if cfg.get("shared_trunk", True) else ", separate value trunk"),
            "lr": cfg.get("lr"),
            "objective": ("battles" if by == "battle_win_rate" else "games") + " vs " + Path(cfg["benchmark"]).stem if cfg.get("benchmark") else "battles vs random",
            "latest eval": ev.iloc[-1] if len(ev) else np.nan,
            "best eval": ev.max() if len(ev) else np.nan,
            "best at update": int(ev.idxmax()) if len(ev) else None,
            "eval games read": len(data[run.name].games),
            "ghost pool saved": "yes" if (run / "ghosts" / "latest.jsonl").exists() else "no",
        })
    df = pd.DataFrame(rows).set_index("run")
    body = df.to_html(border=0, classes="data", na_rep="", formatters={
        "latest eval": "{:.1%}".format, "best eval": "{:.1%}".format, "lr": "{:.2e}".format})
    return ("<h2>Overview</h2>" + _note("Eval = the run's objective (the Optuna value): games won vs its "
            "benchmark (eval/bench/win_rate; battles won with eval.objective battle_win_rate) or, "
            "without one, battles won vs random teams "
            "(eval/battle_win_rate).") + body)


def learning_curves(metrics: dict[str, pd.DataFrame]) -> str:
    charts = []
    for key, title, pct in CURVES:
        series = [(run, m[key].dropna()) for run, m in metrics.items() if key in m and m[key].notna().any()]
        if not series:
            continue
        fig, ax = plt.subplots(figsize=(6.2, 2.8))
        for i, (run, s) in enumerate(series):
            color = SERIES[i] if i < len(SERIES) else OTHER
            if key.startswith(("train/", "loss/")) and len(s) > 50:
                s = s.rolling(max(1, len(s) // 50), min_periods=1).mean()  # smooth noisy per-update values
            marker = "o" if len(s) <= 30 else None
            ax.plot(s.index, s.values, color=color, label=run, marker=marker, markersize=4)
        if pct:
            _pct_axis(ax)
        ax.set_xlabel("update")
        ax.set_title(title)
        _legend(ax, len(series))
        tbl = pd.DataFrame({run: s for run, s in series})
        if len(tbl) > 40:
            tbl = tbl.iloc[:: max(1, len(tbl) // 40)]
        charts.append(f'<figure>{_img(fig, title)}{_table(tbl, {c: "{:.3f}" for c in tbl}, caption="Show the numbers")}</figure>')
    if not charts:
        return ""
    return "<h2>Learning curves</h2>" + _note(
        "Self-play win rates drift toward 50% by design (the agent plays itself); the random-team and "
        "imported-ghost curves are the fixed yardsticks. Train and loss curves are smoothed.") + \
        '<div class="grid">' + "".join(charts) + "</div>"


def win_rate_by_round(data: dict[str, RunData]) -> str:
    """Per run: battle win rate at each round over the last POOL_EVALS evals of each kind (one line
    per kind); pooling a few evals keeps the late, sparsely reached rounds from being pure noise."""
    out = []
    for run, d in data.items():
        b = d.battles
        if b.empty:
            continue
        recent = b.groupby("kind")["update"].transform(lambda u: u >= sorted(u.unique())[-min(POOL_EVALS, u.nunique())])
        latest = b[recent]
        fig, ax = plt.subplots(figsize=(6.2, 2.8))
        kinds = [k for k in KIND_LABEL if k in set(latest["kind"])]
        table = {}
        for i, kind in enumerate(kinds):
            k = latest[latest["kind"] == kind]
            wr = (k["outcome"] == "win").groupby(k["round"]).mean()
            ups = sorted(k["update"].unique())
            span = f"update {ups[0]}" if len(ups) == 1 else f"updates {ups[0]}-{ups[-1]}"
            ax.plot(wr.index, wr.values, color=SERIES[i], marker="o", markersize=4,
                    label=f"{KIND_LABEL[kind]} ({span})")
            table[KIND_LABEL[kind]] = wr
            table[f"{KIND_LABEL[kind]}: battles"] = k.groupby("round").size()
        _pct_axis(ax)
        _round_axis(ax)
        ax.set_title(f"{run}: battles won by round (last {POOL_EVALS} evals)")
        _legend(ax, len(kinds))
        if len(kinds) == 1:
            ax.legend(loc="lower left")
        tbl = pd.DataFrame(table)
        out.append(f"<figure>{_img(fig, f'{run} battles won by round')}"
                   f"{_table(tbl, {c: ('{:.0%}' if 'battles' not in c else '{:.0f}') for c in tbl})}</figure>")
    if not out:
        return ""
    return "<h2>Win rate by round</h2>" + _note(
        "Late rounds have fewer battles (games end), so their points are noisier: see the battle counts.") + \
        '<div class="grid">' + "".join(out) + "</div>"


def meta(run: str, d: RunData) -> str:
    """What the agent builds: pet pick rates by round and over training, and team strength."""
    pets = d.pets[d.pets["kind"] == RANDOM_KIND] if (d.pets["kind"] == RANDOM_KIND).any() else d.pets
    if pets.empty:
        return ""
    latest_u = pets["update"].max()
    latest = pets[pets["update"] == latest_u]
    parts = [f"<h3>{html.escape(run)}: the meta</h3>"]

    by_round = _pick_share(latest, "round")
    parts.append(f"<figure>{_heatmap(by_round, f'Pet share of team slots by round (update {latest_u})', 'round', 'share of slots')}"
                 f"{_table(by_round, {c: '{:.0%}' for c in by_round})}</figure>")
    if pets["update"].nunique() > 1:
        by_update = _pick_share(pets, "update")
        parts.append(f"<figure>{_heatmap(by_update, 'Pet share of team slots over training (all rounds)', 'eval update', 'share of slots')}"
                     f"{_table(by_update, {c: '{:.0%}' for c in by_update})}</figure>")

    b = d.battles[(d.battles["kind"] == pets["kind"].iloc[0]) & (d.battles["update"] == latest_u)]
    if not b.empty:
        g = b.groupby("round").agg(team=("strength", "mean"), opponent=("opp_strength", "mean"),
                                   level=("mean_level", "mean"), size=("team_size", "mean"))
        fig, axes = plt.subplots(1, 2, figsize=(10, 2.8))
        axes[0].plot(g.index, g["team"], color=SERIES[0], marker="o", markersize=4, label="agent")
        axes[0].plot(g.index, g["opponent"], color=SERIES[1], marker="o", markersize=4, label="opponent")
        axes[0].set_title("Team strength (total attack + health)")
        _round_axis(axes[0])
        axes[0].legend(loc="upper left")
        axes[1].plot(g.index, g["level"], color=SERIES[0], marker="o", markersize=4)
        axes[1].set_title("Mean pet level of the agent's team")
        _round_axis(axes[1])
        axes[1].set_ylim(bottom=1)
        parts.append(f"<figure>{_img(fig, 'team strength and level by round')}"
                     f"{_table(g, {'team': '{:.1f}', 'opponent': '{:.1f}', 'level': '{:.2f}', 'size': '{:.1f}'})}</figure>")
    return "".join(parts)


def actions(run: str, d: RunData) -> str:
    shares = action_shares(d.actions)
    if shares.empty or RANDOM_KIND not in shares.index.get_level_values(0):
        return ""
    s = shares.loc[RANDOM_KIND]
    invalid = s.pop("invalid") if "invalid" in s else None
    order = s.mean().sort_values(ascending=False).index
    keep = list(order[:7])
    if len(order) > 7:
        s["other"] = s[list(order[7:])].sum(axis=1)
        keep.append("other")
    s = s[keep]
    if len(s) == 1:
        fig, ax = plt.subplots(figsize=(6.2, 2.6))
        ax.barh(range(len(keep)), s.iloc[0].values, color=SERIES[0], height=0.6)
        ax.set_yticks(range(len(keep)), keep)
        ax.invert_yaxis()
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    else:
        fig, ax = plt.subplots(figsize=(8, 3))
        colors = [SERIES[i] if c != "other" else OTHER for i, c in enumerate(keep)]
        ax.stackplot(s.index, s.T.values, labels=keep, colors=colors, edgecolor="white", linewidth=0.8)
        ax.set_xlabel("eval update")
        _pct_axis(ax)
        ax.set_ylim(0, 1)
        ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    ax.set_title(f"{run}: how actions are spent (eval games vs random teams)")
    tbl = s.copy()
    if invalid is not None:
        tbl["invalid (per action)"] = invalid
    return f"<h3>{html.escape(run)}: action mix</h3><figure>{_img(fig, 'action mix')}{_table(tbl, {c: '{:.1%}' for c in tbl})}</figure>"


def compositions(run: str, d: RunData, top: int = 12) -> str:
    b = d.battles[d.battles["kind"] == RANDOM_KIND] if (d.battles["kind"] == RANDOM_KIND).any() else d.battles
    if b.empty:
        return ""
    latest_u = b["update"].max()
    recent = b[b["update"] >= sorted(b["update"].unique())[-min(3, b["update"].nunique())]]
    g = recent.groupby("composition").agg(battles=("outcome", "size"), win_rate=("outcome", lambda o: (o == "win").mean()),
                                          mean_round=("round", "mean"), strength=("strength", "mean"))
    g = g[g["battles"] >= 3].sort_values("battles", ascending=False).head(top)
    if g.empty:
        return ""
    return (f"<h3>{html.escape(run)}: most common teams</h3>" + _note(
        f"Order-free compositions in the last {min(3, b['update'].nunique())} evals (through update {latest_u}), "
        "seen in 3+ battles.") +
        g.to_html(border=0, classes="data", formatters={"win_rate": "{:.0%}".format, "mean_round": "{:.1f}".format,
                                                         "strength": "{:.1f}".format}))


def ghosts(run_dir: Path) -> str:
    pets = load_ghosts(run_dir)
    if pets.empty:
        return (f"<h3>{html.escape(run_dir.name)}: ghost pool</h3>" +
                _note("No saved ghost pool (ghosts/latest.jsonl). Runs started before pools were saved, "
                      "or vs-random runs, have none."))
    teams = ghost_teams(pets)
    upd = int(teams["update"].max())
    parts = [f"<h3>{html.escape(run_dir.name)}: ghost pool (update {upd}, {len(teams)} ghosts)</h3>"]

    # ghosts per round by source (stacked bars, fixed source order)
    counts = teams.groupby(["round", "source"]).size().unstack(fill_value=0)
    sources = sorted(counts.columns, key=lambda s: (s < 0, s))
    counts = counts[sources]
    fig, ax = plt.subplots(figsize=(6.2, 2.8))
    bottom = np.zeros(len(counts))
    for i, src in enumerate(sources):
        color = SERIES[i] if i < len(SERIES) else OTHER
        ax.bar(counts.index, counts[src].values, bottom=bottom, color=color, width=0.7,
               label=_source_name(src), edgecolor="white", linewidth=1)
        bottom += counts[src].values
    _round_axis(ax)
    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.set_title("Ghosts per round, by who built them")
    _legend(ax, len(sources))
    groups = teams.groupby(["round", "group"]).size().unstack(fill_value=0)
    tbl = counts.rename(columns=_source_name).join(groups.add_prefix("group: "))
    parts.append(f"<figure>{_img(fig, 'ghosts per round by source')}{_table(tbl)}</figure>")

    # strength by round per source
    st = teams.groupby(["round", "source"])["strength"].mean().unstack()[sources]
    fig, ax = plt.subplots(figsize=(6.2, 2.8))
    for i, src in enumerate(sources):
        color = SERIES[i] if i < len(SERIES) else OTHER
        ax.plot(st.index, st[src].values, color=color, marker="o", markersize=4, label=_source_name(src))
    _round_axis(ax)
    ax.set_title("Ghost strength by round (total attack + health)")
    _legend(ax, len(sources))
    parts.append(f"<figure>{_img(fig, 'ghost strength by round')}"
                 f"{_table(st.rename(columns=_source_name), {_source_name(s): '{:.1f}' for s in sources})}</figure>")

    shares = _pick_share(pets, "round")
    parts.append(f"<figure>{_heatmap(shares, 'Pet share of ghost team slots by round', 'round', 'share of slots')}"
                 f"{_table(shares, {c: '{:.0%}' for c in shares})}</figure>")
    return '<div class="grid">' + "".join(parts) + "</div>"


def policies(metrics: dict[str, pd.DataFrame]) -> str:
    """Runs with several policies: training win rate and policy entropy, one line per policy."""
    out = []
    for run, m in metrics.items():
        ids = sorted({int(c.split("/")[1][1:]) for c in m.columns
                      if c.startswith(("train/p", "loss/p")) and c.split("/")[1][1:].isdigit()})
        if not ids:
            continue
        ids = [0] + ids
        for metric, title, pct in (("win_rate", "games won in training", True), ("entropy", "policy entropy", False)):
            prefix = "train" if metric == "win_rate" else "loss"
            series = []
            for p in ids:
                col = f"{prefix}/{metric}" if p == 0 else f"{prefix}/p{p}/{metric}"
                if col in m and m[col].notna().any():
                    series.append((f"policy {p}", m[col].dropna()))
            if not series:
                continue
            fig, ax = plt.subplots(figsize=(6.2, 2.8))
            for i, (name, s) in enumerate(series):
                s = s.rolling(max(1, len(s) // 50), min_periods=1).mean()
                ax.plot(s.index, s.values, color=SERIES[i] if i < len(SERIES) else OTHER, label=name,
                        marker="o" if len(s) <= 30 else None, markersize=4)
            if pct:
                _pct_axis(ax)
            ax.set_xlabel("update")
            ax.set_title(f"{run}: {title}, per policy (smoothed)")
            _legend(ax, len(series))
            out.append(f"<figure>{_img(fig, f'{run} {title} per policy')}</figure>")
    return ("<h2>Policies</h2>" + '<div class="grid">' + "".join(out) + "</div>") if out else ""


# --- page -------------------------------------------------------------------------------------------
CSS = """
body{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;color:#191919;background:#f9f9f9;margin:0;padding:24px 32px;line-height:1.45}
h1{font-size:22px;margin:0 0 4px} h2{font-size:17px;margin:32px 0 8px;border-bottom:1px solid #e7e7e7;padding-bottom:4px}
h3{font-size:14px;margin:20px 0 6px;color:#191919} .note,.sub{color:#666;font-size:13px;margin:2px 0 10px;max-width:70em}
.grid{display:flex;flex-wrap:wrap;gap:16px;align-items:flex-start} figure{margin:0 0 12px;background:#fff;border:1px solid rgba(11,11,11,.1);border-radius:8px;padding:10px;max-width:100%}
figure img{max-width:100%;height:auto;display:block} details{margin-top:6px;font-size:12px;color:#666} summary{cursor:pointer}
table.data{border-collapse:collapse;font-size:12px;background:#fff;font-variant-numeric:tabular-nums;margin:4px 0}
table.data th,table.data td{padding:3px 8px;border-bottom:1px solid #e7e7e7;text-align:right} table.data th{color:#666;font-weight:600}
table.data td:first-child,table.data th:first-child{text-align:left} section.run{margin-top:8px}
nav a{margin-right:12px;font-size:13px;color:#1757ac}
"""


def build(runs: list[Path]) -> str:
    metrics = {}
    for r in runs:
        if (r / "metrics.jsonl").exists():
            try:
                metrics[r.name] = load_metrics(r)
            except ValueError:
                pass
    data = {r.name: load_run(r) for r in runs}
    names = ", ".join(r.name for r in runs)
    nav = "".join(f'<a href="#run-{html.escape(r.name)}">{html.escape(r.name)}</a>' for r in runs) if len(runs) > 1 else ""
    sections = [overview(runs, metrics, data), learning_curves(metrics), win_rate_by_round(data), policies(metrics)]
    for r in runs:
        d = data[r.name]
        sections.append(f'<section class="run" id="run-{html.escape(r.name)}"><h2>{html.escape(r.name)}</h2>'
                        + meta(r.name, d) + actions(r.name, d) + compositions(r.name, d) + ghosts(r) + "</section>")
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    return (f"<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
            f"<title>Report: {html.escape(names)}</title><style>{CSS}</style></head><body>"
            f"<h1>Super Auto Strat: {html.escape(names)}</h1><p class='sub'>Generated {stamp} from runs/ "
            f"(replays, ghosts, metrics.jsonl).</p><nav>{nav}</nav>{''.join(s for s in sections if s)}</body></html>")


def _run_config(run: Path) -> dict:
    """The run's config as flat names (config.FLAT_KEYS), {} if it has none or it can't be read."""
    try:
        saved = load_run_config(run)
    except (OSError, ValueError):
        return {}
    return saved.to_flat() if saved else {}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="run directories (runs/<name>)")
    ap.add_argument("-o", "--out", help="output .html (default: <run>/report.html, or report.html next to the runs)")
    args = ap.parse_args(argv)
    runs = [Path(r) for r in args.runs]
    for r in runs:
        if not r.is_dir():
            raise SystemExit(f"not a run directory: {r}")
    out = Path(args.out) if args.out else (runs[0] / "report.html" if len(runs) == 1 else runs[0].parent / "report.html")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(build(runs), encoding="utf-8")
    print(f"report -> {out}")


if __name__ == "__main__":
    main()
