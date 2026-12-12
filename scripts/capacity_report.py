"""Plots and a table for a network-size sweep (configs/sweeps/capacity.yaml, agents/ppo/cli/sweep.py).

    python scripts/capacity_report.py --config configs/sweeps/capacity.yaml
    python scripts/capacity_report.py --config configs/sweeps/capacity.yaml --partial run.runs_dir=backups/runs

Reads each run's metrics.jsonl and writes to <runs_dir>/<sweep name>-report/ (or --out):

    win_rate_vs_params.png   benchmark win rate (mean of a run's last 3 evals) against parameter count
    win_rate_vs_time.png     benchmark win rate against training time: rollouts + PPO updates, from
                             perf/sps, so evaluations and restarts don't count
    diag_curves.png          diag/*, explained variance and entropy against env steps
    summary.csv              one row per variant: win rate mean and sd over seeds, params, hours, last diagnostics

Runs that are missing or haven't reached run.n_updates are listed and left out: a win rate after
fewer env steps doesn't compare. --partial includes the unfinished ones. Pass the sweep's own
overrides (run.runs_dir=..., run.n_updates=...) if it was started with any. docs/metrics.md
("Network capacity") says how to read the plots.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agents.ppo.analysis.report import AXIS, INK, INK2, SERIES, plt  # noqa: E402  (its chart style)
from agents.ppo.cli.sweep import SweepRun, plan  # noqa: E402
from agents.ppo.config import ConfigError  # noqa: E402
from agents.ppo.experiments import load_metrics  # noqa: E402
from agents.ppo.train import BENCH_OBJECTIVE  # noqa: E402

LAST_K = 3  # evals averaged into a run's final win rate, as in validate.py
SMOOTH = 25  # updates in the running mean drawn for metrics logged every update
# One hue per architecture; within it, light to dark = fewest to most parameters.
RAMPS = [["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"], ["#f5a27a", "#e76624", "#b04412", "#6e2806"],
         ["#6fd9c0", "#00b894", "#008068", "#004d3e"]]
MARKERS = ["o", "s", "^", "D"]
CURVES = [
    (BENCH_OBJECTIVE, "Benchmark win rate"),
    ("loss/explained_var", "Value explained variance"),
    ("diag/dormant_frac", "Dormant units (share)"),
    ("diag/srank_frac", "Effective rank / maximum"),
    ("diag/grad_norm", "Gradient norm before clipping"),
    ("loss/entropy", "Policy entropy (nats)"),
]


def load(run: SweepRun) -> pd.DataFrame | None:
    """The run's metrics plus `steps` (env steps so far) and `hours` (training time so far)."""
    path = run.dir / "metrics.jsonl"
    if not path.exists() or not path.stat().st_size:
        return None
    m = load_metrics(run.dir)
    m = m[~m.index.duplicated(keep="last")].sort_index()
    if BENCH_OBJECTIVE not in m or not m[BENCH_OBJECTIVE].notna().any():
        return None
    m["steps"] = (m.index + 1) * run.cfg.batch_size
    m["hours"] = (run.cfg.batch_size / m["perf/sps"]).cumsum() / 3600
    return m


def collect(runs: list[SweepRun], partial: bool = False) -> tuple[dict[str, list[pd.DataFrame]], list[str]]:
    """({variant: metrics of its usable runs}, [why each other run was left out])."""
    data: dict[str, list[pd.DataFrame]] = {}
    skipped = []
    for r in runs:
        m = load(r)
        if m is None:
            skipped.append(f"{r.name}: no benchmark evals in {r.dir}")
        elif m.index[-1] + 1 < r.cfg.run.n_updates and not partial:
            skipped.append(f"{r.name}: unfinished ({m.index[-1] + 1} of {r.cfg.run.n_updates} updates)")
        else:
            data.setdefault(r.variant, []).append(m)
    return data, skipped


def final(m: pd.DataFrame, key: str, k: int = LAST_K) -> float:
    return float(m[key].dropna().tail(k).mean()) if key in m else float("nan")


def summarize(runs: list[SweepRun], data: dict[str, list[pd.DataFrame]]) -> pd.DataFrame:
    """One row per variant, fewest parameters first."""
    arch = {r.variant: r.cfg.run.arch for r in runs}
    rows = []
    for variant, ms in data.items():
        wins = [final(m, BENCH_OBJECTIVE) for m in ms]
        rows.append({
            "variant": variant, "arch": arch[variant], "seeds": len(ms), "params": int(final(ms[0], "diag/params")),
            "win_rate": np.mean(wins), "win_rate_sd": np.std(wins, ddof=1) if len(wins) > 1 else np.nan,
            "train_hours": np.mean([m["hours"].iloc[-1] for m in ms]),
            **{key.split("/")[1]: np.mean([final(m, key) for m in ms]) for key, _ in CURVES[1:]},
        })
    return pd.DataFrame(rows).sort_values(["params", "variant"]).reset_index(drop=True)


def seed_mean(ms: list[pd.DataFrame], x: str, y: str) -> pd.DataFrame:
    """x and y averaged over seeds, update by update, where every seed has a value."""
    parts = [m[[x, y]].dropna() for m in ms if y in m]
    if len(parts) < len(ms):
        return pd.DataFrame(columns=[x, y])
    out = pd.concat(parts, axis=1, join="inner", keys=range(len(parts))).T.groupby(level=1).mean().T
    # metrics logged every update are noisy: a running mean over SMOOTH updates (eval metrics are sparser)
    if len(out) > 1 and out.index[1] - out.index[0] == 1:
        out[y] = out[y].rolling(SMOOTH, min_periods=1).mean()
    return out


def colors(summary: pd.DataFrame) -> dict[str, str]:
    """A fixed colour per variant: its architecture's ramp, darker = more parameters."""
    out = {}
    for i, (_, g) in enumerate(summary.groupby("arch", sort=True)):
        ramp = RAMPS[i % len(RAMPS)]
        for j, v in enumerate(g["variant"]):
            out[v] = ramp[round(j * (len(ramp) - 1) / max(1, len(g) - 1))]
    return out


def _percent(ax) -> None:
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")


def plot_params(s: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for i, (arch, g) in enumerate(s.groupby("arch", sort=True)):
        ax.errorbar(g["params"], g["win_rate"], yerr=g["win_rate_sd"].fillna(0), color=SERIES[i], label=arch,
                    marker=MARKERS[i % len(MARKERS)], markersize=8, markeredgecolor="white", linewidth=0, elinewidth=1.5)
        above = i % 2 == 1  # one side per architecture, so neighbours' names don't collide
        for r in g.itertuples():
            ax.annotate(r.variant.removeprefix(f"{arch}-"), (r.params, r.win_rate), xytext=(-7 if above else 7, 7 if above else -7),
                        textcoords="offset points", ha="right" if above else "left", va="bottom" if above else "top", fontsize=8, color=INK2)
    ax.set_xscale("log")
    ax.margins(x=0.18, y=0.15)
    _percent(ax)
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("Trainable parameters (log scale)")
    ax.set_ylabel("Benchmark win rate")
    ax.set_title(f"Benchmark win rate by network size (mean of the last {LAST_K} evals; bars: ± sd over seeds)")
    ax.legend(title="arch", loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_curves(s: pd.DataFrame, data, curves, x: str, xlabel: str, title: str, path: Path) -> None:
    """One row per metric, one column per architecture, sharing axes; a line per variant (mean over seeds)."""
    archs = sorted(s["arch"].unique())
    curves = [c for c in curves if any(c[0] in m for ms in data.values() for m in ms)]
    fig, axes = plt.subplots(len(curves), len(archs), figsize=(4.6 * len(archs), 2.5 * len(curves) + 0.9),
                             sharex=True, sharey="row", squeeze=False, layout="constrained")
    color = colors(s)
    for row, (key, label) in zip(axes, curves):
        for ax, arch in zip(row, archs):
            for v in s.loc[s["arch"] == arch, "variant"]:
                c = seed_mean(data[v], x, key)
                ax.plot(c[x], c[key], color=color[v], label=v, marker="o" if len(c) < 3 else None, markersize=4)
        row[0].set_ylabel(label)
        if key == BENCH_OBJECTIVE:
            _percent(row[0])
    for ax, arch in zip(axes[0], archs):
        ax.set_title(arch)
        ax.legend(loc="best", labelcolor=INK)
    for ax in axes[-1]:
        ax.set_xlabel(xlabel)
        ax.spines["bottom"].set_color(AXIS)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def build(runs: list[SweepRun], out: Path, partial: bool = False, log_fn=print) -> pd.DataFrame:
    """Write the plots and summary.csv to `out`. Returns the summary."""
    data, skipped = collect(runs, partial)
    if skipped:
        log_fn(f"left out {len(skipped)} of {len(runs)} runs:")
        for line in skipped:
            log_fn(f"  {line}")
    if not data:
        raise SystemExit("no usable runs: start the sweep with python -m agents.ppo.sweep (or pass --partial)")
    out.mkdir(parents=True, exist_ok=True)
    s = summarize(runs, data)
    s.to_csv(out / "summary.csv", index=False)
    plot_params(s, out / "win_rate_vs_params.png")
    plot_curves(s, data, CURVES[:1], "hours", "Training time (hours, without evaluations)",
                "Benchmark win rate by training time (mean over seeds)", out / "win_rate_vs_time.png")
    plot_curves(s, data, CURVES, "steps", "Env steps", f"Network diagnostics (mean over seeds; per-update metrics: running mean of {SMOOTH})", out / "diag_curves.png")
    return s


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("overrides", nargs="*", metavar="group.key=value", help="the overrides the sweep was started with")
    ap.add_argument("--config", default="configs/sweeps/capacity.yaml", metavar="YAML", help="the sweep file")
    ap.add_argument("--only", nargs="+", metavar="VARIANT", help="just these variants")
    ap.add_argument("--seeds", type=int, nargs="+", help="instead of the file's seeds (put group.key=value overrides before --seeds and --only)")
    ap.add_argument("--partial", action="store_true", help="include runs that haven't finished")
    ap.add_argument("--out", type=Path, help="output folder (default <runs_dir>/<sweep name>-report)")
    args = ap.parse_intermixed_args(argv)
    try:
        runs = plan(args.config, args.overrides, args.only, args.seeds)
    except ConfigError as e:
        raise SystemExit(f"config: {e}") from None
    out = args.out or Path(runs[0].cfg.run.runs_dir) / f"{Path(args.config).stem}-report"
    s = build(runs, out, args.partial)
    print(s.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
