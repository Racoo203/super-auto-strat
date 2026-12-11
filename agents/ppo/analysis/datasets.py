"""Data kept for training later models: logged PPO rollouts and a battle-outcome table.

Rollouts (written by train.py when cfg.run.log_rollouts_every > 0):

    runs/<run>/rollouts/update_XXXX.npz   one rollout: (T, N) arrays + metadata
    data = load_rollouts("runs/baseline")  # every file stacked along a leading "rollout" axis

    keys: obs (R, T, N, obs_size) float16, masks (R, T, N, n_actions) bool, actions, log_probs,
    values, rewards, dones (R, T, N), seat_policy (R, N), update (R,); gammas (R, T, N), the
    per-step discount compute_gae used (only when every file has it: older files lack it)

  Row t of column n is what seat n saw (obs, mask), did (action, log pi_old, V_old) and got back
  (reward, done) at step t, the buffer.py convention. A column is one seat's trajectory, so an
  episode continues across consecutive steps until `done`, and may start in an earlier rollout and
  end in a later one: each file holds episode *fragments*. obs is stored as float16 (features are
  in [0, 5]), so cast before feeding a network. Use cases: offline RL (CQL/IQL), sequence models
  (Decision Transformer), or distillation states (distill.py --from-rollouts).

Battles (one row per battle, from replays and optionally simulated from saved ghost pools):

    python -m agents.ppo.datasets battles runs/baseline [runs/other ...] -o battles.csv.gz
    python -m agents.ppo.datasets battles runs/baseline --simulate 20000 -o battles.csv.gz

  Columns: run, kind (random / vs_ghosts / ... / simulated), update, round, outcome (team's view),
  opponent_source, then t{1..5}_{name,attack,health,level,perk,tier} for the team and
  o{1..5}_* for the opponent (empty when the slot is). `--simulate N` fights N random pairs of
  same-round ghosts from each run's saved pool through the battle engine: cheap, large and
  balanced data for a battle-outcome model.
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd

from sap.battle import fight
from sap.config import TEAM_SIZE
from sap.ghosts import GhostPool
from sap.serialize import team_to_dict

from ..experiments import _git_commit

ROLLOUT_KEYS = ("obs", "masks", "actions", "log_probs", "values", "rewards", "dones")
OPTIONAL_ROLLOUT_KEYS = ("gammas",)  # missing in files written before gamma_mode existed
PET_KEYS = ("name", "attack", "health", "level", "perk", "tier")


# --- rollouts --------------------------------------------------------------------------------
def save_rollout(buffer, seat_policy, path: str | Path, **meta) -> Path:
    """Write one filled RolloutBuffer (and which policy played each column) as a compressed .npz."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {
        "obs": buffer.obs.detach().cpu().numpy().astype(np.float16),
        "masks": np.packbits(buffer.masks.detach().cpu().numpy(), axis=-1),
        "actions": buffer.actions.detach().cpu().numpy().astype(np.int16),
        "log_probs": buffer.log_probs.detach().cpu().numpy().astype(np.float32),
        "values": buffer.values.detach().cpu().numpy().astype(np.float32),
        "rewards": buffer.rewards.detach().cpu().numpy().astype(np.float32),
        "dones": buffer.dones.detach().cpu().numpy().astype(bool),
        "gammas": buffer.gammas.detach().cpu().numpy().astype(np.float32),
        "seat_policy": np.asarray(seat_policy, dtype=np.int16),
    }
    meta = {"obs_size": int(buffer.obs.shape[-1]), "n_actions": int(buffer.masks.shape[-1]),
            "git": _git_commit(), **meta}
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, meta=np.array(json.dumps(meta)), **arrays)
    tmp.replace(path)
    return path


def read_rollout(path: str | Path) -> dict:
    """One rollout file as a dict of arrays (masks unpacked) plus "meta"."""
    with np.load(path) as z:
        meta = json.loads(str(z["meta"]))
        out = {k: z[k] for k in z.files if k != "meta"}
    out["masks"] = np.unpackbits(out["masks"], axis=-1, count=meta["n_actions"]).astype(bool)
    out["meta"] = meta
    return out


def rollout_files(run_dir: str | Path) -> list[Path]:
    return sorted((Path(run_dir) / "rollouts").glob("update_*.npz"))


def load_rollouts(run_dir: str | Path, max_files: int | None = None) -> dict:
    """Every logged rollout of a run stacked along a leading axis (see module docstring). Files
    whose obs/action sizes differ from the first one (the env changed mid-run) are skipped."""
    files = rollout_files(run_dir)
    if max_files:
        files = files[-max_files:]
    if not files:
        raise FileNotFoundError(f"no rollouts in {run_dir}/rollouts (train with --log-rollouts-every K)")
    rolls = [read_rollout(f) for f in files]
    first = rolls[0]["meta"]
    rolls = [r for r in rolls if (r["meta"]["obs_size"], r["meta"]["n_actions"]) == (first["obs_size"], first["n_actions"])]
    out = {k: np.stack([r[k] for r in rolls]) for k in (*ROLLOUT_KEYS, "seat_policy")}
    for k in OPTIONAL_ROLLOUT_KEYS:
        if all(k in r for r in rolls):
            out[k] = np.stack([r[k] for r in rolls])
    out["update"] = np.array([r["meta"].get("update", -1) for r in rolls])
    out["meta"] = first
    return out


# --- battles ----------------------------------------------------------------------------------------
def battle_row(team: list[dict], opp: list[dict], **base) -> dict:
    row = dict(base)
    for prefix, pets in (("t", team), ("o", opp)):
        for slot in range(TEAM_SIZE):
            p = pets[slot] if slot < len(pets) else {}
            for k in PET_KEYS:
                row[f"{prefix}{slot + 1}_{k}"] = p.get(k)
    return row


def replay_battles(run_dir: str | Path) -> pd.DataFrame:
    """Every battle in a run's replays as flat rows."""
    from .tables import load_run

    b = load_run(run_dir).battles
    rows = [battle_row(r.team, r.opponent, run=r.run, kind=r.kind, update=r.update, round=r.round,
                       outcome=r.outcome, opponent_source=r.opponent_source)
            for r in b.itertuples(index=False)]
    return pd.DataFrame(rows)


def simulate_battles(pool_path: str | Path, n: int, seed: int = 0, run: str = "") -> pd.DataFrame:
    """Fight `n` random pairs of same-round ghosts from a saved pool. Each row is one battle from
    the first team's point of view."""
    _, ghosts = GhostPool.read(pool_path)
    by_round: dict[int, list] = {}
    for _, g in ghosts:
        by_round.setdefault(g.round, []).append(g)
    rounds = [r for r, gs in by_round.items() if len(gs) >= 2]
    if not rounds:
        return pd.DataFrame()
    rng = random.Random(seed)
    rows = []
    for _ in range(n):
        r = rng.choice(rounds)
        a, b = rng.sample(by_round[r], 2)
        result = fight(a.team, b.team, rng=rng)
        rows.append(battle_row(team_to_dict(a.team)["pets"], team_to_dict(b.team)["pets"], run=run, kind="simulated",
                               update=-1, round=r, outcome=result.outcome.value, opponent_source=b.source,
                               team_source=a.source))
    return pd.DataFrame(rows)


def export_battles(runs: list[str | Path], simulate: int = 0, seed: int = 0) -> pd.DataFrame:
    frames = []
    for run in runs:
        run = Path(run)
        frames.append(replay_battles(run))
        pool = run / "ghosts" / "latest.jsonl"
        if simulate and pool.exists():
            frames.append(simulate_battles(pool, simulate, seed=seed, run=run.name))
    frames = [f for f in frames if not f.empty]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("battles", help="export one row per battle")
    b.add_argument("runs", nargs="+")
    b.add_argument("-o", "--out", required=True, help=".csv or .csv.gz")
    b.add_argument("--simulate", type=int, default=0, help="also fight N random ghost pairs per run's saved pool")
    b.add_argument("--seed", type=int, default=0)
    r = sub.add_parser("rollouts", help="summarise a run's logged rollouts")
    r.add_argument("run")
    args = ap.parse_args(argv)

    if args.cmd == "battles":
        df = export_battles(args.runs, args.simulate, args.seed)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.out, index=False)
        counts = df.groupby("kind").size().to_dict() if not df.empty else {}
        print(f"{len(df)} battles -> {args.out}  {counts}")
    else:
        files = rollout_files(args.run)
        if not files:
            raise SystemExit(f"no rollouts in {args.run}/rollouts")
        d = read_rollout(files[-1])
        t, n = d["actions"].shape
        print(f"{len(files)} rollout files, each {t} steps x {n} seats = {t * n} transitions "
              f"(obs {d['meta']['obs_size']}, actions {d['meta']['n_actions']}); "
              f"total {len(files) * t * n} transitions, {_size(sum(f.stat().st_size for f in files))}")


def _size(n: int) -> str:
    return f"{n / 1e6:.1f} MB" if n >= 1e6 else f"{n / 1e3:.0f} KB"


if __name__ == "__main__":
    main()
