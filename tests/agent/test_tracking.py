"""Observability: env rendering, recorded episodes, checkpoints and run tracking (Optuna + files)."""

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
optuna = pytest.importorskip("optuna")

from agents.ppo import (  # noqa: E402
    ActorCritic, ExperimentConfig, Run, load_checkpoint, load_metrics, load_replays, load_runs,
    play_episode, prune_checkpoints, save_checkpoint, save_replays, train,
)
from agents.ppo.cli.replay import summarize  # noqa: E402
from sap.env import ACTIONS, OBS_SIZE, SapEnv, describe_action  # noqa: E402


def tiny_model():
    torch.manual_seed(0)
    return ActorCritic(OBS_SIZE, len(ACTIONS), hidden=(16,))


def tiny_cfg(tmp_path, **kw):
    base = dict(
        n_envs=2, n_steps=16, n_updates=3, minibatch_size=16, hidden=(16,), async_envs=False,
        eval_every=2, eval_episodes=2, checkpoint_every=2, runs_dir=str(tmp_path),
    )
    return ExperimentConfig.from_flat({**base, **kw})


def test_ansi_render_shows_state_last_action_and_battle():
    env = SapEnv(render_mode="ansi")
    obs, info = env.reset(seed=0)
    assert "Round 1" in env.render() and "Store" in env.render()
    end_turn = len(ACTIONS) - 1
    env.step(end_turn)
    frame = env.render()
    assert f"Last action: {describe_action(end_turn)}" in frame
    assert "--- Battle:" in frame and "Opponent" in frame and "Round 2" in frame


def test_render_policy_overlay_marks_chosen_action():
    env = SapEnv(render_mode="ansi")
    env.reset(seed=0)
    from sap.env.render import render_policy

    frame = env.render(policy=render_policy([(0, 0.7), (131, 0.3)], value=0.5, chosen=131))
    assert "V(s) = +0.50" in frame and "> " in frame and "70.0%" in frame


def test_play_episode_records_a_full_game_and_round_trips(tmp_path):
    rec = play_episode(tiny_model(), SapEnv(render_mode="ansi"), seed=1)
    assert rec.steps and rec.steps[0].frame and rec.final_frame
    assert rec.wins + rec.losses + rec.draws == sum(s.battle is not None for s in rec.steps)
    assert all(abs(sum(p for _, p in s.probs)) <= 1.0 + 1e-6 for s in rec.steps)
    assert rec.ret == pytest.approx(sum(s.reward for s in rec.steps))
    (back,) = load_replays(save_replays([rec], tmp_path / "r.jsonl"))
    assert back == rec
    assert f"seed 1:" in summarize(back)


def test_checkpoint_round_trip(tmp_path):
    model = tiny_model()
    cfg = ExperimentConfig.from_flat(hidden=(16,))
    path = save_checkpoint(tmp_path / "c.pt", model, None, cfg, update=7)
    loaded, cfg2, ckpt = load_checkpoint(path, device="cpu")
    obs = torch.rand(3, OBS_SIZE)
    assert torch.allclose(model(obs)[0], loaded(obs)[0])
    assert cfg2 == cfg and ckpt["update"] == 7


def test_train_tracks_the_run(tmp_path):
    cfg = tiny_cfg(tmp_path)
    result = train(cfg, "smoke", log_fn=None)
    d = result.run_dir
    for f in ("checkpoints/latest.pt", "checkpoints/best.pt", "checkpoints/update_0001.pt",
              "replays/update_0001.jsonl", "replays/update_0002.jsonl", "metrics.jsonl", "config.yaml"):
        assert (d / f).exists(), f
    assert list((d / "tb").iterdir())  # TensorBoard events
    metrics = load_metrics(d)
    assert list(metrics.index) == [0, 1, 2]
    assert {"loss/policy", "loss/approx_kl", "perf/sps"} <= set(metrics.columns)
    assert metrics["eval/win_rate"].notna().sum() == 2

    runs = load_runs(runs_dir=str(tmp_path))
    row = runs.iloc[-1]
    assert row["state"] == "COMPLETE" and row["user_attrs_run_name"] == "smoke"
    assert row["value"] == pytest.approx(result.best_objective)
    assert row["params_lr"] == pytest.approx(cfg.ppo.lr) and row["user_attrs_cfg.hidden"] == [16]


def test_summarize_rounds_mean_p90_max_and_forced_rate():
    from agents.ppo.core.tracking import summarize_rounds

    out = summarize_rounds(list(range(1, 11)), [False] * 9 + [True], prefix="train/")
    assert out == pytest.approx({
        "train/shop_actions_per_round": 5.5, "train/shop_actions_per_round_p90": 9.1,
        "train/shop_actions_per_round_max": 10.0, "train/forced_end_turn_rate": 0.1,
    })
    assert summarize_rounds([], []) == {}


def test_tracker_collects_rounds_from_info_and_final_info():
    from agents.ppo import EpisodeTracker

    t = EpisodeTracker(3)
    # env 0: a voluntary end turn; env 1: forced after 30; env 2: a shop action
    t.update(np.zeros(3), np.zeros(3, bool), {
        "round_shop_actions": np.array([4, 30, 0]), "_round_shop_actions": np.array([True, True, False]),
        "forced_end_turn": np.array([False, True, False]), "_forced_end_turn": np.array([False, True, False]),
    })
    # env 2's round ended the game: its info is in final_info
    t.update(np.zeros(3), np.array([False, False, True]), {"final_info": {
        "round_shop_actions": np.array([0, 0, 7]), "_round_shop_actions": np.array([False, False, True]),
    }})
    assert [tuple(r) for r in t.pop_rounds()] == [(0, 4, False), (1, 30, True), (2, 7, False)]
    assert t.pop_rounds() == []


def test_train_and_eval_log_shop_actions_per_round(tmp_path):
    result = train(tiny_cfg(tmp_path, max_shop_actions=5, n_steps=32), "rounds", log_fn=None)
    m = load_metrics(result.run_dir)
    for pre in ("train/", "eval/"):
        cols = [f"{pre}shop_actions_per_round{s}" for s in ("", "_p90", "_max")] + [f"{pre}forced_end_turn_rate"]
        assert set(cols) <= set(m.columns), pre
        assert (m[f"{pre}shop_actions_per_round_max"].dropna() <= 5).all()
        assert m[f"{pre}forced_end_turn_rate"].dropna().between(0, 1).all()


def test_eval_round_metrics_count_forced_rounds():
    from agents.ppo.evaluation.evaluate import evaluate, summarize_records

    recs = evaluate(tiny_model(), 2, env_kwargs={"max_shop_actions": 1}, record_frames=False)
    ends = [s for r in recs for s in r.steps if s.battle is not None]
    assert all(s.round_shop_actions is not None for s in ends)
    m = summarize_records(recs)
    assert m["eval/shop_actions_per_round_max"] <= 1
    forced = sum(s.forced_end_turn for s in ends) / len(ends)
    assert m["eval/forced_end_turn_rate"] == pytest.approx(forced)


def test_crashed_run_is_marked_failed_and_keeps_its_logs(tmp_path):
    cfg = tiny_cfg(tmp_path)
    with pytest.raises(RuntimeError):
        with Run(cfg, "crash", tensorboard=False) as run:
            run.log(0, {"train/win_rate": 0.25})
            raise RuntimeError("boom")
    row = load_runs(runs_dir=str(tmp_path)).iloc[-1]
    assert row["state"] == "FAIL" and "boom" in row["user_attrs_error"]
    lines = (tmp_path / "crash" / "metrics.jsonl").read_text().splitlines()
    assert json.loads(lines[0])["train/win_rate"] == 0.25


def test_run_name_is_not_reused(tmp_path):
    cfg = tiny_cfg(tmp_path)
    with Run(cfg, "same", tensorboard=False) as a:
        a.log(0, {})
    with Run(cfg, "same", tensorboard=False) as b:
        pass
    assert a.dir != b.dir
    assert np.all(load_runs(runs_dir=str(tmp_path))["state"] == "COMPLETE")


def test_two_policy_self_play_trains_both_and_tracks_each(tmp_path):
    cfg = tiny_cfg(tmp_path, n_envs=4, n_policies=2, n_updates=2, eval_every=2, checkpoint_every=0)
    result = train(cfg, "duel", log_fn=None)
    ck = result.run_dir / "checkpoints"
    for f in ("latest.pt", "latest_p1.pt", "best.pt", "best_p1.pt"):
        assert (ck / f).exists(), f
    p1, _, raw = load_checkpoint(ck / "latest_p1.pt", device="cpu")
    assert raw["policy"] == 1 and len(result.models) == 2
    m = load_metrics(result.run_dir)
    assert {"loss/policy", "loss/p1/policy", "ghosts/pool_size"} <= set(m.columns)
    assert m["ghosts/pool_size"].iloc[-1] > 0
    assert {"eval/vs_ghosts/battle_win_rate", "eval/h2h_p0_vs_p1/battle_win_rate"} <= set(m.columns)


def test_pfsp_self_play_logs_entropy_saves_the_table_and_resumes_it(tmp_path, monkeypatch):
    from agents.ppo.selfplay.pfsp import WinRateTable

    cfg = tiny_cfg(tmp_path, n_envs=4, n_policies=2, n_updates=2, eval_every=0, checkpoint_every=0,
                   sampling="pfsp", pfsp_power=3.0, random_opponent_prob=0.0)
    r1 = train(cfg, "pfsp", log_fn=None)
    m = load_metrics(r1.run_dir)
    assert "ghosts/pfsp_entropy" in m.columns and (m["ghosts/pfsp_entropy"].dropna() >= 0).all()
    saved = WinRateTable.load(r1.run_dir / "ghosts" / "pfsp.json")
    assert saved.rates and {p for p, _, _ in saved.rates} == {0, 1}
    assert all(s != p for p, s, _ in saved.rates)  # "others": each policy only met the other's ghosts

    loaded = []
    real_load = WinRateTable.load.__func__
    monkeypatch.setattr(WinRateTable, "load",  # the class train.py uses
                        classmethod(lambda cls, *a, **kw: loaded.append(a) or real_load(cls, *a, **kw)))
    train(cfg.with_flat(n_updates=3), "pfsp", log_fn=None, resume=True)
    assert loaded and loaded[0][0] == r1.run_dir / "ghosts" / "pfsp.json"


def test_train_refuses_an_unknown_sampling_mode(tmp_path):
    with pytest.raises(ValueError, match="sampling"):
        train(tiny_cfg(tmp_path, sampling="prioritised", n_updates=1), "bad", log_fn=None)


def test_uniform_self_play_logs_entropy_too(tmp_path):
    result = train(tiny_cfg(tmp_path, n_updates=2, eval_every=0, checkpoint_every=0), "uni", log_fn=None)
    m = load_metrics(result.run_dir)
    assert (m["ghosts/pfsp_entropy"].dropna() == 0).all()  # one policy: every live ghost is source 0
    assert (result.run_dir / "ghosts" / "pfsp.json").exists()


def test_random_opponent_mode_has_no_ghosts(tmp_path):
    result = train(tiny_cfg(tmp_path, opponent="random", n_updates=1, eval_every=0), "rand", log_fn=None)
    assert "ghosts/pool_size" not in load_metrics(result.run_dir).columns


def test_resume_continues_from_the_last_checkpoint_update(tmp_path):
    cfg = tiny_cfg(tmp_path, n_updates=2, eval_every=0, checkpoint_every=0)
    r1 = train(cfg, "resumed", log_fn=None)
    r2 = train(cfg.with_flat(n_updates=4), "resumed", log_fn=None, resume=True)

    assert r2.run_dir == r1.run_dir  # same directory: resume must not trigger the collision rename
    assert list(load_metrics(r2.run_dir).index) == [0, 1, 2, 3]  # appended, not restarted

    resumed_row = load_runs(runs_dir=str(tmp_path))
    resumed_row = resumed_row[resumed_row["user_attrs_run_name"] == "resumed"].iloc[-1]
    assert resumed_row["user_attrs_resumed_from_update"] == 2
    from sap.version import engine_stamp

    for k, v in engine_stamp().items():  # every trial records the engine it trained under
        assert resumed_row[f"user_attrs_{k}"] == v


def test_resume_without_a_prior_checkpoint_just_starts_from_zero(tmp_path):
    cfg = tiny_cfg(tmp_path, n_updates=2, eval_every=0, checkpoint_every=0)
    result = train(cfg, "fresh", log_fn=None, resume=True)
    assert list(load_metrics(result.run_dir).index) == [0, 1]


def test_checkpoint_rotation_keeps_only_the_newest(tmp_path):
    cfg = tiny_cfg(tmp_path, n_updates=6, eval_every=0, checkpoint_every=2, keep_checkpoints=1)
    result = train(cfg, "rotate", log_fn=None)
    numbered = sorted(p.name for p in (result.run_dir / "checkpoints").glob("update_*.pt"))
    assert numbered == ["update_0005.pt"]


def test_prune_checkpoints_keeps_each_policy_suffix_separately(tmp_path):
    for i in range(3):
        (tmp_path / f"update_{i:04d}.pt").write_bytes(b"x")
        (tmp_path / f"update_{i:04d}_p1.pt").write_bytes(b"x")
    prune_checkpoints(tmp_path, keep=1)
    remaining = sorted(p.name for p in tmp_path.glob("update_*.pt"))
    assert remaining == ["update_0002.pt", "update_0002_p1.pt"]


def test_prune_checkpoints_keeps_everything_when_keep_is_zero(tmp_path):
    for i in range(3):
        (tmp_path / f"update_{i:04d}.pt").write_bytes(b"x")
    prune_checkpoints(tmp_path, keep=0)
    assert len(list(tmp_path.glob("update_*.pt"))) == 3


def test_watch_against_another_policys_ghosts():
    from agents.ppo.cli.watch import watch

    frames = []
    (rec,) = watch(tiny_model(), vs=tiny_model(), vs_games=2, seed=0, delay=0, printer=frames.append)
    sources = {s.battle["opponent_source"] for s in rec.steps if s.battle}
    assert 1 in sources and frames


def test_play_episode_accepts_a_scripted_policy_with_the_same_record_shape():
    from agents.ppo.evaluation.evaluate import Policy, policy_view

    model = tiny_model()

    class ArgmaxOf:  # a scripted Policy that replays the model's greedy choice
        resets = 0

        def reset(self):
            self.resets += 1

        def act(self, env, obs, mask):
            probs, _, _ = policy_view(model, obs, mask, "cpu")
            return int(np.argmax(probs))

    bot = ArgmaxOf()
    assert isinstance(bot, Policy)
    net = play_episode(model, SapEnv(render_mode="ansi"), seed=3, greedy=True)
    scripted = play_episode(bot, SapEnv(render_mode="ansi"), seed=3)
    assert bot.resets == 1
    assert [s.action for s in scripted.steps] == [s.action for s in net.steps]
    assert (scripted.won, scripted.wins, scripted.rounds) == (net.won, net.wins, net.rounds)
    assert all(s.probs == [(s.action, 1.0)] and s.value == 0.0 for s in scripted.steps)


# --- the benchmark objective (agents/ppo/evaluation/benchmark.py) ------------------------------

@pytest.fixture(scope="module")
def tiny_bench(tmp_path_factory):
    from agents.ppo.evaluation.benchmark import build_benchmark

    out = tmp_path_factory.mktemp("bench") / "bench-test.jsonl"
    return build_benchmark(out, bots=("greedy", "buy_one"), games=2)


def test_build_benchmark_records_engine_and_contents_and_never_overwrites(tiny_bench):
    from agents.ppo.evaluation.benchmark import build_benchmark, load_benchmark
    from sap.ghosts import GhostPool
    from sap.version import engine_stamp

    header, ghosts = GhostPool.read(tiny_bench)
    assert header["benchmark"] == "bench-test"
    assert {k: header[k] for k in engine_stamp()} == engine_stamp()
    assert [c["label"] for c in header["contents"]] == ["bot:greedy", "bot:buy_one"]
    assert sum(c["ghosts"] for c in header["contents"]) == len(ghosts) > 0
    assert {grp for grp, _ in ghosts} == {"frozen"}  # nothing evicted
    pool, _ = load_benchmark(tiny_bench)
    assert pool.count("frozen") == len(ghosts)
    readme = (tiny_bench.parent / "README.md").read_text(encoding="utf-8")
    assert "`bench-test.jsonl`" in readme and engine_stamp()["engine_fingerprint"] in readme
    with pytest.raises(FileExistsError, match="never edited in place"):
        build_benchmark(tiny_bench, bots=("greedy",), games=1)


def test_load_benchmark_refuses_plain_pools_and_other_engines_even_when_allowed(tiny_bench, tmp_path):
    from agents.ppo.evaluation.benchmark import load_benchmark
    from sap.version import EngineMismatchError

    lines = tiny_bench.read_text(encoding="utf-8").splitlines()
    header = json.loads(lines[0])
    old = tmp_path / "old.jsonl"
    old.write_text("\n".join([json.dumps({**header, "engine_version": header["engine_version"] - 1}), *lines[1:]]))
    with pytest.raises(EngineMismatchError):
        load_benchmark(old)
    plain = tmp_path / "plain.jsonl"
    plain.write_text("\n".join([json.dumps({k: v for k, v in header.items() if k != "benchmark"}), *lines[1:]]))
    with pytest.raises(ValueError, match="not a benchmark"):
        load_benchmark(plain)

    cfg = tiny_cfg(tmp_path, benchmark=str(old), allow_engine_mismatch=True)
    with pytest.raises(EngineMismatchError):
        train(cfg, "refused", log_fn=None)
    assert not (tmp_path / "refused").exists()  # refused before the run (and its trial) opened


def test_round_bucket_win_rates_pool_battles_per_bucket():
    from agents.ppo.evaluation.benchmark import round_bucket_win_rates
    from agents.ppo.evaluation.evaluate import EpisodeRecord, StepRecord

    def step(rnd, outcome=None):
        return StepRecord(rnd, 0, "", [], 0.0, 0.0, battle={"outcome": outcome} if outcome else None)

    a = EpisodeRecord(0, [step(1, "win"), step(1), step(2, "loss"), step(5, "draw"), step(9, "win")])
    b = EpisodeRecord(1, [step(3, "win"), step(4, "win"), step(12, "loss")])
    got = round_bucket_win_rates([a, b], prefix="x/")
    assert got == {"x/battle_win_rate/r1-4": 3 / 4, "x/battle_win_rate/r5-8": 0.0, "x/battle_win_rate/r9+": 0.5}
    assert round_bucket_win_rates([EpisodeRecord(0, [step(2, "win")])]) == {"eval/bench/battle_win_rate/r1-4": 1.0}


def test_benchmark_is_the_objective_when_set(tiny_bench, tmp_path):
    import warnings as _warnings

    from agents.ppo.train import BENCH_OBJECTIVE, objective_for

    cfg = tiny_cfg(tmp_path, benchmark=str(tiny_bench), n_updates=3, eval_every=1, checkpoint_every=0)
    assert objective_for(cfg) == BENCH_OBJECTIVE == "eval/bench/win_rate"
    with _warnings.catch_warnings():
        _warnings.filterwarnings("error", message="no benchmark set")
        result = train(cfg, "bench", log_fn=None)

    m = load_metrics(result.run_dir)
    curve = m[BENCH_OBJECTIVE].dropna()
    assert len(curve) == 3
    assert {"eval/bench/battle_win_rate", "eval/bench/battle_win_rate/r1-4", "eval/battle_win_rate"} <= set(m.columns)
    assert result.best_objective == pytest.approx(curve.max())
    row = load_runs(runs_dir=str(tmp_path)).iloc[-1]
    assert row["value"] == pytest.approx(curve.max())
    assert row["user_attrs_objective"] == BENCH_OBJECTIVE and row["user_attrs_benchmark_name"] == "bench-test"
    _, _, best = load_checkpoint(result.run_dir / "checkpoints" / "best.pt", device="cpu")
    assert best["update"] == int(curve.idxmax()) and best[BENCH_OBJECTIVE] == pytest.approx(curve.max())
    assert "eval/battle_win_rate" in best  # the random-team sanity floor is kept with it
    assert (result.run_dir / "replays" / "bench" / "update_0000.jsonl").exists()


def test_battle_objective_and_benchmark_only(tiny_bench, tmp_path):
    from agents.ppo.train import objective_for

    cfg = tiny_cfg(tmp_path, benchmark=str(tiny_bench), n_updates=3, eval_every=1, checkpoint_every=0,
                   eval_objective="battle_win_rate", eval_benchmark_only=True)
    key = objective_for(cfg)
    assert key == "eval/bench/battle_win_rate"
    lines = []
    result = train(cfg, "battles", log_fn=lines.append, log_every=100)
    m = load_metrics(result.run_dir)
    curve = m[key].dropna()
    assert len(curve) == 3 and result.best_objective == pytest.approx(curve.max())
    row = load_runs(runs_dir=str(tmp_path)).iloc[-1]
    assert row["value"] == pytest.approx(curve.max()) and row["user_attrs_objective"] == key
    _, _, best = load_checkpoint(result.run_dir / "checkpoints" / "best.pt", device="cpu")
    assert best["update"] == int(curve.idxmax())
    # only the benchmark games were played, and every eval still prints its progress line
    assert all(c.startswith("eval/bench/") for c in m.columns if c.startswith("eval/"))
    replays = result.run_dir / "replays"
    assert [d.name for d in replays.iterdir()] == ["bench"]
    assert sum("BENCH win" in line for line in lines) == 3


def test_eval_objective_and_benchmark_only_are_validated():
    d = ExperimentConfig().to_dict()
    del d["eval"]["objective"], d["eval"]["benchmark_only"]  # a config saved before they existed
    old = ExperimentConfig.from_dict(d)
    assert (old.eval.objective, old.eval.benchmark_only) == ("win_rate", False)
    with pytest.raises(ValueError, match="eval.objective must be one of"):
        ExperimentConfig.from_flat(eval_objective="wins")
    with pytest.raises(ValueError, match="benchmark_only needs eval.benchmark"):
        ExperimentConfig.from_flat(eval_benchmark_only=True)


def test_benchmark_eval_uses_the_same_games_whatever_the_run_seed(tiny_bench):
    from agents.ppo.evaluation.benchmark import evaluate_benchmark, load_benchmark

    pool, _ = load_benchmark(tiny_bench)
    m1, r1 = evaluate_benchmark(tiny_model(), pool, 2)
    m2, r2 = evaluate_benchmark(tiny_model(), pool, 2)
    assert [r.seed for r in r1] == [r.seed for r in r2] and m1 == m2
