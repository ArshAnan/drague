"""A short training cell writes the run log, the budget, and a clip."""

import json
from pathlib import Path

import numpy as np

from drague.config import GameConfig
from drague.train import train, train_experiment


def _cfg():
    return GameConfig(n_pursuers=2, episode_seconds=0.15)


def _summary(run: Path):
    return json.loads((run / "summary.json").read_text(encoding="utf-8"))


def _manifest(run: Path):
    return json.loads((run / "manifest.json").read_text(encoding="utf-8"))


def test_selfplay_matches_budget_and_writes_a_clip(tmp_path):
    run = train(
        method="selfplay", seed=0, budget=12, n_worlds=4, video="first",
        results_dir=tmp_path, cfg=_cfg(), measure_exploitability=False,
        eval_episodes=4, scripted_fraction=0.0, command="test",
    )
    manifest = _manifest(run)
    assert manifest["budget"]["env_steps_total"] == 12
    assert manifest["budget"]["env_steps_exploiter"] == 0
    metrics = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    assert metrics
    assert np.isfinite(metrics[-1]["policy_loss"])
    assert "pursuer_win_rate" in metrics[-1]
    clips = list((run / "videos").glob("ep0_vs_learned.*"))
    assert clips and clips[0].stat().st_size > 0
    assert (run / "checkpoints" / "pursuer.msgpack").is_file()
    assert _summary(run)["n_episodes"] >= 1


def test_pfsp_and_league_budgets(tmp_path):
    pfsp = train(
        method="pfsp", seed=0, budget=12, n_worlds=4, video="none",
        results_dir=tmp_path / "pfsp", cfg=_cfg(), measure_exploitability=False,
        eval_episodes=4, scripted_fraction=0.0, command="test",
    )
    assert _manifest(pfsp)["budget"]["env_steps_total"] == 12
    assert _manifest(pfsp)["budget"]["env_steps_exploiter"] == 0

    league = train(
        method="league", seed=0, budget=24, n_worlds=4, video="none",
        results_dir=tmp_path / "league", cfg=_cfg(), measure_exploitability=False,
        eval_episodes=4, exploiter_fraction=0.5, scripted_fraction=0.0, command="test",
    )
    budget = _manifest(league)["budget"]
    assert budget["env_steps_total"] == 24
    assert budget["env_steps_exploiter"] > 0
    assert budget["env_steps_main"] + budget["env_steps_exploiter"] == 24
    assert (league / "checkpoints" / "exploiter.msgpack").is_file()


def test_train_experiment_writes_all_three_methods(tmp_path):
    experiment = tmp_path / "p2_s0"
    runs = train_experiment(
        experiment, seed=0, budget=12, n_worlds=4, video="none",
        cfg=_cfg(), measure_exploitability=False, eval_episodes=4,
        scripted_fraction=0.0, command="test",
    )
    assert [run.name for run in runs] == ["selfplay", "pfsp", "league"]
    for run in runs:
        assert (run / "checkpoints" / "pursuer.msgpack").is_file()
        assert (run / "checkpoints" / "evader.msgpack").is_file()
        assert _manifest(run)["budget"]["env_steps_total"] == 12
    saved = json.loads((experiment / "experiment.json").read_text(encoding="utf-8"))
    assert saved["methods"] == ["selfplay", "pfsp", "league"]
    assert saved["n_pursuers"] == 2


def test_scripted_fraction_is_a_budget_share(tmp_path):
    run = train(
        method="selfplay", seed=0, budget=24, n_worlds=4, video="none",
        results_dir=tmp_path, cfg=_cfg(), measure_exploitability=False,
        eval_episodes=4, scripted_fraction=0.5, command="test",
    )
    manifest = _manifest(run)
    budget = manifest["budget"]
    assert budget["env_steps_total"] == 24
    assert budget["env_steps_scripted"] == 12
    assert manifest["hparams"]["scripted_budget"] == 12
    episodes = [json.loads(line) for line in (run / "episodes.jsonl").read_text().splitlines()]
    tagged = [ep for ep in episodes if ep.get("evader_scripted")]
    untagged = [ep for ep in episodes if not ep.get("evader_scripted")]
    assert tagged and untagged
    assert {ep["evader_scripted"] for ep in tagged} == {"idle", "flee"}
    metrics = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    assert any("scripted_win_rate" in row for row in metrics)
    assert any("timeout_win_rate" in row for row in metrics)
    assert all(np.isfinite(row["policy_loss"]) for row in metrics if "policy_loss" in row)


def test_scripted_share_matches_across_methods(tmp_path):
    shares = []
    for method in ("selfplay", "pfsp", "league"):
        run = train(
            method=method, seed=0, budget=32, n_worlds=4, video="none",
            results_dir=tmp_path / method, cfg=_cfg(), measure_exploitability=False,
            eval_episodes=2, scripted_fraction=0.5, exploiter_fraction=0.5, command="test",
        )
        budget = _manifest(run)["budget"]
        assert budget["env_steps_total"] == 32
        shares.append(budget["env_steps_scripted"])
    assert shares == [16, 16, 16]


def test_fresh_exploiter_and_midpoint_are_saved(tmp_path):
    run = train(
        method="selfplay", seed=1, budget=16, n_worlds=4, video="none",
        results_dir=tmp_path, cfg=_cfg(), measure_exploitability=True,
        fresh_budget=8, eval_episodes=2, scripted_fraction=0.0, command="test",
    )
    assert (run / "checkpoints" / "pursuer.msgpack").is_file()
    assert (run / "checkpoints" / "evader.msgpack").is_file()
    assert (run / "checkpoints" / "fresh_exploiter.msgpack").is_file()
    assert (run / "checkpoints" / "mid" / "pursuer.msgpack").is_file()
    assert (run / "checkpoints" / "mid" / "evader.msgpack").is_file()
    meta = json.loads((run / "checkpoints" / "meta.json").read_text(encoding="utf-8"))
    assert meta["evader_max_speed"] == _cfg().evader_max_speed
    assert meta["log_std_min"] == -1.0
    assert meta["n_pursuers"] == 2
    assert meta["hidden"] == 64
    assert meta["snapshot"] == "final"
    assert meta["backend"] == "point_mass"
    mid = json.loads((run / "checkpoints" / "mid" / "meta.json").read_text(encoding="utf-8"))
    assert mid["snapshot"] == "mid"
    assert mid["evader_max_speed"] == meta["evader_max_speed"]
    saved = _manifest(run)["hparams"]["checkpoints"]
    assert "fresh_exploiter" in saved
    assert "pursuer" in saved
