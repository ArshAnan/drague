"""A short training cell writes the run log, the budget, and a clip."""

import json
from pathlib import Path

import numpy as np

from drague.config import GameConfig
from drague.train import train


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
        eval_episodes=4, command="test",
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
        eval_episodes=4, command="test",
    )
    assert _manifest(pfsp)["budget"]["env_steps_total"] == 12
    assert _manifest(pfsp)["budget"]["env_steps_exploiter"] == 0

    league = train(
        method="league", seed=0, budget=24, n_worlds=4, video="none",
        results_dir=tmp_path / "league", cfg=_cfg(), measure_exploitability=False,
        eval_episodes=4, exploiter_fraction=0.5, pursuer_share=0.4, command="test",
    )
    budget = _manifest(league)["budget"]
    assert budget["env_steps_total"] == 24
    assert budget["env_steps_exploiter"] > 0
    assert budget["env_steps_main"] + budget["env_steps_exploiter"] == 24


def test_scripted_fraction_tags_worlds_and_keeps_budget(tmp_path):
    run = train(
        method="selfplay", seed=0, budget=24, n_worlds=4, video="none",
        results_dir=tmp_path, cfg=_cfg(), measure_exploitability=False,
        eval_episodes=4, scripted_fraction=0.5, command="test",
    )
    manifest = _manifest(run)
    assert manifest["budget"]["env_steps_total"] == 24
    assert manifest["hparams"]["scripted_worlds"] == 2
    episodes = [json.loads(line) for line in (run / "episodes.jsonl").read_text().splitlines()]
    tags = {ep.get("evader_scripted") for ep in episodes if ep["world"] < 2}
    assert {"idle", "flee"} <= tags          # scripted only while the pursuer learns
    assert not any(ep.get("evader_scripted") for ep in episodes if ep["world"] >= 2)
    metrics = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    assert any("scripted_win_rate" in row for row in metrics)
    assert all(np.isfinite(row["policy_loss"]) for row in metrics if "policy_loss" in row)


def test_league_records_exploiter_opponent_prob(tmp_path):
    league = train(
        method="league", seed=0, budget=24, n_worlds=4, video="none",
        results_dir=tmp_path, cfg=_cfg(), measure_exploitability=False,
        eval_episodes=4, exploiter_fraction=0.5, pursuer_share=0.4, exploiter_opponent_prob=0.0, command="test",
    )
    manifest = _manifest(league)
    assert manifest["hparams"]["exploiter_opponent_prob"] == 0.0
    metrics = [json.loads(line) for line in (league / "metrics.jsonl").read_text().splitlines()]
    assert not any(row.get("opponent_id") == "exploiter" for row in metrics)


def test_exploitability_writes_curve(tmp_path):
    run = train(
        method="selfplay", seed=0, budget=12, n_worlds=4, video="none",
        results_dir=tmp_path, cfg=_cfg(), measure_exploitability=True, fresh_budget=12,
        eval_episodes=4, exploit_episodes=8, exploit_checkpoints=3, command="test",
    )
    result = json.loads((run / "eval" / "000000002.json").read_text(encoding="utf-8"))
    assert result["kind"] == "exploitability"
    assert result["n_episodes"] == 8
    assert [p["exploiter_steps"] for p in result["curve"]] == [4, 8, 12]
    assert result["exploiter_win_rate"] == result["curve"][-1]["exploiter_win_rate"]
    assert result["steps_to_exploit"] in {None, 4, 8, 12}
    assert 0.0 <= result["exploiter_win_auc"] <= 1.0


def test_record_match_stores_the_learners_win_rate():
    from drague.algos.pfsp import CheckpointPool
    from drague.train import _record_match

    records = [{"pursuers_win": True}, {"pursuers_win": True}, {"pursuers_win": False}, {"pursuers_win": True}]
    pool_e, pool_p = CheckpointPool(4), CheckpointPool(4)
    e, p = pool_e.add("e", 0.5), pool_p.add("p", 0.5)
    _record_match((pool_e, e), records, pursuer_learned=True)   # pursuer learner won 0.75
    _record_match((pool_p, p), records, pursuer_learned=False)  # evader learner won 0.25
    assert e["win_rate"] > 0.5 > p["win_rate"]


def _main_learning_steps(run):
    manifest = _manifest(run)
    return manifest["steps_pursuer_learning"], manifest["steps_evader_learning"], manifest


def test_pursuer_learns_the_same_share_in_every_method(tmp_path):
    cfg = GameConfig(n_pursuers=2, episode_seconds=0.15)   # 3 policy steps per rollout
    shares = {}
    for method in ("selfplay", "pfsp", "league"):
        run = train(
            method=method, seed=0, budget=4 * 3 * 40, n_worlds=4, video="none",
            results_dir=tmp_path / method, cfg=cfg, measure_exploitability=False,
            eval_episodes=4, command="test",
        )
        p_steps, e_steps, manifest = _main_learning_steps(run)
        total = manifest["budget"]["env_steps_total"]
        shares[method] = p_steps / total
        if method == "league":
            assert abs(e_steps / total - 0.3) < 0.05
            assert manifest["pools"]["retired_exploiters"] == 4
            assert manifest["pools"]["evader"]["protected"] == 4
    assert all(abs(share - 0.5) < 0.05 for share in shares.values()), shares


def test_selfplay_both_updates_pursuer_every_rollout(tmp_path):
    run = train(
        method="selfplay", seed=0, budget=24, n_worlds=4, video="none",
        results_dir=tmp_path, cfg=_cfg(), measure_exploitability=False,
        eval_episodes=4, selfplay_both=True, command="test",
    )
    p_steps, e_steps, manifest = _main_learning_steps(run)
    assert p_steps == e_steps == manifest["budget"]["env_steps_total"]


def test_pfsp_pool_spans_the_run_without_duplicates(tmp_path):
    cfg = GameConfig(n_pursuers=2, episode_seconds=0.15)
    run = train(
        method="pfsp", seed=0, budget=4 * 3 * 80, n_worlds=4, video="none",
        results_dir=tmp_path, cfg=cfg, measure_exploitability=False,
        eval_episodes=4, pool_cap=8, command="test",
    )
    pools = _manifest(run)["pools"]
    for role in ("pursuer", "evader"):
        assert pools[role]["offers"] == 41          # initial network + one per update of that role
        assert pools[role]["snapshots"] <= 8
        assert pools[role]["stride"] > 1
