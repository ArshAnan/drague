"""Self-play, PFSP, and league training on TrackingEnv.

One call is one paper cell: one strategy, one team size, one env-step budget, one seed.
Every step is written through RunLog, and a top-down clip is rendered from the saved trajectory.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from flax import serialization

from drague.algos.mappo import (
    ENTROPY,
    EVADER_FLEE,
    EVADER_IDLE,
    EVADER_LEARNED,
    EPOCHS,
    LEARNING_RATE,
    MAX_GRAD_NORM,
    MINIBATCHES,
    collect_rollout,
    deterministic_role_actions,
    init_role,
    make_optimizer,
    update_evader,
    update_pursuer,
)
from drague.algos.pfsp import CheckpointPool
from drague.algos.policy import ActorCritic
from drague.config import GameConfig
from drague.env import OUTCOME_NAMES, TrackingEnv, finished_records
from drague.eval import play_matches
from drague.logbook import RunLog
from drague.rollout import SCRIPTED
from drague.video import render_episode

SMOKE_STEPS = 4096
PAPER_STEPS = 2_000_000
_INFO_KEYS = (
    "pursuers_win", "tracked_fraction", "outcome_code", "length_steps", "tracked_steps",
    "time_to_first_track_steps", "pursuer_oob", "pursuer_collision", "evader_oob",
    "return_tracking", "return_shaping", "return_crash", "return_terminal", "return_total",
    "mean_d_min_m", "final_d_min_m", "min_pursuer_separation_m",
    "pursuer_speed_saturated", "evader_speed_saturated",
)


def resolve_budget(budget, n_worlds: int | None) -> tuple[int, int]:
    if budget == "smoke":
        steps, worlds = SMOKE_STEPS, 8
    elif budget == "paper":
        steps, worlds = PAPER_STEPS, 32
    else:
        steps, worlds = int(budget), 8
    if n_worlds is not None:
        worlds = int(n_worlds)
    steps = steps - (steps % worlds)
    if steps < worlds:
        raise ValueError("budget is smaller than one batched step")
    return steps, worlds


def train(
    *,
    method: str,
    n_pursuers: int = 3,
    seed: int = 0,
    budget: int | str = "smoke",
    n_worlds: int | None = None,
    video: str = "first",
    backend: str = "point_mass",
    device: str = "cpu",
    results_dir: str | Path = "results",
    cfg: GameConfig | None = None,
    exploiter_fraction: float = 0.2,
    exploiter_opponent_prob: float = 0.25,
    measure_exploitability: bool | None = None,
    fresh_fraction: float = 0.1,
    fresh_budget: int | None = None,
    command: str | None = None,
    hidden: int = 64,
    eval_episodes: int = 256,
    exploit_episodes: int = 256,
    exploit_checkpoints: int = 16,
    pool_cap: int = 32,
    scripted_fraction: float = 0.0,
    pursuer_share: float = 0.5,
    selfplay_both: bool = False,
) -> Path:
    """`scripted_fraction` of the worlds play a scripted evader (half `idle`, half `flee`) whenever
    the pursuer is the learner, in every method. Those worlds count toward the env-step budget,
    feed only the pursuer update, and are left out of the headline metrics and PFSP win rates.

    Every method spends `pursuer_share` of the whole budget on rollouts where the main pursuer
    learns, so the pursuer gets the same amount of practice (and of scripted evaders) in every
    cell. The rest goes to the evader side: the main evader, plus the exploiter in league
    (`exploiter_fraction`), so league takes its exploiter budget from the main evader, not the
    pursuer. Self-play alternates which side learns; `selfplay_both=True` restores the old
    self-play where both sides learn from every rollout (pursuer_share is then 1).

    PFSP pools keep a snapshot after every update of that role, thinned to span the whole run
    (see CheckpointPool), and store the learner's win rate against each entry.

    In league, the main pursuer's opponent on its learning rollouts is the current exploiter with
    probability `exploiter_opponent_prob`, otherwise a PFSP draw from the evader pool. Each
    exploiter trains for a quarter of the exploiter budget, then retires into the evader pool
    (never thinned), so the main pursuer keeps facing past exploiters through PFSP. (Before
    2026-12-05 the probability was a hard-coded 0.5; before 2026-12-06 retired exploiters were
    discarded and league's main pursuer learned in 40% of rollouts instead of 50%.)

    Exploitability: a fresh evader trains against the frozen pursuer for `fresh_budget` env steps
    (default `fresh_fraction` of the budget) and is scored with mean actions over `exploit_episodes`
    episodes at `exploit_checkpoints` evenly spaced points of its training."""
    if method not in {"selfplay", "pfsp", "league"}:
        raise ValueError(f"unknown method {method!r}")
    if not 0.0 <= scripted_fraction < 1.0:
        raise ValueError("scripted_fraction must be in [0, 1)")
    if not 0.0 <= exploiter_opponent_prob <= 1.0:
        raise ValueError("exploiter_opponent_prob must be in [0, 1]")
    evader_share = 1.0 - pursuer_share - (exploiter_fraction if method == "league" else 0.0)
    if not 0.0 < pursuer_share < 1.0 or evader_share <= 0.0:
        raise ValueError("pursuer_share (+ exploiter_fraction in league) must leave the main evader a share")
    if video not in {"first", "all", "none"}:
        raise ValueError(f"unknown video mode {video!r}")
    if backend not in {"point_mass", "crazyflow"}:
        raise ValueError(f"unknown backend {backend!r}")
    budget_steps, n_worlds = resolve_budget(budget, n_worlds)
    cfg = cfg or GameConfig(n_pursuers=n_pursuers)
    if measure_exploitability is None:
        measure_exploitability = budget == "paper"
    fresh_steps = fresh_budget if fresh_budget is not None else max(
        n_worlds, int(round((PAPER_STEPS if budget == "paper" else budget_steps) * fresh_fraction)))
    fresh_steps -= fresh_steps % n_worlds

    env = TrackingEnv(cfg, backend=backend, n_worlds=n_worlds, device=device)
    net = ActorCritic(hidden=hidden)
    scripted_source, no_scripted = _evader_sources(n_worlds, scripted_fraction)
    optimizer = make_optimizer()
    key = jax.random.PRNGKey(seed)
    key, k_reset, k_p, k_e = jax.random.split(key, 4)
    state, obs = env.reset(k_reset)
    P = cfg.n_pursuers
    p_params, p_opt = init_role(k_p, net, obs["self"][:, :P], obs["others"][:, :P])
    e_params, e_opt = init_role(k_e, net, obs["self"][:, P:P + 1], obs["others"][:, P:P + 1])
    exploiter_params, exploiter_opt = e_params, e_opt

    exp_budget = int(round(budget_steps * exploiter_fraction)) if method == "league" else 0
    exp_budget -= exp_budget % n_worlds
    main_budget = budget_steps - exp_budget
    window = max(exp_budget // 4, n_worlds * cfg.max_steps) if exp_budget else n_worlds * cfg.max_steps

    pool_p, pool_e = CheckpointPool(pool_cap, tag="pursuer"), CheckpointPool(pool_cap, tag="evader")
    pool_p.offer(p_params)
    pool_e.offer(e_params)
    rng = np.random.default_rng(seed)
    main_steps = exp_steps = 0
    p_learn_steps = e_learn_steps = 0
    episode_id = 0
    last_reset = 0
    exploiter_pursuer_win = 0.5
    retired_exploiters = 0
    both_sides = method == "selfplay" and selfplay_both
    started = time.perf_counter()
    hparams = {
        "budget_env_steps": budget_steps,
        "learning_rate": LEARNING_RATE,
        "epochs": EPOCHS,
        "minibatches": MINIBATCHES,
        "entropy_coef": ENTROPY,
        "max_grad_norm": MAX_GRAD_NORM,
        "hidden": hidden,
        "log_std_min": net.log_std_min,
        "exploiter_fraction": exploiter_fraction if method == "league" else 0.0,
        "exploiter_opponent_prob": exploiter_opponent_prob if method == "league" else 0.0,
        "eval_episodes": eval_episodes,
        "exploit_episodes": exploit_episodes,
        "exploit_checkpoints": exploit_checkpoints,
        "pool_cap": pool_cap,
        "scripted_fraction": scripted_fraction,
        "scripted_worlds": int((np.asarray(scripted_source) != EVADER_LEARNED).sum()),
        "pursuer_share": 1.0 if both_sides else pursuer_share,
        "selfplay_both": both_sides,
        "exploiter_window": window if method == "league" else 0,
        "rollout_steps": cfg.max_steps,
    }

    with RunLog.open(
        results_dir,
        method=method,
        seed=seed,
        cfg=cfg,
        pursuer_policy="mappo",
        evader_policy="mappo",
        pursuer_label="main",
        evader_label="main",
        backend=backend,
        n_worlds=n_worlds,
        n_episodes=0,
        hparams=hparams,
        command=command,
    ) as log:
        while main_steps + exp_steps < budget_steps:
            phase = _phase(method, main_steps, exp_steps, main_budget, exp_budget)
            horizon = _horizon(phase, main_steps, exp_steps, main_budget, exp_budget,
                               budget_steps, n_worlds, cfg.max_steps)
            if horizon < 1 and method == "league":
                phase = "main" if phase == "exploiter" else "exploiter"
                horizon = _horizon(phase, main_steps, exp_steps, main_budget, exp_budget,
                                   budget_steps, n_worlds, cfg.max_steps)
            if horizon < 1:
                break
            opponent_id = "latest"
            learner = "main"
            update_p = update_e = False
            update_e_params, update_e_opt = e_params, e_opt
            sampled = None
            if phase == "exploiter":
                if exp_steps == last_reset:
                    key, k_init = jax.random.split(key)
                    obs_now = env.observe(state)
                    exploiter_params, exploiter_opt = init_role(
                        k_init, net, obs_now["self"][:, P:P + 1], obs_now["others"][:, P:P + 1])
                evader_used = exploiter_params
                pursuer_used = p_params
                update_e_params = exploiter_params
                update_e_opt = exploiter_opt
                update_e = True
                learner = "exploiter"
                opponent_id = "frozen_pursuer"
            elif both_sides:
                pursuer_used, evader_used = p_params, e_params
                update_p = update_e = True
                update_e_params, update_e_opt = e_params, e_opt
            else:
                # Main phase: the side behind its share of the budget learns this rollout.
                learn_pursuer = p_learn_steps * evader_share <= e_learn_steps * pursuer_share
                if learn_pursuer:
                    pursuer_used = p_params
                    update_p = True
                    if method == "selfplay":
                        evader_used = e_params
                    elif method == "league" and rng.random() < exploiter_opponent_prob:
                        evader_used = exploiter_params
                        opponent_id = "exploiter"
                    else:
                        entry = pool_e.sample(rng)
                        evader_used = entry["params"]
                        sampled = (pool_e, entry)
                        opponent_id = f"{entry['tag']}_{entry['id']}"
                else:
                    evader_used = e_params
                    update_e = True
                    update_e_params, update_e_opt = e_params, e_opt
                    if method == "selfplay":
                        pursuer_used = p_params
                    else:
                        entry = pool_p.sample(rng)
                        pursuer_used = entry["params"]
                        sampled = (pool_p, entry)
                        opponent_id = f"{entry['tag']}_{entry['id']}"

            source = scripted_source if update_p else no_scripted
            key, state, frames, p_boot, e_boot = collect_rollout(
                key, state, pursuer_used, evader_used, horizon, env, net, source)
            metrics = {}
            key, k_up_p, k_up_e = jax.random.split(key, 3)
            if update_p:
                p_params, p_opt, metrics = update_pursuer(
                    p_params, p_opt, optimizer, frames, p_boot, net, EPOCHS, key=k_up_p)
            if update_e:
                new_e, new_opt, e_metrics = update_evader(
                    update_e_params, update_e_opt, optimizer, frames, e_boot, net, EPOCHS, key=k_up_e)
                if learner == "exploiter":
                    exploiter_params, exploiter_opt = new_e, new_opt
                else:
                    e_params, e_opt = new_e, new_opt
                if not metrics:
                    metrics = e_metrics
            taken_before = main_steps + exp_steps
            taken = horizon * n_worlds
            records = _log_frames(log, frames, taken_before, learner, episode_id, source)
            episode_id += len(records)
            if learner == "exploiter":
                exp_steps += taken
                if records:
                    exploiter_pursuer_win = float(np.mean([r["pursuers_win"] for r in records]))
                if exp_steps - last_reset >= window:
                    # Retire this exploiter into the main pursuer's evader pool before the next reset.
                    pool_e.add(exploiter_params, exploiter_pursuer_win, protected=True, tag="exploiter")
                    retired_exploiters += 1
                    last_reset = exp_steps
            else:
                main_steps += taken
                if update_p:
                    p_learn_steps += taken
                if update_e:
                    e_learn_steps += taken
            _log_metrics(log, records, metrics, main_steps + exp_steps, episode_id, started, opponent_id)
            if learner == "main" and method != "selfplay":
                _record_match(sampled, records, pursuer_learned=update_p)
                if update_p:
                    pool_p.offer(p_params)
                if update_e:
                    pool_e.offer(e_params)

        log.manifest["steps_taken_main"] = main_steps
        log.manifest["steps_taken_exploiter"] = exp_steps
        log.manifest["steps_pursuer_learning"] = p_learn_steps
        log.manifest["steps_evader_learning"] = e_learn_steps
        if method != "selfplay":
            log.manifest["pools"] = {"pursuer": pool_p.describe(), "evader": pool_e.describe(),
                                     "retired_exploiters": retired_exploiters}
        ckpt = _save_checkpoints(log.run_dir, p_params, e_params, exploiter_params if method == "league" else None,
                                 hidden, cfg.n_pursuers, method, seed, backend)
        log.manifest["hparams"]["checkpoints"] = ckpt

        step_fn = jax.jit(env.step)
        key = _evaluate_held_out(
            env, key, net, p_params, log, step_fn, eval_episodes, video, cfg)
        _render_match(env, key, net, p_params, e_params, log, step_fn, "learned", video)
        if measure_exploitability and fresh_steps >= n_worlds:
            key, result = fresh_exploiter(
                env, key, net, p_params, optimizer, fresh_steps, exploit_episodes, exploit_checkpoints,
                step_fn=step_fn)
            log.log_eval(result, step=2)

    return log.run_dir


def _horizon(phase, main_steps, exp_steps, main_budget, exp_budget, budget_steps, n_worlds, max_steps):
    remaining_total = budget_steps - main_steps - exp_steps
    remaining_phase = (exp_budget - exp_steps) if phase == "exploiter" else (main_budget - main_steps)
    return min(max_steps, remaining_total // n_worlds, max(remaining_phase, 0) // n_worlds)


def _phase(method, main_steps, exp_steps, main_budget, exp_budget) -> str:
    if method != "league" or exp_budget <= 0:
        return "main"
    if main_steps == 0 and exp_steps == 0:
        return "main"
    if exp_steps >= exp_budget:
        return "main"
    if main_steps >= main_budget:
        return "exploiter"
    main_frac = main_steps / main_budget if main_budget else 1.0
    exp_frac = exp_steps / exp_budget
    return "exploiter" if exp_frac <= main_frac else "main"


_SCRIPTED_NAMES = {EVADER_IDLE: "idle", EVADER_FLEE: "flee"}


def _evader_sources(n_worlds: int, fraction: float):
    """Per-world evader source with `fraction` of worlds scripted (alternating idle, flee), and
    an all-learned array for rollouts where the pursuer is not learning."""
    n_scripted = int(round(n_worlds * fraction))
    if fraction > 0.0 and n_scripted == 0:
        n_scripted = 1
    source = np.full(n_worlds, EVADER_LEARNED, dtype=np.int32)
    source[:n_scripted] = np.where(np.arange(n_scripted) % 2 == 0, EVADER_IDLE, EVADER_FLEE)
    return jnp.asarray(source), jnp.zeros(n_worlds, dtype=jnp.int32)


def _log_frames(log: RunLog, frames, steps_before: int, learner: str, episode_id: int,
                source=None) -> list[dict]:
    subset = {key: frames[key] for key in _INFO_KEYS}
    records = finished_records(subset, frames["dones"], steps_before=steps_before)
    source = None if source is None else np.asarray(source)
    for record in records:
        record["episode_id"] = episode_id
        record["learner"] = learner
        if source is not None and source[record["world"]] != EVADER_LEARNED:
            record["evader_scripted"] = _SCRIPTED_NAMES[int(source[record["world"]])]
        log.log_episode(record)
        episode_id += 1
    return records


def _log_metrics(log, records, metrics, env_steps, episode_id, started, opponent_id):
    learned = [record for record in records if not record.get("evader_scripted")]
    cited = [record for record in learned if record.get("learner") != "exploiter"] or learned or records
    wall = time.perf_counter() - started
    row = log.metrics_record(cited, env_steps=env_steps, episodes_so_far=episode_id, wall_s=wall)
    for key in ("policy_loss", "value_loss", "entropy"):
        if key in metrics:
            row[key] = float(metrics[key])
    row["opponent_id"] = opponent_id
    vs_scripted = [record for record in records if record.get("evader_scripted")]
    if vs_scripted:
        row["scripted_win_rate"] = float(np.mean([r["pursuers_win"] for r in vs_scripted]))
        row["scripted_tracked_fraction"] = float(np.mean([r["tracked_fraction"] for r in vs_scripted]))
    log.log_metrics(row)


def _record_match(sampled, records, pursuer_learned: bool):
    """Fold the learner's win rate in this rollout into the checkpoint that was played.

    Every episode has one winner, so the evader's win rate is 1 - the pursuers'. (Before
    2026-12-06 the pursuers' rate was stored for both sides, so the evader's PFSP favored
    pursuers it already beat.)"""
    if sampled is None or sampled[1] is None or not records:
        return
    pool, entry = sampled
    records = [record for record in records if not record.get("evader_scripted")]
    if not records:
        return
    pursuer_win = float(np.mean([1.0 if record["pursuers_win"] else 0.0 for record in records]))
    pool.update_win(entry["id"], pursuer_win if pursuer_learned else 1.0 - pursuer_win)


def _save_checkpoints(run_dir, p_params, e_params, exploiter_params, hidden, n_pursuers, method, seed,
                      backend="point_mass"):
    folder = Path(run_dir) / "checkpoints"
    folder.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, params in (("pursuer", p_params), ("evader", e_params), ("exploiter", exploiter_params)):
        if params is None:
            continue
        path = folder / f"{name}.msgpack"
        path.write_bytes(serialization.to_bytes(params))
        paths[name] = str(path)
    meta = {"hidden": hidden, "n_pursuers": n_pursuers, "method": method, "seed": seed, "backend": backend}
    (folder / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return paths


def _learned_actions(env, net, pursuer_params, evader_params):
    P = env.cfg.n_pursuers

    def act(key, state):
        del key
        obs = env.observe(state)
        pursuer = deterministic_role_actions(
            pursuer_params, net, obs["self"][:, :P], obs["others"][:, :P])
        evader = deterministic_role_actions(
            evader_params, net, obs["self"][:, P:P + 1], obs["others"][:, P:P + 1])
        return jnp.concatenate([pursuer, evader], axis=1)

    return act


def _scripted_actions(name: str, cfg: GameConfig):
    fn = SCRIPTED[name][1]

    def act(key, state):
        del key
        return fn(state["pos"], state["vel"], state["alive"], cfg, jnp)

    return act


def _mix(env, pursuer_act, evader_act):
    P = env.cfg.n_pursuers

    def act(key, state):
        k1, k2 = jax.random.split(key)
        pursuer = pursuer_act(k1, state)
        evader = evader_act(k2, state)
        return pursuer.at[:, P:].set(evader[:, P:])

    return act


def _evaluate_held_out(env, key, net, p_params, log, step_fn, n_episodes, video, cfg):
    pursuer = _learned_actions(env, net, p_params, p_params)
    for name in ("idle", "flee"):
        act = _mix(env, pursuer, _scripted_actions(name, cfg))
        result = play_matches(env, key, act, n_episodes, cfg.max_steps, step_fn=step_fn)
        key, _ = jax.random.split(key)
        log.log_eval({
            "step": log.manifest.get("steps_taken_main", 0) + log.manifest.get("steps_taken_exploiter", 0),
            "kind": "held_out",
            "opponent": name,
            **result,
        }, step=0 if name == "idle" else 1)
        if video != "none":
            _render_match(env, key, net, p_params, None, log, step_fn, name, video,
                          evader_act=_scripted_actions(name, cfg))
            key, _ = jax.random.split(key)
    return key


def _render_match(env, key, net, p_params, e_params, log, step_fn, opponent, video, evader_act=None):
    if video == "none":
        return
    pursuer = _learned_actions(env, net, p_params, p_params if e_params is None else e_params)
    if evader_act is None:
        act = pursuer
    else:
        act = _mix(env, pursuer, evader_act)
    key, k_reset = jax.random.split(key)
    state, _ = env.reset(k_reset)
    initial = {name: np.asarray(state[name]) for name in ("pos", "vel", "alive")}
    horizon = env.cfg.max_steps
    stored = {name: [] for name in (
        "pos", "vel", "alive", "actions", "tracked", "crashed_oob", "crashed_collision",
        "dones", "outcome_code")}
    for _ in range(horizon):
        key, k_act, k_step = jax.random.split(key, 3)
        actions = act(k_act, state)
        state, _, _, dones, info = step_fn(k_step, state, actions)
        stored["actions"].append(np.asarray(actions))
        stored["dones"].append(np.asarray(dones))
        for name in ("pos", "vel", "alive", "tracked", "crashed_oob", "crashed_collision", "outcome_code"):
            stored[name].append(np.asarray(info[name]))
    frames = {name: np.stack(values, axis=0) for name, values in stored.items()}
    arrays, meta = _pack(initial, frames, horizon)
    step = {"learned": 0, "idle": 1, "flee": 2}.get(opponent, 3)
    log.log_trajectory(arrays, meta, step=step)
    indices = range(arrays["pos"].shape[0]) if video == "all" else (0,)
    for index in indices:
        out = log.run_dir / "videos" / f"ep{meta['episode_ids'][index]}_vs_{opponent}.mp4"
        written = render_episode(
            pos=arrays["pos"][index],
            alive=arrays["alive"][index],
            tracked=arrays["tracked"][index],
            crashed_oob=arrays["crashed_oob"][index],
            crashed_collision=arrays["crashed_collision"][index],
            length=int(arrays["length_frames"][index]),
            cfg=env.cfg,
            out_path=out,
            run_id=log.run_id,
            pursuer_policy=log.manifest["pursuer_policy"],
            evader_policy=opponent,
            outcome=meta["outcomes"][index],
        )
        log.note_video(written)


def _pack(initial, frames, max_steps: int):
    t_steps, n_worlds, n_drones, _ = frames["pos"].shape
    pad = max_steps + 1
    length = np.full(n_worlds, t_steps + 1, dtype=np.int32)
    outcomes = []
    wins = []
    for world in range(n_worlds):
        hits = np.flatnonzero(frames["dones"][:, world])
        end = int(hits[0]) if len(hits) else t_steps - 1
        length[world] = min(pad, end + 2)
        code = int(frames["outcome_code"][end, world])
        outcomes.append(OUTCOME_NAMES.get(code, "timeout_loss"))
        wins.append(code in (1, 3))
    pos = np.zeros((n_worlds, pad, n_drones, 3), np.float32)
    vel = np.zeros_like(pos)
    alive = np.ones((n_worlds, pad, n_drones), dtype=bool)
    action = np.zeros_like(pos)
    tracked = np.zeros((n_worlds, pad), dtype=bool)
    oob = np.zeros((n_worlds, pad, n_drones), dtype=bool)
    col = np.zeros_like(oob)
    pos[:, 0] = initial["pos"]
    vel[:, 0] = initial["vel"]
    alive[:, 0] = initial["alive"]
    limit = min(t_steps, pad - 1)
    pos[:, 1:limit + 1] = np.moveaxis(frames["pos"][:limit], 0, 1)
    vel[:, 1:limit + 1] = np.moveaxis(frames["vel"][:limit], 0, 1)
    alive[:, 1:limit + 1] = np.moveaxis(frames["alive"][:limit], 0, 1)
    action[:, :limit] = np.moveaxis(frames["actions"][:limit], 0, 1)
    tracked[:, 1:limit + 1] = np.moveaxis(frames["tracked"][:limit], 0, 1)
    oob[:, 1:limit + 1] = np.moveaxis(frames["crashed_oob"][:limit], 0, 1)
    col[:, 1:limit + 1] = np.moveaxis(frames["crashed_collision"][:limit], 0, 1)
    for world in range(n_worlds):
        last = int(length[world])
        if last < pad:
            pos[world, last:] = pos[world, last - 1]
            vel[world, last:] = vel[world, last - 1]
            alive[world, last:] = alive[world, last - 1]
            tracked[world, last:] = tracked[world, last - 1]
    arrays = {
        "pos": pos, "vel": vel, "alive": alive, "action": action, "tracked": tracked,
        "crashed_oob": oob, "crashed_collision": col, "length_frames": length,
    }
    meta = {
        "step": 0,
        "episode_ids": list(range(n_worlds)),
        "worlds": list(range(n_worlds)),
        "outcomes": outcomes,
        "pursuers_win": wins,
        "length_frames": length.tolist(),
        "length_steps": (length - 1).tolist(),
    }
    return arrays, meta


def fresh_exploiter(env, key, net, p_params, optimizer, budget: int, n_episodes: int = 256,
                    n_checkpoints: int = 16, step_fn=None):
    """Train a fresh evader against the frozen pursuer `p_params` for `budget` env steps.

    The exploiter is scored with mean actions over `n_episodes` episodes at `n_checkpoints` evenly
    spaced points of its training (the last one at the full budget). Returns `(key, result)`;
    `result` has the final scores at the top level, the whole `curve`, `steps_to_exploit`: the
    first checkpoint where the exploiter wins at least half its games (None if it never does), and
    `exploiter_win_auc`: the exploiter's mean win rate over the checkpoints (0 = never beats the team,
    1 = beats it from the first checkpoint). The final win rate saturates at ~1 for every team at a
    2M-step exploiter budget (EXPERIMENTS.md, 2026-12-05); the curve and the AUC still separate them.
    """
    step_fn = step_fn or jax.jit(env.step)
    P = env.cfg.n_pursuers
    W = env.n_worlds
    key, k_init = jax.random.split(key)
    obs = env.observe(env.reset(jax.random.PRNGKey(0))[0])
    params, opt_state = init_role(k_init, net, obs["self"][:, P:P + 1], obs["others"][:, P:P + 1])
    key, k_reset = jax.random.split(key)
    state, _ = env.reset(k_reset)

    @jax.jit
    def joint_actions(evader_params, state):
        obs_now = env.observe(state)
        evader = deterministic_role_actions(
            evader_params, net, obs_now["self"][:, P:P + 1], obs_now["others"][:, P:P + 1])
        pursuer = deterministic_role_actions(
            p_params, net, obs_now["self"][:, :P], obs_now["others"][:, :P])
        return jnp.concatenate([pursuer, evader], axis=1)

    def score(key, evader_params, taken):
        key, k_eval = jax.random.split(key)
        result = play_matches(env, k_eval, lambda _k, s: joint_actions(evader_params, s),
                              n_episodes, env.cfg.max_steps, step_fn=step_fn)
        return key, {"exploiter_steps": taken, **result}

    n_checkpoints = max(1, int(n_checkpoints))
    marks = sorted({max(W, (budget * (i + 1) // n_checkpoints) // W * W) for i in range(n_checkpoints)})
    curve = []
    taken = 0
    for mark in marks:
        horizon = min(env.cfg.max_steps, (mark - taken) // W)
        while horizon >= 1:
            key, state, frames, _, e_boot = collect_rollout(key, state, p_params, params, horizon, env, net)
            key, k_up = jax.random.split(key)
            params, opt_state, _ = update_evader(params, opt_state, optimizer, frames, e_boot, net, EPOCHS, key=k_up)
            taken += horizon * W
            horizon = min(env.cfg.max_steps, (mark - taken) // W)
        key, point = score(key, params, taken)
        curve.append(point)

    final = curve[-1]
    steps_to_exploit = next(
        (point["exploiter_steps"] for point in curve if point["pursuer_win_rate"] <= 0.5), None)
    result = {
        "step": taken,
        "kind": "exploitability",
        "opponent": "fresh_exploiter",
        "exploiter_budget": budget,
        **{k: v for k, v in final.items() if k != "exploiter_steps"},
        "exploiter_win_rate": 1.0 - final["pursuer_win_rate"],
        "steps_to_exploit": steps_to_exploit,
        "exploiter_win_auc": float(np.mean([1.0 - point["pursuer_win_rate"] for point in curve])),
        "curve": [
            {"exploiter_steps": point["exploiter_steps"],
             "exploiter_win_rate": 1.0 - point["pursuer_win_rate"],
             "tracked_fraction": point["tracked_fraction"],
             "outcome_counts": point["outcome_counts"]}
            for point in curve
        ],
    }
    return key, result
