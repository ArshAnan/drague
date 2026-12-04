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
from drague.logbook import RunLog, note_experiment
from drague.rollout import SCRIPTED
from drague.video import render_episode

SMOKE_STEPS = 4096
PAPER_STEPS = 2_000_000
METHODS = ("selfplay", "pfsp", "league")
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
    run_id: str | None = None,
    cfg: GameConfig | None = None,
    exploiter_fraction: float = 0.2,
    measure_exploitability: bool | None = None,
    fresh_fraction: float = 0.1,
    fresh_budget: int | None = None,
    command: str | None = None,
    hidden: int = 64,
    eval_episodes: int = 16,
    pool_cap: int = 32,
    scripted_fraction: float = 0.25,
) -> Path:
    """`scripted_fraction` of the total env-step budget is pursuer-only practice against a scripted
    evader (half `idle`, half `flee`), in every method. Those steps feed only the pursuer update
    and stay out of the headline metrics and PFSP win rates. The rest of the budget is the method:
    self-play, PFSP, or league, with the league exploiter taking `exploiter_fraction` of that rest."""
    if method not in {"selfplay", "pfsp", "league"}:
        raise ValueError(f"unknown method {method!r}")
    if not 0.0 <= scripted_fraction < 1.0:
        raise ValueError("scripted_fraction must be in [0, 1)")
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
    scripted_source, no_scripted = _evader_sources(n_worlds, 1.0)
    optimizer = make_optimizer()
    key = jax.random.PRNGKey(seed)
    key, k_reset, k_p, k_e = jax.random.split(key, 4)
    state, obs = env.reset(k_reset)
    P = cfg.n_pursuers
    p_params, p_opt = init_role(k_p, net, obs["self"][:, :P], obs["others"][:, :P])
    e_params, e_opt = init_role(k_e, net, obs["self"][:, P:P + 1], obs["others"][:, P:P + 1])
    exploiter_params, exploiter_opt = e_params, e_opt

    scripted_budget = _align(int(round(budget_steps * scripted_fraction)), n_worlds)
    method_budget = budget_steps - scripted_budget
    exp_share = exploiter_fraction if method == "league" else 0.0
    exp_budget = _align(int(round(method_budget * exp_share)), n_worlds)
    main_budget = method_budget - exp_budget
    window = max(exp_budget // 4, n_worlds * cfg.max_steps) if exp_budget else n_worlds * cfg.max_steps

    pool_p, pool_e = CheckpointPool(pool_cap), CheckpointPool(pool_cap)
    pool_p.add(p_params, 0.5)
    pool_e.add(e_params, 0.5)
    rng = np.random.default_rng(seed)
    scripted_steps = main_steps = exp_steps = 0
    episode_id = 0
    last_reset = 0
    last_save = 0
    mid_saved = False
    save_every = n_worlds * cfg.max_steps
    started = time.perf_counter()
    ckpt_meta = _checkpoint_meta(
        hidden, net.log_std_min, cfg.n_pursuers, cfg.evader_max_speed, method, seed, backend)
    hparams = {
        "budget_env_steps": budget_steps,
        "learning_rate": LEARNING_RATE,
        "epochs": EPOCHS,
        "minibatches": MINIBATCHES,
        "entropy_coef": ENTROPY,
        "max_grad_norm": MAX_GRAD_NORM,
        "hidden": hidden,
        "log_std_min": net.log_std_min,
        "exploiter_fraction": exp_share,
        "pool_cap": pool_cap,
        "scripted_fraction": scripted_fraction,
        "scripted_budget": scripted_budget,
        "main_budget": main_budget,
        "exploiter_budget": exp_budget,
        "save_every": save_every,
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
        run_id=run_id,
    ) as log:
        while scripted_steps + main_steps + exp_steps < budget_steps:
            phase = _phase(scripted_steps, main_steps, exp_steps, scripted_budget, main_budget, exp_budget)
            if phase is None:
                break
            horizon = _horizon(
                phase, scripted_steps, main_steps, exp_steps, scripted_budget, main_budget, exp_budget,
                budget_steps, n_worlds, cfg.max_steps)
            if horizon < 1:
                break
            opponent_id = "latest"
            learner = "main"
            update_p = update_e = False
            update_e_params, update_e_opt = e_params, e_opt
            sampled = None
            source = no_scripted
            if phase == "scripted":
                pursuer_used, evader_used = p_params, e_params
                update_p = True
                opponent_id = "scripted"
                source = scripted_source
            elif phase == "exploiter":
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
            elif method == "selfplay":
                pursuer_used, evader_used = p_params, e_params
                update_p = update_e = True
                update_e_params, update_e_opt = e_params, e_opt
            elif method == "pfsp":
                learn_pursuer = ((main_steps // (horizon * n_worlds)) % 2) == 0
                if learn_pursuer:
                    entry = pool_e.sample(rng)
                    evader_used = entry["params"] if entry is not None else e_params
                    pursuer_used = p_params
                    update_p = True
                    sampled = (pool_e, entry)
                    opponent_id = f"evader_{entry['id']}" if entry is not None else "latest"
                else:
                    entry = pool_p.sample(rng)
                    pursuer_used = entry["params"] if entry is not None else p_params
                    evader_used = e_params
                    update_e = True
                    update_e_params, update_e_opt = e_params, e_opt
                    sampled = (pool_p, entry)
                    opponent_id = f"pursuer_{entry['id']}" if entry is not None else "latest"
            else:
                # League main: alternate the pursuer (vs PFSP or the exploiter) and the main evader.
                learn_pursuer = ((main_steps // max(horizon * n_worlds, 1)) % 2) == 0
                if learn_pursuer:
                    if rng.random() < 0.5:
                        evader_used = exploiter_params
                        opponent_id = "exploiter"
                    else:
                        entry = pool_e.sample(rng)
                        evader_used = entry["params"] if entry is not None else e_params
                        sampled = (pool_e, entry)
                        opponent_id = f"evader_{entry['id']}" if entry is not None else "latest"
                    pursuer_used = p_params
                    update_p = True
                else:
                    entry = pool_p.sample(rng)
                    pursuer_used = entry["params"] if entry is not None else p_params
                    evader_used = e_params
                    update_e = True
                    update_e_params, update_e_opt = e_params, e_opt
                    sampled = (pool_p, entry)
                    opponent_id = f"pursuer_{entry['id']}" if entry is not None else "latest"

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
            taken_before = scripted_steps + main_steps + exp_steps
            taken = horizon * n_worlds
            if phase == "scripted":
                scripted_steps += taken
            elif phase == "exploiter":
                exp_steps += taken
                if exp_steps - last_reset >= window:
                    last_reset = exp_steps
            else:
                main_steps += taken
            records = _log_frames(log, frames, taken_before, learner, episode_id, source)
            episode_id += len(records)
            total_steps = scripted_steps + main_steps + exp_steps
            _log_metrics(log, records, metrics, total_steps, episode_id, started, opponent_id)
            if phase == "main" and method != "selfplay":
                _record_match(sampled, records)
                if main_steps - last_save >= save_every:
                    pool_p.add(p_params, 0.5)
                    pool_e.add(e_params, 0.5)
                    last_save = main_steps
            if not mid_saved and total_steps >= budget_steps / 2:
                _save_checkpoints(
                    log.run_dir, {"pursuer": p_params, "evader": e_params},
                    {**ckpt_meta, "snapshot": "mid"}, subdir="checkpoints/mid")
                mid_saved = True
            log.manifest["steps_taken_scripted"] = scripted_steps
            log.manifest["steps_taken_main"] = main_steps
            log.manifest["steps_taken_exploiter"] = exp_steps

        log.manifest["steps_taken_scripted"] = scripted_steps
        log.manifest["steps_taken_main"] = main_steps
        log.manifest["steps_taken_exploiter"] = exp_steps
        roles = {"pursuer": p_params, "evader": e_params}
        if method == "league":
            roles["exploiter"] = exploiter_params
        ckpt = _save_checkpoints(log.run_dir, roles, ckpt_meta)
        log.manifest["hparams"]["checkpoints"] = ckpt

        step_fn = jax.jit(env.step)
        key = _evaluate_held_out(
            env, key, net, p_params, log, step_fn, eval_episodes, video, cfg)
        _render_match(env, key, net, p_params, e_params, log, step_fn, "learned", video)
        if measure_exploitability and fresh_steps >= n_worlds:
            key, fresh_params = _fresh_exploiter(
                env, key, net, p_params, optimizer, fresh_steps, log, step_fn, eval_episodes, hidden)
            fresh_paths = _save_checkpoints(
                log.run_dir, {"fresh_exploiter": fresh_params}, ckpt_meta)
            ckpt.update(fresh_paths)
            log.manifest["hparams"]["checkpoints"] = ckpt

    return log.run_dir


def train_experiment(experiment: str | Path, methods: tuple[str, ...] = METHODS, **kwargs) -> list[Path]:
    """Train each method into `<experiment>/<method>/` and record `experiment.json`."""
    experiment = Path(experiment)
    for method in methods:
        if method not in METHODS:
            raise ValueError(f"unknown method {method!r}")
    kwargs.pop("method", None)
    kwargs.pop("results_dir", None)
    kwargs.pop("run_id", None)
    cfg = kwargs.get("cfg") or GameConfig(n_pursuers=kwargs.get("n_pursuers", 3))
    kwargs["cfg"] = cfg
    budget = kwargs.get("budget", "smoke")
    seed = kwargs.get("seed", 0)
    backend = kwargs.get("backend", "point_mass")
    runs = []
    for method in methods:
        dest = experiment / method
        if dest.exists():
            raise FileExistsError(f"{dest} already exists")
        note_experiment(
            experiment, method=method, n_pursuers=cfg.n_pursuers, seed=seed,
            evader_max_speed=cfg.evader_max_speed, backend=backend, budget=budget)
        runs.append(train(method=method, results_dir=experiment, run_id=method, **kwargs))
    return runs


def _align(steps: int, n_worlds: int) -> int:
    """Round an env-step budget down to a whole number of batched steps."""
    return int(steps) - (int(steps) % n_worlds)


def _horizon(phase, scripted_steps, main_steps, exp_steps, scripted_budget, main_budget, exp_budget,
             budget_steps, n_worlds, max_steps):
    taken = scripted_steps + main_steps + exp_steps
    remaining_total = budget_steps - taken
    remaining_phase = {
        "scripted": scripted_budget - scripted_steps,
        "main": main_budget - main_steps,
        "exploiter": exp_budget - exp_steps,
    }[phase]
    return min(max_steps, remaining_total // n_worlds, max(remaining_phase, 0) // n_worlds)


def _phase(scripted_steps, main_steps, exp_steps, scripted_budget, main_budget, exp_budget) -> str | None:
    """The bucket furthest behind its target. Ties prefer main, then scripted, then the exploiter."""
    options = []
    if scripted_budget > 0 and scripted_steps < scripted_budget:
        options.append((scripted_steps / scripted_budget, 1, "scripted"))
    if main_budget > 0 and main_steps < main_budget:
        options.append((main_steps / main_budget, 0, "main"))
    if exp_budget > 0 and exp_steps < exp_budget:
        options.append((exp_steps / exp_budget, 2, "exploiter"))
    if not options:
        return None
    options.sort()
    return options[0][2]


_SCRIPTED_NAMES = {EVADER_IDLE: "idle", EVADER_FLEE: "flee"}


def _evader_sources(n_worlds: int, fraction: float):
    """Per-world evader source. `fraction` of the worlds alternate `idle` and `flee`; the rest
    play the learned evader. The second return is an all-learned source for method rollouts."""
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
    cited = [record for record in learned if record.get("learner") != "exploiter"] or learned
    wall = time.perf_counter() - started
    if cited:
        row = log.metrics_record(cited, env_steps=env_steps, episodes_so_far=episode_id, wall_s=wall)
    else:
        row = {
            "env_steps": env_steps,
            "episodes": episode_id,
            "interval_episodes": 0,
            "wall_s": round(wall, 3),
            "env_steps_per_s": round(env_steps / wall, 3) if wall > 0 else 0.0,
        }
    for key in ("policy_loss", "value_loss", "entropy"):
        if key in metrics:
            row[key] = float(metrics[key])
    row["opponent_id"] = opponent_id
    vs_scripted = [record for record in records if record.get("evader_scripted")]
    if vs_scripted:
        row["scripted_win_rate"] = float(np.mean([r["pursuers_win"] for r in vs_scripted]))
        row["scripted_tracked_fraction"] = float(np.mean([r["tracked_fraction"] for r in vs_scripted]))
    log.log_metrics(row)


def _record_match(sampled, records):
    """Fold this rollout's pursuer win rate into the checkpoint that was played."""
    if sampled is None or sampled[1] is None or not records:
        return
    pool, entry = sampled
    records = [record for record in records if not record.get("evader_scripted")]
    if not records:
        return
    wins = [1.0 if record["pursuers_win"] else 0.0 for record in records]
    pool.update_win(entry["id"], float(np.mean(wins)))


def _checkpoint_meta(hidden, log_std_min, n_pursuers, evader_max_speed, method, seed, backend,
                     snapshot="final"):
    return {
        "hidden": int(hidden),
        "log_std_min": float(log_std_min),
        "n_pursuers": int(n_pursuers),
        "evader_max_speed": float(evader_max_speed),
        "method": method,
        "seed": int(seed),
        "backend": backend,
        "snapshot": snapshot,
    }


def _save_checkpoints(run_dir, roles: dict, meta: dict, subdir: str = "checkpoints"):
    folder = Path(run_dir) / subdir
    folder.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, params in roles.items():
        if params is None:
            continue
        path = folder / f"{name}.msgpack"
        path.write_bytes(serialization.to_bytes(params))
        paths[name] = str(path)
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
            "step": (log.manifest.get("steps_taken_scripted", 0)
                     + log.manifest.get("steps_taken_main", 0)
                     + log.manifest.get("steps_taken_exploiter", 0)),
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


def _fresh_exploiter(env, key, net, p_params, optimizer, budget, log, step_fn, eval_episodes, hidden):
    del hidden
    P = env.cfg.n_pursuers
    key, k_init = jax.random.split(key)
    obs = env.observe(env.reset(jax.random.PRNGKey(0))[0])
    params, opt_state = init_role(k_init, net, obs["self"][:, P:P + 1], obs["others"][:, P:P + 1])
    key, k_reset = jax.random.split(key)
    state, _ = env.reset(k_reset)
    taken = 0
    horizon = min(env.cfg.max_steps, budget // env.n_worlds)
    while taken + horizon * env.n_worlds <= budget and horizon >= 1:
        key, state, frames, _, e_boot = collect_rollout(
            key, state, p_params, params, horizon, env, net)
        key, k_up = jax.random.split(key)
        params, opt_state, _ = update_evader(params, opt_state, optimizer, frames, e_boot, net, EPOCHS, key=k_up)
        taken += horizon * env.n_worlds
        horizon = min(env.cfg.max_steps, (budget - taken) // env.n_worlds)

    def exploiter_act(key, state):
        del key
        obs_now = env.observe(state)
        evader = deterministic_role_actions(
            params, net, obs_now["self"][:, P:P + 1], obs_now["others"][:, P:P + 1])
        pursuer = deterministic_role_actions(
            p_params, net, obs_now["self"][:, :P], obs_now["others"][:, :P])
        return jnp.concatenate([pursuer, evader], axis=1)

    result = play_matches(env, key, exploiter_act, eval_episodes, env.cfg.max_steps, step_fn=step_fn)
    log.log_eval({
        "step": taken,
        "kind": "exploitability",
        "opponent": "fresh_exploiter",
        "exploiter_budget": budget,
        **result,
    }, step=2)
    return key, params
