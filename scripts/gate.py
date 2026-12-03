"""Exploration gate: train only the pursuers against an evader that never moves.

Self-play is not worth running until every seed reaches and holds a high win rate here
(EXPERIMENTS.md, 2026-11-12). One call trains one seed and writes a JSON curve.

    uv run python scripts/gate.py --seed 0 --tag floor-1                 # current defaults
    uv run python scripts/gate.py --seed 0 --log-std-min -5 --tag baseline  # no floor
    uv run python scripts/gate.py --seed 0 --backend crazyflow --tag cf      # Crazyflie physics

Pass criterion (per seed): mean stochastic win rate over the last `--hold-steps` env steps is
at least 0.9. A deterministic (mean-action) evaluation at the end is reported alongside.
"""

from __future__ import annotations

import argparse
import json
import socket
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from drague.algos.mappo import (
    collect_rollout, deterministic_role_actions, init_role, make_optimizer, update_pursuer)
from drague.algos.policy import ActorCritic
from drague.config import GameConfig
from drague.env import TrackingEnv


class FrozenEvaderEnv(TrackingEnv):
    """TrackingEnv whose evader action is always zero, so the evader never moves."""

    def step(self, key, state, actions):
        actions = actions.at[:, self.cfg.evader_idx].set(0.0)
        return super().step(key, state, actions)


def _summarize(frames) -> dict:
    dones = np.asarray(frames["dones"])
    n = int(dones.sum())
    if n == 0:
        return {"episodes": 0}
    pick = lambda k: np.asarray(frames[k])[dones]
    return {
        "episodes": n,
        "win": float(pick("pursuers_win").mean()),
        "tracked": float(pick("tracked_fraction").mean()),
        "collisions": float(pick("pursuer_collision").mean()),
        "oob": float(pick("pursuer_oob").mean()),
        "mean_d_min": float(pick("mean_d_min_m").mean()),
    }


def evaluate(env, net, params, key, episodes: int) -> dict:
    """Mean-action pursuers vs the motionless evader, `episodes` full episodes."""
    P = env.cfg.n_pursuers
    W = env.n_worlds
    rounds = max(1, -(-episodes // W))

    @jax.jit
    def run(key):
        key, k0 = jax.random.split(key)
        state, _ = env.reset(k0)

        def body(carry, _):
            key, state = carry
            key, k = jax.random.split(key)
            obs = env.observe(state)
            act = deterministic_role_actions(
                params, net, obs["self"][:, :P], obs["others"][:, :P])
            actions = jnp.concatenate([act, jnp.zeros((W, 1, 3))], axis=1)
            state, _, _, done, info = env.step(k, state, actions)
            return (key, state), (done, info["pursuers_win"], info["tracked_fraction"],
                                  info["pursuer_collision"])

        # Each world finishes its first episode by max_steps; count only that one.
        _, out = jax.lax.scan(body, (key, state), None, env.cfg.max_steps)
        return out

    wins, tracked, cols = [], [], []
    for _ in range(rounds):
        key, k = jax.random.split(key)
        done, win, trk, col = (np.asarray(x) for x in run(k))
        first = done.argmax(axis=0)  # every world is done at least once by max_steps
        idx = (first, np.arange(W))
        wins.append(win[idx]); tracked.append(trk[idx]); cols.append(col[idx])
    wins, tracked, cols = (np.concatenate(x)[:episodes] for x in (wins, tracked, cols))
    return {"episodes": int(wins.size), "win": float(wins.mean()),
            "tracked": float(tracked.mean()), "collisions": float(cols.mean())}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-pursuers", type=int, default=3)
    ap.add_argument("--steps", type=int, default=30_000_000)
    ap.add_argument("--worlds", type=int, default=128)
    ap.add_argument("--entropy", type=float, default=0.0, help="entropy bonus coefficient")
    ap.add_argument("--log-std-min", type=float, default=ActorCritic.log_std_min,
                    help="floor on log std (-5 = none; default is the network's)")
    ap.add_argument("--hold-steps", type=int, default=5_000_000)
    ap.add_argument("--eval-episodes", type=int, default=256)
    ap.add_argument("--tag", default="baseline")
    ap.add_argument("--backend", default="point_mass", choices=["point_mass", "crazyflow"])
    ap.add_argument("--device", default="cpu", choices=["cpu", "gpu"])
    ap.add_argument("--out", default="results/gate")
    args = ap.parse_args()

    cfg = GameConfig(n_pursuers=args.n_pursuers)
    env = FrozenEvaderEnv(cfg, backend=args.backend, n_worlds=args.worlds, device=args.device)
    net = ActorCritic(hidden=64, log_std_min=args.log_std_min)
    optimizer = make_optimizer()
    P = cfg.n_pursuers
    key = jax.random.PRNGKey(args.seed)
    key, k_reset, k_p, k_e = jax.random.split(key, 4)
    state, obs = env.reset(k_reset)
    p_params, p_opt = init_role(k_p, net, obs["self"][:, :P], obs["others"][:, :P])
    e_params, _ = init_role(k_e, net, obs["self"][:, P:], obs["others"][:, P:])  # actions zeroed

    horizon = cfg.max_steps
    per_iter = horizon * args.worlds
    curve = []
    steps = 0
    started = time.perf_counter()
    next_print = 0
    while steps + per_iter <= args.steps:
        key, state, frames, p_boot, _ = collect_rollout(
            key, state, p_params, e_params, horizon, env, net)
        key, k_up = jax.random.split(key)
        p_params, p_opt, m = update_pursuer(
            p_params, p_opt, optimizer, frames, p_boot, net, key=k_up, entropy_coef=args.entropy)
        steps += per_iter
        row = {"env_steps": steps, **_summarize(frames),
               **{k: float(m[k]) for k in ("entropy", "approx_kl", "clip_frac", "mean_abs")}}
        curve.append(row)
        if steps >= next_print:
            print(f"[{args.tag} s{args.seed}] {steps/1e6:5.1f}M win {row.get('win', float('nan')):.2f} "
                  f"track {row.get('tracked', float('nan')):.2f} col {row.get('collisions', float('nan')):.2f} "
                  f"ent {row['entropy']:.2f} kl {row['approx_kl']:.4f} "
                  f"({time.perf_counter() - started:.0f}s)", flush=True)
            next_print += 2_000_000

    wall = time.perf_counter() - started
    hold = [r for r in curve if r["env_steps"] > steps - args.hold_steps and "win" in r]
    hold_win = float(np.mean([r["win"] for r in hold])) if hold else 0.0
    key, k_eval = jax.random.split(key)
    det = evaluate(env, net, p_params, k_eval, args.eval_episodes)
    result = {
        "tag": args.tag, "seed": args.seed, "n_pursuers": P, "backend": args.backend, "env_steps": steps,
        "worlds": args.worlds, "entropy_coef": args.entropy, "log_std_min": args.log_std_min,
        "hold_steps": args.hold_steps, "hold_win": hold_win, "passed": hold_win >= 0.9,
        "deterministic_eval": det, "wall_s": wall, "host": socket.gethostname(), "curve": curve,
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{args.tag}_p{P}_s{args.seed}.json"
    path.write_text(json.dumps(result, indent=1))
    print(f"[{args.tag} s{args.seed}] DONE hold_win {hold_win:.2f} passed {result['passed']} "
          f"det win {det['win']:.2f} track {det['tracked']:.2f} wall {wall:.0f}s -> {path}", flush=True)


if __name__ == "__main__":
    main()
