"""Training throughput: env steps per second of one self-play iteration, per backend and world count.

One iteration is what `train.py` does in self-play: a `max_steps` rollout over W worlds, then a
pursuer and an evader PPO update. Compile time is excluded (one warm-up iteration per setting).
Rollout and update time are reported separately, so you can see which one limits a backend.

    uv run python scripts/bench_train.py                                   # laptop CPU, both backends
    uv run python scripts/bench_train.py --device gpu --worlds 128 1024 4096 --iters 3

Writes results/bench_train_<host>_<time>.json.
"""

from __future__ import annotations

import argparse
import json
import socket
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import jax  # noqa: E402

from drague.algos.mappo import collect_rollout, init_role, make_optimizer, update_evader, update_pursuer  # noqa: E402
from drague.algos.policy import ActorCritic  # noqa: E402
from drague.config import GameConfig  # noqa: E402
from drague.env import TrackingEnv  # noqa: E402


def bench(backend: str, n_worlds: int, n_pursuers: int, iters: int, device: str) -> dict:
    cfg = GameConfig(n_pursuers=n_pursuers)
    env = TrackingEnv(cfg, backend=backend, n_worlds=n_worlds, device=device)
    net = ActorCritic(hidden=64)
    optimizer = make_optimizer()
    P = cfg.n_pursuers
    key = jax.random.PRNGKey(0)
    key, k_reset, k_p, k_e = jax.random.split(key, 4)
    state, obs = env.reset(k_reset)
    p_params, p_opt = init_role(k_p, net, obs["self"][:, :P], obs["others"][:, :P])
    e_params, e_opt = init_role(k_e, net, obs["self"][:, P:P + 1], obs["others"][:, P:P + 1])
    horizon = cfg.max_steps

    def iteration(key, state, p_params, p_opt, e_params, e_opt):
        t0 = time.perf_counter()
        key, state, frames, p_boot, e_boot = collect_rollout(
            key, state, p_params, e_params, horizon, env, net)
        jax.block_until_ready(frames)
        t1 = time.perf_counter()
        key, k_p, k_e = jax.random.split(key, 3)
        p_params, p_opt, _ = update_pursuer(p_params, p_opt, optimizer, frames, p_boot, net, key=k_p)
        e_params, e_opt, _ = update_evader(e_params, e_opt, optimizer, frames, e_boot, net, key=k_e)
        jax.block_until_ready((p_params, e_params))
        t2 = time.perf_counter()
        return (key, state, p_params, p_opt, e_params, e_opt), t1 - t0, t2 - t1

    started = time.perf_counter()
    carry, _, _ = iteration(key, state, p_params, p_opt, e_params, e_opt)
    compile_s = time.perf_counter() - started
    rollout_s = update_s = 0.0
    for _ in range(iters):
        carry, r, u = iteration(*carry)
        rollout_s += r
        update_s += u
    steps = iters * horizon * n_worlds
    return {
        "backend": backend, "n_worlds": n_worlds, "n_pursuers": n_pursuers, "iters": iters,
        "env_steps": steps, "compile_s": round(compile_s, 2),
        "rollout_s": round(rollout_s, 3), "update_s": round(update_s, 3),
        "env_steps_per_s": round(steps / (rollout_s + update_s), 1),
        "rollout_steps_per_s": round(steps / rollout_s, 1),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--backends", nargs="+", default=["point_mass", "crazyflow"],
                    choices=["point_mass", "crazyflow"])
    ap.add_argument("--worlds", nargs="+", type=int, default=[32, 128, 512])
    ap.add_argument("--n-pursuers", type=int, default=3)
    ap.add_argument("--iters", type=int, default=3, help="timed iterations per setting, after one warm-up")
    ap.add_argument("--device", default="cpu", choices=["cpu", "gpu"])
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    print(f"jax {jax.__version__} devices {jax.devices()}", flush=True)
    rows = []
    for backend in args.backends:
        for w in args.worlds:
            row = bench(backend, w, args.n_pursuers, args.iters, args.device)
            rows.append(row)
            print(f"{backend:>10} W={w:<5} {row['env_steps_per_s']:>10,.0f} env steps/s "
                  f"(rollout {row['rollout_steps_per_s']:,.0f}/s, rollout {row['rollout_s']:.1f}s "
                  f"+ update {row['update_s']:.1f}s, compile {row['compile_s']:.0f}s)", flush=True)

    host = socket.gethostname()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"bench_train_{host}_{stamp}.json"
    path.write_text(json.dumps({
        "host": host, "device": args.device, "jax_version": jax.__version__,
        "devices": [str(d) for d in jax.devices()], "rows": rows}, indent=2) + "\n")
    print(path)


if __name__ == "__main__":
    main()
