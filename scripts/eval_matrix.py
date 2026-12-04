"""Cross-play learned pursuers against learned evaders and write Elo.

    uv run python scripts/eval_matrix.py --runs results/p3_s0
    uv run python scripts/eval_matrix.py --runs results/<run_a> results/<run_b>
    uv run python scripts/eval_matrix.py --runs ... --deterministic

An experiment directory contains one subdirectory per method. The matrix is written to
`cross_play.json` inside that directory. Matches sample actions. `--deterministic` plays
the mean action instead. The motionless and fleeing scripted evaders are extra columns.
Runs must share team size, network width, evader speed, and (unless `--backend` is set)
the physics they were trained on.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from drague.algos.mappo import deterministic_role_actions  # noqa: E402
from drague.algos.policy import ActorCritic, sample_action  # noqa: E402
from drague.config import GameConfig  # noqa: E402
from drague.env import TrackingEnv  # noqa: E402
from drague.eval import cross_play, discover_runs  # noqa: E402
from drague.rollout import SCRIPTED  # noqa: E402
from flax import serialization  # noqa: E402


def _identity(meta: dict) -> dict:
    """Fields that have to agree before two saved players can share a match."""
    return {
        "n_pursuers": meta["n_pursuers"],
        "hidden": meta["hidden"],
        "backend": meta.get("backend", "point_mass"),
        "evader_max_speed": meta.get("evader_max_speed", 1.3),
    }


def _load(run_dir: Path):
    meta = json.loads((run_dir / "checkpoints" / "meta.json").read_text(encoding="utf-8"))
    ident = _identity(meta)
    cfg = GameConfig(n_pursuers=ident["n_pursuers"], evader_max_speed=ident["evader_max_speed"])
    env = TrackingEnv(cfg, n_worlds=1)
    net = ActorCritic(hidden=ident["hidden"], log_std_min=float(meta.get("log_std_min", -1.0)))
    _, obs = env.reset(jax.random.PRNGKey(0))
    P = cfg.n_pursuers
    pursuer_template = net.init(jax.random.PRNGKey(1), obs["self"][:, :P], obs["others"][:, :P])
    evader_template = net.init(jax.random.PRNGKey(2), obs["self"][:, P:P + 1], obs["others"][:, P:P + 1])
    pursuer = serialization.from_bytes(pursuer_template, (run_dir / "checkpoints" / "pursuer.msgpack").read_bytes())
    evader = serialization.from_bytes(evader_template, (run_dir / "checkpoints" / "evader.msgpack").read_bytes())
    return meta, net, pursuer, evader


def main():
    ap = argparse.ArgumentParser(description="Cross-play saved pursuers and evaders")
    ap.add_argument("--runs", nargs="+", required=True,
                    help="an experiment directory, or one or more method directories")
    ap.add_argument("--episodes", type=int, default=32)
    ap.add_argument("--worlds", type=int, default=8)
    ap.add_argument("--backend", default=None, choices=["point_mass", "crazyflow"],
                    help="physics for the matches (default: the backend the runs were trained on)")
    ap.add_argument("--device", default="cpu", choices=["cpu", "gpu"])
    ap.add_argument("--deterministic", action="store_true",
                    help="play mean actions; the default samples the trained policy")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    given = [Path(path) for path in args.runs]
    try:
        run_dirs = [run for path in given for run in discover_runs(path)]
    except FileNotFoundError as exc:
        raise SystemExit(str(exc)) from exc
    loaded = [_load(path) for path in run_dirs]
    identities = [_identity(meta) for meta, *_ in loaded]
    n_pursuers = identities[0]["n_pursuers"]
    if any(ident["n_pursuers"] != n_pursuers for ident in identities):
        raise SystemExit("all runs must use the same team size")
    widths = {ident["hidden"] for ident in identities}
    if len(widths) > 1:
        raise SystemExit(f"runs use different network widths {sorted(widths)}")
    speeds = {ident["evader_max_speed"] for ident in identities}
    if len(speeds) > 1:
        raise SystemExit(f"runs were trained at different evader speeds {sorted(speeds)}")
    speed = speeds.pop()
    backend = args.backend
    if backend is None:
        trained_on = {ident["backend"] for ident in identities}
        if len(trained_on) > 1:
            raise SystemExit(f"runs were trained on different backends {sorted(trained_on)}; pass --backend")
        backend = trained_on.pop()
    cfg = GameConfig(n_pursuers=n_pursuers, evader_max_speed=speed)
    env = TrackingEnv(cfg, backend=backend, n_worlds=args.worlds, device=args.device)

    def role_fn(params, net, pursuer: bool):
        P = n_pursuers

        def act(key, state):
            obs = env.observe(state)
            if pursuer:
                self_feat, others = obs["self"][:, :P], obs["others"][:, :P]
                columns = slice(0, P)
            else:
                self_feat = obs["self"][:, P:P + 1]
                others = obs["others"][:, P:P + 1]
                columns = slice(P, None)
            if args.deterministic:
                actions = deterministic_role_actions(params, net, self_feat, others)
            else:
                mean, log_std, _ = net.apply(params, self_feat, others)
                actions, _ = sample_action(key, mean, log_std)
            full = jnp.zeros((args.worlds, cfg.n_drones, 3))
            return full.at[:, columns].set(actions)

        return act

    def scripted_evader(name: str):
        fn = SCRIPTED[name][1]

        def act(key, state, fn=fn):
            del key
            return fn(state["pos"], state["vel"], state["alive"], cfg, jnp)

        return act

    names = [path.name for path in run_dirs]
    pursuers = [(name, role_fn(p, net, True)) for name, (_, net, p, _) in zip(names, loaded)]
    evaders = [(name, role_fn(e, net, False)) for name, (_, net, _, e) in zip(names, loaded)]
    evaders.extend((name, scripted_evader(name)) for name in ("idle", "flee"))
    result = cross_play(env, jax.random.PRNGKey(0), pursuers, evaders, args.episodes, cfg.max_steps)
    payload = {
        "backend": backend,
        "evader_max_speed": speed,
        "deterministic": args.deterministic,
        **result,
    }
    out = Path(args.out) if args.out else _default_out(given, run_dirs)
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(out)


def _default_out(given: list[Path], run_dirs: list[Path]) -> Path:
    """Write the matrix inside the experiment directory when that is what was passed."""
    if len(given) == 1 and given[0].resolve() != run_dirs[0].resolve():
        return given[0] / "cross_play.json"
    parents = {path.parent.resolve() for path in run_dirs}
    if len(parents) == 1:
        return parents.pop() / "cross_play.json"
    return given[0].parent / "cross_play.json"


if __name__ == "__main__":
    main()
