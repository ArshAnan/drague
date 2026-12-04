"""Train self-play, PFSP, and league into one experiment directory.

    uv run python scripts/train_all.py --n-pursuers 3 --budget 4000000 --worlds 128 --seed 0
    uv run python scripts/train_all.py --experiment results/p3_s0 --budget smoke
    uv run python scripts/eval_matrix.py --runs results/p3_s0

The methods run one after another. Each writes `<experiment>/<method>/`.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from drague.config import GameConfig  # noqa: E402
from drague.train import METHODS, train_experiment  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="Train self-play, PFSP, and league into one folder")
    ap.add_argument("--methods", nargs="+", default=list(METHODS), choices=METHODS,
                    help="methods to train, in this order (default: all three)")
    ap.add_argument("--n-pursuers", type=int, default=3)
    ap.add_argument("--budget", default="smoke", help="smoke, paper, or an env-step count")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--worlds", type=int, default=None)
    ap.add_argument("--video", default="first", choices=["first", "all", "none"])
    ap.add_argument("--backend", default="point_mass", choices=["point_mass", "crazyflow"])
    ap.add_argument("--device", default="cpu", choices=["cpu", "gpu"])
    ap.add_argument("--experiment", default=None,
                    help="output directory (default: results/p<n>_s<seed>)")
    ap.add_argument("--exploitability", action="store_true",
                    help="train a fresh evader against the frozen pursuer after each method")
    ap.add_argument("--no-exploitability", action="store_true")
    ap.add_argument("--scripted-fraction", type=float, default=0.25,
                    help="fraction of total env steps where the pursuer trains against idle/flee")
    ap.add_argument("--evader-max-speed", type=float, default=None,
                    help="evader speed cap in m/s; must be above the pursuer cap of 1.0 (default 1.3)")
    args = ap.parse_args()
    measure = None
    if args.exploitability:
        measure = True
    elif args.no_exploitability:
        measure = False
    budget = int(args.budget) if str(args.budget).isdigit() else args.budget
    cfg_kwargs = {"n_pursuers": args.n_pursuers}
    if args.evader_max_speed is not None:
        cfg_kwargs["evader_max_speed"] = args.evader_max_speed
    experiment = Path(args.experiment) if args.experiment else Path("results") / f"p{args.n_pursuers}_s{args.seed}"
    try:
        runs = train_experiment(
            experiment,
            methods=tuple(args.methods),
            n_pursuers=args.n_pursuers,
            seed=args.seed,
            budget=budget,
            n_worlds=args.worlds,
            video=args.video,
            backend=args.backend,
            device=args.device,
            cfg=GameConfig(**cfg_kwargs),
            measure_exploitability=measure,
            scripted_fraction=args.scripted_fraction,
            command=" ".join(sys.argv),
        )
    except FileExistsError as exc:
        raise SystemExit(str(exc)) from exc
    for run in runs:
        print(f"wrote {run}")
    print(experiment)


if __name__ == "__main__":
    main()
