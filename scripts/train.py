"""Train one cell: a strategy, a team size, a budget, and a seed.

    uv run python scripts/train.py --experiment results/p3_s0 --method selfplay --n-pursuers 3 --budget smoke --seed 0
    uv run python scripts/train.py --experiment results/p3_s0 --method pfsp --n-pursuers 3 --budget smoke --seed 0
    uv run python scripts/train.py --experiment results/p3_s0 --method league --n-pursuers 3 --budget smoke --seed 0
    uv run python scripts/eval_matrix.py --runs results/p3_s0
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from drague.config import GameConfig  # noqa: E402
from drague.logbook import note_experiment  # noqa: E402
from drague.train import train  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="Train a pursuer team and an evader")
    ap.add_argument("--method", default="selfplay", choices=["selfplay", "pfsp", "league"])
    ap.add_argument("--n-pursuers", type=int, default=3)
    ap.add_argument("--budget", default="smoke", help="smoke, paper, or an env-step count")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--worlds", type=int, default=None)
    ap.add_argument("--video", default="first", choices=["first", "all", "none"])
    ap.add_argument("--backend", default="point_mass", choices=["point_mass", "crazyflow"])
    ap.add_argument("--device", default="cpu", choices=["cpu", "gpu"])
    ap.add_argument("--results", default="results")
    ap.add_argument("--experiment", default=None,
                    help="group this method in <experiment>/<method>/, next to the other methods")
    ap.add_argument("--exploitability", action="store_true",
                    help="train a fresh evader against the frozen pursuer after the run")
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
    budget = int(args.budget) if args.budget.isdigit() else args.budget
    cfg_kwargs = {"n_pursuers": args.n_pursuers}
    if args.evader_max_speed is not None:
        cfg_kwargs["evader_max_speed"] = args.evader_max_speed
    cfg = GameConfig(**cfg_kwargs)
    results_dir = args.results
    run_id = None
    if args.experiment is not None:
        experiment = Path(args.experiment)
        dest = experiment / args.method
        if dest.exists():
            raise SystemExit(f"{dest} already exists")
        note_experiment(
            experiment, method=args.method, n_pursuers=cfg.n_pursuers, seed=args.seed,
            evader_max_speed=cfg.evader_max_speed, backend=args.backend, budget=budget)
        results_dir = experiment
        run_id = args.method
    run = train(
        method=args.method,
        n_pursuers=args.n_pursuers,
        seed=args.seed,
        budget=budget,
        n_worlds=args.worlds,
        video=args.video,
        backend=args.backend,
        device=args.device,
        results_dir=results_dir,
        run_id=run_id,
        cfg=cfg,
        measure_exploitability=measure,
        scripted_fraction=args.scripted_fraction,
        command=" ".join(sys.argv),
    )
    print(f"wrote {run}")


if __name__ == "__main__":
    main()
