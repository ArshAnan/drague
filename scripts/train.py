"""Train one cell: a strategy, a team size, a budget, and a seed.

    uv run python scripts/train.py --method selfplay --n-pursuers 3 --budget smoke --seed 0
    uv run python scripts/train.py --method selfplay --budget smoke --backend crazyflow --worlds 4
    uv run python scripts/train.py --method league --n-pursuers 3 --budget paper --seed 0
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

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
    ap.add_argument("--exploitability", action="store_true",
                    help="train a fresh evader against the frozen pursuer after the run")
    ap.add_argument("--no-exploitability", action="store_true")
    ap.add_argument("--scripted-fraction", type=float, default=0.0,
                    help="fraction of worlds with a scripted idle/flee evader while the pursuer learns")
    ap.add_argument("--exploiter-opponent-prob", type=float, default=0.25,
                    help="league: chance the main pursuer's learning rollout is against the exploiter")
    ap.add_argument("--eval-episodes", type=int, default=256,
                    help="episodes per held-out score (learned pursuers vs scripted idle / flee)")
    ap.add_argument("--exploit-episodes", type=int, default=256,
                    help="episodes per exploitability score (fresh exploiter vs frozen pursuer)")
    ap.add_argument("--pursuer-share", type=float, default=0.5,
                    help="fraction of the budget spent on rollouts where the main pursuer learns (every method)")
    ap.add_argument("--selfplay-both", action="store_true",
                    help="self-play: update both sides on every rollout (pre-2026-12-06 behavior)")
    args = ap.parse_args()
    measure = None
    if args.exploitability:
        measure = True
    elif args.no_exploitability:
        measure = False
    budget = int(args.budget) if args.budget.isdigit() else args.budget
    run = train(
        method=args.method,
        n_pursuers=args.n_pursuers,
        seed=args.seed,
        budget=budget,
        n_worlds=args.worlds,
        video=args.video,
        backend=args.backend,
        device=args.device,
        results_dir=args.results,
        measure_exploitability=measure,
        scripted_fraction=args.scripted_fraction,
        exploiter_opponent_prob=args.exploiter_opponent_prob,
        eval_episodes=args.eval_episodes,
        exploit_episodes=args.exploit_episodes,
        pursuer_share=args.pursuer_share,
        selfplay_both=args.selfplay_both,
        command=" ".join(sys.argv),
    )
    print(f"wrote {run}")


if __name__ == "__main__":
    main()
