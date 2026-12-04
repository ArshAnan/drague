"""Standoff pursuers versus a fleeing evader at several speeds.

Every speed must stay above the pursuer cap. One pursuer can chase down a
slower evader, so those speeds are rejected. Each speed is written as its
own scripted run.

    uv run python scripts/sweep_speed.py
    uv run python scripts/sweep_speed.py --speeds 1.1 1.2 1.3 --episodes 256
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from drague.config import GameConfig  # noqa: E402
from drague.rollout import record_scripted_run  # noqa: E402

# All above the 1.0 m/s pursuer cap. 1.3 is the GameConfig default.
DEFAULT_SPEEDS = (1.1, 1.2, 1.3)


def main():
    ap = argparse.ArgumentParser(description="Sweep evader speed for standoff vs flee")
    ap.add_argument("--speeds", type=float, nargs="+", default=list(DEFAULT_SPEEDS))
    ap.add_argument("--n-pursuers", type=int, default=3)
    ap.add_argument("--episodes", type=int, default=1024)
    ap.add_argument("--worlds", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--results", default="results")
    args = ap.parse_args()

    print("speed  pursuer_win  tracked_fraction  run")
    for speed in args.speeds:
        cfg = GameConfig(n_pursuers=args.n_pursuers, evader_max_speed=speed)
        run_dir = record_scripted_run(
            pursuer="standoff",
            evader="flee",
            n_pursuers=args.n_pursuers,
            seed=args.seed,
            n_episodes=args.episodes,
            n_worlds=args.worlds,
            metrics_every=max(1, args.episodes),
            n_trajectories=0,
            video="none",
            results_dir=args.results,
            cfg=cfg,
            command=" ".join(sys.argv),
        )
        summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        print(f"{speed:5.2f}  {summary['pursuer_win_rate']:11.3f}  "
              f"{summary['tracked_fraction']:16.3f}  {run_dir}")


if __name__ == "__main__":
    main()
