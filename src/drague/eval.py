"""Held-out matches, a fresh exploiter's win rate, and cross-play Elo."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np

from drague.env import finished_records


def bradley_terry(win_rate: np.ndarray, steps: int = 200, lr: float = 0.05):
    """Pursuer and evader Elo from a win-rate matrix. `win_rate[i, j]` is pursuer i vs evader j."""
    win_rate = np.asarray(win_rate, dtype=np.float64)
    n_p, n_e = win_rate.shape
    pursuer = np.zeros(n_p)
    evader = np.zeros(n_e)
    for _ in range(steps):
        for i in range(n_p):
            for j in range(n_e):
                expected = 1.0 / (1.0 + 10 ** ((evader[j] - pursuer[i]) / 400.0))
                pursuer[i] += lr * (win_rate[i, j] - expected)
                evader[j] += lr * ((1.0 - win_rate[i, j]) - (1.0 - expected))
    return pursuer, evader


def play_matches(env, key, action_fn, n_episodes: int, horizon: int, step_fn=None):
    """Roll until `n_episodes` worlds have finished. `action_fn(key, state)` returns actions."""
    import jax

    step_fn = step_fn or env.step
    wins: list[bool] = []
    tracked: list[float] = []
    outcomes: Counter = Counter()
    while len(wins) < n_episodes:
        key, k_reset = jax.random.split(key)
        state, _ = env.reset(k_reset)
        for _ in range(horizon):
            key, k_act, k_step = jax.random.split(key, 3)
            actions = action_fn(k_act, state)
            state, _, _, dones, info = step_fn(k_step, state, actions)
            if bool(np.asarray(dones).any()):
                for record in finished_records(info, dones):
                    if len(wins) >= n_episodes:
                        break
                    wins.append(record["pursuers_win"])
                    tracked.append(record["tracked_fraction"])
                    outcomes[record["outcome"]] += 1
            if len(wins) >= n_episodes:
                break
    n = len(wins)
    return {
        "n_episodes": n,
        "pursuer_win_rate": float(np.mean(wins)) if wins else 0.0,
        "tracked_fraction": float(np.mean(tracked)) if tracked else 0.0,
        "outcome_counts": dict(outcomes),
        **_outcome_rates(outcomes, n),
    }


def _outcome_rates(outcomes: Counter, n: int) -> dict[str, float]:
    """Share of episodes in each terminal outcome. The four rates sum to 1 when n > 0."""
    names = {
        "timeout_win": "timeout_win_rate",
        "evader_crashed": "evader_crash_rate",
        "pursuers_wiped": "pursuers_wiped_rate",
        "timeout_loss": "timeout_loss_rate",
    }
    if n <= 0:
        return {name: 0.0 for name in names.values()}
    return {name: outcomes.get(outcome, 0) / n for outcome, name in names.items()}


def cross_play(env, key, pursuers: list, evaders: list, n_episodes: int, horizon: int):
    """`pursuers` and `evaders` are `(name, action_fn)` pairs.

    Each action_fn returns a full `(W, D, 3)` action with the other role's rows ignored
    by the caller. `combine(pursuer_fn, evader_fn)` is applied here: pursuer rows from the
    pursuer function, the evader row from the evader function.

    Elo (`pursuer_elo`, `evader_elo`) is fit to timeout wins, which are tracking wins.
    `pursuer_win_elo` is the same fit on the raw win rate, which also counts evader crashes.
    """
    import jax

    P = env.cfg.n_pursuers
    rate_keys = (
        "pursuer_win_rate", "tracked_fraction", "timeout_win_rate", "evader_crash_rate",
        "pursuers_wiped_rate", "timeout_loss_rate",
    )
    matrices = {name: np.zeros((len(pursuers), len(evaders))) for name in rate_keys}
    for i, (pname, p_fn) in enumerate(pursuers):
        for j, (ename, e_fn) in enumerate(evaders):
            def act(key, state, p_fn=p_fn, e_fn=e_fn):
                k1, k2 = jax.random.split(key)
                pursuer = p_fn(k1, state)
                evader = e_fn(k2, state)
                return pursuer.at[:, P:].set(evader[:, P:])

            result = play_matches(env, key, act, n_episodes, horizon)
            key, _ = jax.random.split(key)
            for name in rate_keys:
                matrices[name][i, j] = result[name]
    p_elo, e_elo = bradley_terry(matrices["timeout_win_rate"])
    p_win_elo, e_win_elo = bradley_terry(matrices["pursuer_win_rate"])
    return {
        "pursuers": [name for name, _ in pursuers],
        "evaders": [name for name, _ in evaders],
        **{name: matrix.tolist() for name, matrix in matrices.items()},
        "pursuer_elo": p_elo.tolist(),
        "evader_elo": e_elo.tolist(),
        "pursuer_win_elo": p_win_elo.tolist(),
        "evader_win_elo": e_win_elo.tolist(),
    }


METHOD_ORDER = ("selfplay", "pfsp", "league")


def discover_runs(path: Path) -> list[Path]:
    """The saved players inside `path`.

    A method directory (one with `checkpoints/meta.json`) is itself. An experiment directory
    expands to its method subdirectories, self-play then PFSP then league.
    """
    path = Path(path)
    if (path / "checkpoints" / "meta.json").is_file():
        return [path]
    found = [
        child for child in path.iterdir()
        if child.is_dir() and (child / "checkpoints" / "meta.json").is_file()
    ] if path.is_dir() else []
    if not found:
        raise FileNotFoundError(f"{path} has no checkpoints")
    rank = {name: i for i, name in enumerate(METHOD_ORDER)}
    found.sort(key=lambda child: (rank.get(child.name, len(rank)), child.name))
    return found
