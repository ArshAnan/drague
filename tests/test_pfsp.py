"""PFSP puts more weight on opponents the learner has not beaten."""

import numpy as np

from drague.algos.pfsp import prioritized_weights


def test_never_beaten_is_more_likely_than_always_beaten():
    weights = prioritized_weights([0.0, 1.0])
    assert abs(float(weights.sum()) - 1.0) < 1e-6
    assert weights[0] > weights[1]


def test_empty_pool_has_no_weights():
    assert prioritized_weights([]).size == 0
    weights = prioritized_weights(np.ones(4))
    assert abs(float(weights.sum()) - 1.0) < 1e-6
    assert np.all(weights > 0)


def test_pool_thins_to_span_the_whole_run():
    from drague.algos.pfsp import CheckpointPool

    pool = CheckpointPool(cap=4)
    for step in range(20):
        pool.offer(step)
    kept = [e["params"] for e in pool.snapshots()]
    assert len(kept) <= 4
    assert kept[0] == 0                      # the oldest snapshot stays
    assert kept == sorted(kept)
    gaps = {b - a for a, b in zip(kept, kept[1:])}
    assert gaps == {pool.stride}             # even spacing
    assert kept[-1] >= 20 - pool.stride      # the newest is at most one stride old


def test_protected_entries_survive_thinning_and_are_sampled():
    from drague.algos.pfsp import CheckpointPool

    pool = CheckpointPool(cap=2, tag="evader")
    pool.offer("e0")
    kept = pool.add("x", 0.0, protected=True, tag="exploiter")
    for step in range(1, 10):
        pool.offer(f"e{step}")
    assert kept in pool.entries
    assert len(pool.snapshots()) <= 2
    rng = np.random.default_rng(0)
    draws = [pool.sample(rng)["tag"] for _ in range(200)]
    assert draws.count("exploiter") > 80     # never beaten: ~0.48 of the mass vs 0.33 uniform
