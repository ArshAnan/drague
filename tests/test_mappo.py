"""The shared network acts for every team size, and one PPO update is finite."""

import jax
import numpy as np

from drague.algos.mappo import collect_rollout, deterministic_role_actions, init_role, make_optimizer, update_pursuer
from drague.algos.policy import ActorCritic
from drague.config import GameConfig
from drague.env import TrackingEnv


def test_one_network_acts_for_two_team_sizes():
    net = ActorCritic(hidden=32)
    key = jax.random.PRNGKey(0)
    small = TrackingEnv(GameConfig(n_pursuers=2, episode_seconds=0.1), n_worlds=2)
    large = TrackingEnv(GameConfig(n_pursuers=4, episode_seconds=0.1), n_worlds=2)
    _, obs_s = small.reset(key)
    _, obs_l = large.reset(key)
    params, _ = init_role(key, net, obs_s["self"][:, :2], obs_s["others"][:, :2])
    small_actions = deterministic_role_actions(params, net, obs_s["self"][:, :2], obs_s["others"][:, :2])
    large_actions = deterministic_role_actions(params, net, obs_l["self"][:, :4], obs_l["others"][:, :4])
    assert small_actions.shape == (2, 2, 3)
    assert large_actions.shape == (2, 4, 3)
    assert np.all(np.isfinite(np.asarray(small_actions)))
    assert np.all(np.isfinite(np.asarray(large_actions)))


def test_one_update_returns_finite_losses():
    cfg = GameConfig(n_pursuers=2, episode_seconds=0.1)
    env = TrackingEnv(cfg, n_worlds=2)
    net = ActorCritic(hidden=32)
    key = jax.random.PRNGKey(1)
    state, obs = env.reset(key)
    p_params, p_opt = init_role(key, net, obs["self"][:, :2], obs["others"][:, :2])
    e_params, _ = init_role(key, net, obs["self"][:, 2:3], obs["others"][:, 2:3])
    key, state, frames, p_boot, _ = collect_rollout(
        key, state, p_params, e_params, cfg.max_steps, env, net)
    _, _, metrics = update_pursuer(p_params, p_opt, make_optimizer(), frames, p_boot, net, epochs=1)
    for name in ("policy_loss", "value_loss", "entropy"):
        assert np.isfinite(float(metrics[name]))


def test_log_std_floor_is_applied():
    key = jax.random.PRNGKey(2)
    env = TrackingEnv(GameConfig(n_pursuers=2, episode_seconds=0.1), n_worlds=2)
    _, obs = env.reset(key)
    net = ActorCritic(hidden=16, log_std_min=-1.0)
    params, _ = init_role(key, net, obs["self"][:, :2], obs["others"][:, :2])
    params = jax.tree_util.tree_map(lambda x: x, params)
    params["params"]["log_std"] = params["params"]["log_std"] * 0.0 - 3.0
    _, log_std, _ = net.apply(params, obs["self"][:, :2], obs["others"][:, :2])
    assert np.allclose(np.asarray(log_std), -1.0)


def test_entropy_bonus_raises_log_std():
    """With a large bonus and nothing else to learn from, one update pushes log_std up."""
    cfg = GameConfig(n_pursuers=2, episode_seconds=0.1)
    env = TrackingEnv(cfg, n_worlds=2)
    net = ActorCritic(hidden=16)
    key = jax.random.PRNGKey(3)
    state, obs = env.reset(key)
    p_params, p_opt = init_role(key, net, obs["self"][:, :2], obs["others"][:, :2])
    e_params, _ = init_role(key, net, obs["self"][:, 2:3], obs["others"][:, 2:3])
    key, state, frames, p_boot, _ = collect_rollout(
        key, state, p_params, e_params, cfg.max_steps, env, net)
    opt = make_optimizer()
    plain, _, _ = update_pursuer(p_params, p_opt, opt, frames, p_boot, net, epochs=1)
    bonus, _, _ = update_pursuer(p_params, p_opt, opt, frames, p_boot, net, epochs=1, entropy_coef=10.0)
    assert float(bonus["params"]["log_std"].mean()) > float(plain["params"]["log_std"].mean())


def test_scripted_evader_worlds_are_played_and_masked():
    """Scripted worlds use the scripted evader, are flagged in the frames, and an evader update
    that sees only scripted worlds leaves the evader network unchanged."""
    import jax.numpy as jnp
    from drague.algos.mappo import EVADER_FLEE, EVADER_IDLE, EVADER_LEARNED, update_evader
    cfg = GameConfig(n_pursuers=2, episode_seconds=0.5)
    env = TrackingEnv(cfg, n_worlds=3)
    net = ActorCritic(hidden=16)
    key = jax.random.PRNGKey(4)
    state, obs = env.reset(key)
    p_params, _ = init_role(key, net, obs["self"][:, :2], obs["others"][:, :2])
    e_params, e_opt = init_role(key, net, obs["self"][:, 2:3], obs["others"][:, 2:3])
    source = jnp.array([EVADER_IDLE, EVADER_FLEE, EVADER_LEARNED], dtype=jnp.int32)
    key, state, frames, _, e_boot = collect_rollout(
        key, state, p_params, e_params, cfg.max_steps, env, net, source)
    learned = np.asarray(frames["evader_learned"])
    assert learned.shape == (cfg.max_steps, 3)
    assert not learned[:, 0].any() and not learned[:, 1].any() and learned[:, 2].all()
    # idle brakes and holds altitude: from rest, the evader stays put
    evader_speed = np.linalg.norm(np.asarray(frames["vel"])[:, 0, 2], axis=-1)
    assert evader_speed.max() < 1e-3

    # The evader row of the stored actions is the network's sample, never the scripted action.
    assert np.all(np.abs(np.asarray(frames["actions"])[:, :, 2]) < 1.0)
    mixed, _, metrics = update_evader(e_params, e_opt, make_optimizer(), frames, e_boot, net, epochs=1)
    assert all(np.isfinite(float(v)) for v in metrics.values())
    assert all(np.all(np.isfinite(np.asarray(x))) for x in jax.tree_util.tree_leaves(mixed))

    only_scripted = dict(frames, evader_learned=jnp.zeros_like(frames["evader_learned"]))
    new_params, _, _ = update_evader(e_params, e_opt, make_optimizer(), only_scripted, e_boot, net, epochs=1)
    for old, new in zip(jax.tree_util.tree_leaves(e_params), jax.tree_util.tree_leaves(new_params)):
        assert np.allclose(np.asarray(old), np.asarray(new))
