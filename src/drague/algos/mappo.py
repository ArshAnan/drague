"""MAPPO: shared actor-critic per role, GAE, clipped surrogate."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import optax

from drague import scripted
from drague.algos.policy import ActorCritic, deterministic_action, log_prob, sample_action

GAMMA = 0.99
LAMBDA = 0.95
CLIP = 0.2
# The bonus is the pre-tanh Gaussian entropy, which grows without bound in log_std while the
# squashed actions saturate at +-1. With 0.01 it drove std up and pushed drones out of the arena
# (EXPERIMENTS.md, 2026-11-12), so it is off; the clipped surrogate sets the std on its own.
ENTROPY = 0.0
EPOCHS = 4
MINIBATCHES = 8
LEARNING_RATE = 3e-4
MAX_GRAD_NORM = 0.5
ALIVE_FEATURE = 9  # index of `alive` in the 10-value `self` observation (docs/game_spec.md, section 3)
# Per-world evader source for `collect_rollout`: the learned evader network or a scripted policy.
EVADER_LEARNED, EVADER_IDLE, EVADER_FLEE = 0, 1, 2


def make_optimizer(learning_rate=LEARNING_RATE):
    """`learning_rate` may be a float or an optax schedule (counted in gradient steps)."""
    return optax.chain(optax.clip_by_global_norm(MAX_GRAD_NORM), optax.adam(learning_rate))


def init_role(key, net: ActorCritic, self_feat, others):
    params = net.init(key, self_feat, others)
    opt = make_optimizer()
    return params, opt.init(params)


def _role_forward(net, params, self_feat, others):
    return net.apply(params, self_feat, others)


def gae(rewards, values, dones, bootstrap, gamma=GAMMA, lam=LAMBDA):
    """rewards, values, dones are (T, N). bootstrap is (N,)."""
    next_values = jnp.concatenate([values[1:], bootstrap[None]], axis=0)
    next_values = next_values * (1.0 - dones)

    def step(carry, inputs):
        reward, value, next_value, done = inputs
        delta = reward + gamma * next_value - value
        carry = delta + gamma * lam * (1.0 - done) * carry
        return carry, carry

    _, adv = jax.lax.scan(
        step,
        jnp.zeros(rewards.shape[1:]),
        (rewards[::-1], values[::-1], next_values[::-1], dones[::-1]),
    )
    return adv[::-1]


def collect_rollout(key, state, pursuer_params, evader_params, horizon, env, net, evader_source=None):
    """Scan `horizon` steps. Params are arguments so this can be jitted once per env.

    `evader_source` is an optional `(W,)` int array: `EVADER_LEARNED` worlds use the evader network,
    `EVADER_IDLE` / `EVADER_FLEE` worlds use that scripted evader instead. Frames record which
    worlds were learned (`evader_learned`) so the evader update can leave the others out.
    """
    P = env.cfg.n_pursuers
    cfg = env.cfg
    if evader_source is None:
        evader_source = jnp.zeros((env.n_worlds,), dtype=jnp.int32)
    source = evader_source[:, None, None]

    def body(carry, _):
        key, state = carry
        key, k_step, k_p, k_e = jax.random.split(key, 4)
        obs = env.observe(state)
        p_mean, p_log_std, p_value = _role_forward(
            net, pursuer_params, obs["self"][:, :P], obs["others"][:, :P])
        e_mean, e_log_std, e_value = _role_forward(
            net, evader_params, obs["self"][:, P:P + 1], obs["others"][:, P:P + 1])
        p_act, p_logp = sample_action(k_p, p_mean, p_log_std)
        e_act, e_logp = sample_action(k_e, e_mean, e_log_std)
        pos, vel, alive = state["pos"], state["vel"], state["alive"]
        idle_act = scripted.idle(pos, vel, alive, cfg, jnp)[:, P:P + 1]
        flee_act = scripted.flee_evader(pos, vel, alive, cfg, jnp)[:, P:P + 1]
        e_played = jnp.where(source == EVADER_IDLE, idle_act,
                             jnp.where(source == EVADER_FLEE, flee_act, e_act))
        new_state, _, rewards, dones, info = env.step(
            k_step, state, jnp.concatenate([p_act, e_played], axis=1))
        # Frames keep the network's own sample in the evader row, so its log-prob stays finite.
        # Scripted actions can exceed magnitude 1, where the tanh log-density is NaN, and a zero
        # weight does not cancel a NaN.
        actions = jnp.concatenate([p_act, e_act], axis=1)
        frame = {
            "self": obs["self"],
            "others": obs["others"],
            "actions": actions,
            "p_logp": p_logp,
            "e_logp": e_logp,
            "p_value": p_value,
            "e_value": e_value,
            "rewards": rewards,
            "dones": dones,
            "evader_learned": evader_source == EVADER_LEARNED,
            **info,
        }
        return (key, new_state), frame

    (key, state), frames = jax.lax.scan(body, (key, state), None, int(horizon))
    obs = env.observe(state)
    _, _, p_boot = _role_forward(net, pursuer_params, obs["self"][:, :P], obs["others"][:, :P])
    _, _, e_boot = _role_forward(
        net, evader_params, obs["self"][:, P:P + 1], obs["others"][:, P:P + 1])
    return key, state, frames, p_boot, e_boot


def _ppo_loss(params, net, entropy_coef, self_feat, others, actions, old_logp, adv, returns, weight):
    mean, log_std, value = _role_forward(net, params, self_feat, others)
    keep = weight > 0
    new_logp = jnp.where(keep, log_prob(mean, log_std, actions), 0.0)
    old_logp = jnp.where(keep, old_logp, 0.0)
    adv = jnp.where(keep, adv, 0.0)
    ratio = jnp.exp(new_logp - old_logp)
    clipped = jnp.clip(ratio, 1.0 - CLIP, 1.0 + CLIP)
    # Crashed drones are frozen and their actions are ignored, so their samples carry no policy
    # signal. Mask them out of the policy terms (MAPPO "active masks"); the value head still
    # learns the team return from them.
    # `weight` is 0 for samples this role should not learn from (worlds where a scripted policy
    # played it), 1 otherwise.
    active = self_feat[..., ALIVE_FEATURE] * weight
    n_active = jnp.maximum(jnp.sum(active), 1.0)
    active_mean = lambda x: jnp.sum(x * active) / n_active
    policy_loss = -active_mean(jnp.minimum(ratio * adv, clipped * adv))
    value_loss = jnp.sum(weight * (value - returns) ** 2) / jnp.maximum(jnp.sum(weight), 1.0)
    entropy = jnp.mean(jnp.sum(jnp.clip(log_std, -5.0, 2.0) + 0.5 * jnp.log(2.0 * jnp.pi * jnp.e), axis=-1))
    loss = policy_loss + 0.5 * value_loss - entropy_coef * entropy
    log_ratio = new_logp - old_logp
    return loss, {
        "policy_loss": policy_loss,
        "value_loss": value_loss,
        "entropy": entropy,
        "approx_kl": active_mean(ratio - 1.0 - log_ratio),
        "clip_frac": active_mean((jnp.abs(ratio - 1.0) > CLIP).astype(jnp.float32)),
        "active_frac": jnp.mean(active),
        "mean_abs": active_mean(jnp.mean(jnp.abs(mean), axis=-1)),
    }


def ppo_update(params, opt_state, optimizer, key, self_feat, others, actions, old_logp, adv, returns,
               net, epochs=EPOCHS, minibatches=MINIBATCHES, entropy_coef=ENTROPY, weight=None):
    """`epochs` passes over the batch, each shuffled into `minibatches` gradient steps.

    Inputs have three leading axes (T, W, A) for time, world and agent; they are flattened
    into one sample axis. `weight` (same leading axes, default all ones) masks samples out of
    the losses. Returns metrics averaged over every gradient step.
    """
    if weight is None:
        weight = jnp.ones(adv.shape, dtype=jnp.float32)
    compiled = _compiled_ppo.setdefault(
        (id(optimizer), id(net), int(epochs), int(minibatches), float(entropy_coef)),
        _compile_ppo(optimizer, net, int(epochs), int(minibatches), float(entropy_coef)))
    return compiled(params, opt_state, key, self_feat, others, actions, old_logp, adv, returns,
                    weight.astype(jnp.float32))


def _compile_ppo(optimizer, net, epochs, minibatches, entropy_coef):
    def update(params, opt_state, key, self_feat, others, actions, old_logp, adv, returns, weight):
        flat = lambda x: x.reshape((-1,) + x.shape[3:])
        data = tuple(flat(x) for x in (self_feat, others, actions, old_logp, adv, returns, weight))
        n = data[0].shape[0]
        n_mb = max(1, min(minibatches, n))
        size = n // n_mb

        def grad_step(carry, batch):
            params, opt_state = carry
            (loss, metrics), grads = jax.value_and_grad(_ppo_loss, has_aux=True)(params, net, entropy_coef, *batch)
            updates, opt_state = optimizer.update(grads, opt_state, params)
            params = optax.apply_updates(params, updates)
            return (params, opt_state), {**metrics, "loss": loss}

        def epoch(carry, k):
            perm = jax.random.permutation(k, n)[: n_mb * size].reshape(n_mb, size)
            batches = tuple(x[perm] for x in data)
            return jax.lax.scan(grad_step, carry, batches)

        (params, opt_state), metrics = jax.lax.scan(
            epoch, (params, opt_state), jax.random.split(key, epochs))
        return params, opt_state, jax.tree_util.tree_map(jnp.mean, metrics)

    return jax.jit(update)


_compiled_ppo: dict = {}


def advantages(rewards, values, dones, bootstrap, gamma=GAMMA, lam=LAMBDA, weight=None):
    """Normalize advantages. rewards/values/dones are (T, N). Normalization statistics use only
    samples with nonzero `weight` (default: all)."""
    adv = gae(rewards, values, dones.astype(jnp.float32), bootstrap, gamma, lam)
    returns = adv + values
    w = jnp.ones_like(adv) if weight is None else weight.astype(adv.dtype)
    n = jnp.maximum(jnp.sum(w), 1.0)
    mean = jnp.sum(w * adv) / n
    std = jnp.sqrt(jnp.sum(w * (adv - mean) ** 2) / n)
    adv = (adv - mean) / jnp.where(std > 1e-6, std, 1.0)
    return adv, returns


def update_pursuer(params, opt_state, optimizer, frames, bootstrap, net, epochs=EPOCHS, key=None,
                   gamma=GAMMA, entropy_coef=ENTROPY):
    P = frames["p_value"].shape[-1]
    rewards = jnp.broadcast_to(frames["rewards"][:, :, 0:1], frames["p_value"].shape)
    dones = jnp.broadcast_to(frames["dones"][:, :, None], frames["p_value"].shape)
    flat = lambda x: x.reshape(x.shape[0], -1)
    adv, returns = advantages(
        flat(rewards), flat(frames["p_value"]), flat(dones), bootstrap.reshape(-1), gamma)
    adv = adv.reshape(frames["p_value"].shape)
    returns = returns.reshape(frames["p_value"].shape)
    key = jax.random.PRNGKey(0) if key is None else key
    return ppo_update(
        params, opt_state, optimizer, key,
        frames["self"][:, :, :P], frames["others"][:, :, :P],
        frames["actions"][:, :, :P], frames["p_logp"], adv, returns, net, epochs,
        entropy_coef=entropy_coef)


def update_evader(params, opt_state, optimizer, frames, bootstrap, net, epochs=EPOCHS, key=None,
                  gamma=GAMMA, entropy_coef=ENTROPY):
    P = frames["self"].shape[-2] - 1
    values = frames["e_value"][..., 0]
    learned = frames["evader_learned"] if "evader_learned" in frames else jnp.ones_like(values, dtype=bool)
    learned = learned.astype(jnp.float32)
    adv, returns = advantages(
        frames["rewards"][:, :, -1], values, frames["dones"], bootstrap[..., 0], gamma, weight=learned)
    adv, returns = adv[..., None], returns[..., None]
    key = jax.random.PRNGKey(0) if key is None else key
    return ppo_update(
        params, opt_state, optimizer, key,
        frames["self"][:, :, P:P + 1], frames["others"][:, :, P:P + 1],
        frames["actions"][:, :, P:P + 1], frames["e_logp"], adv, returns, net, epochs,
        entropy_coef=entropy_coef, weight=learned[..., None])


def deterministic_role_actions(params, net, self_feat, others):
    mean, _, _ = _role_forward(net, params, self_feat, others)
    return deterministic_action(mean)


# Jit the pieces that run every iteration. The env and network are static.
collect_rollout = jax.jit(collect_rollout, static_argnames=("horizon", "env", "net"))
advantages = jax.jit(advantages)
deterministic_role_actions = jax.jit(deterministic_role_actions, static_argnames=("net",))
