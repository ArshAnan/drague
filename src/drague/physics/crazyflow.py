"""Crazyflow physics backend.

The policy still emits an acceleration action of shape (W, D, 3). These functions turn
that action into a Crazyflow state-control setpoint and step the quadrotor.

`build_sim` runs once when the env is created. The other three are pure functions of the
`SimData` pytree, so `TrackingEnv.step` can call them from `jax.lax.scan`. The `Sim`
object stays on the env; it is not part of the scanned state.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import crazyflow.sim.functional as F
from crazyflow.control import Control
from crazyflow.sim import Dynamics, Sim

from drague import rules
from drague.config import GameConfig
from drague.rules import drone_limits


def policy_ticks(sim: Sim, cfg: GameConfig) -> int:
    """Physics ticks in one policy step. 25 at 500 Hz physics and a 20 Hz policy."""
    ticks = sim.freq * cfg.control_dt
    if abs(ticks - round(ticks)) > 1e-9:
        raise ValueError(f"control_dt {cfg.control_dt} is not a multiple of 1/{sim.freq} s")
    return int(round(ticks))


def build_sim(cfg: GameConfig, n_worlds: int, device: str = "cpu") -> Sim:
    """Allocate one batched simulator for this game and reset it.

    State control, so_rpy dynamics, one drone per pursuer plus the evader. Physics runs
    at 500 Hz, so one policy step is `policy_ticks` physics ticks.
    """
    if n_worlds < 1:
        raise ValueError("n_worlds must be positive")
    sim = Sim(
        n_worlds=n_worlds,
        n_drones=cfg.n_drones,
        control=Control.state,
        dynamics=Dynamics.so_rpy,
        device=device,
    )
    sim.reset()
    return sim


def action_to_command(pos, vel, action, alive, cfg: GameConfig):
    """Integrate a policy action into a state-control command of shape (W, D, 13).

    `pos` and `vel` are the previous setpoints, not the measured state. Slots are
    [x, y, z, vx, vy, vz, ax, ay, az, yaw, roll_rate, pitch_rate, yaw_rate].

    The action is a desired acceleration. Its magnitude is capped at 1 and scaled by
    that drone's max acceleration. The velocity setpoint integrates that acceleration
    for one control step and is clipped to the drone's max speed. The position setpoint
    integrates the velocity setpoint, so a zero action leaves the reference where it is
    and the controller can hold altitude. Yaw and body rates stay 0. A crashed drone is
    commanded to hold `pos` with zero velocity.
    """
    max_speed, max_accel = drone_limits(cfg, jnp)
    dt = cfg.control_dt

    a_norm = jnp.sqrt(jnp.sum(action * action, axis=-1, keepdims=True))
    capped = action * jnp.minimum(1.0, 1.0 / jnp.maximum(a_norm, 1e-8))
    accel = capped * max_accel[None, :, None]

    v = vel + accel * dt
    speed = jnp.sqrt(jnp.sum(v * v, axis=-1, keepdims=True))
    v = v * jnp.minimum(1.0, max_speed[None, :, None] / jnp.maximum(speed, 1e-8))
    live = alive[..., None]
    v_des = jnp.where(live, v, 0.0)
    accel = jnp.where(live, accel, 0.0)
    p_des = jnp.where(live, pos + v_des * dt, pos)

    cmd = jnp.zeros(pos.shape[:2] + (13,), dtype=pos.dtype)
    cmd = cmd.at[..., :3].set(p_des)
    cmd = cmd.at[..., 3:6].set(v_des)
    cmd = cmd.at[..., 6:9].set(accel)
    return cmd


def step(data, action, alive, cfg: GameConfig, sim: Sim):
    """Advance every world by one policy step. Returns the updated SimData.

    Stages `action_to_command(...)`, then runs `sim._step` for one control interval.
    Crashed drones are written back to the pose they had at the start of the step,
    with zero linear and angular velocity.
    """
    held = data.states
    # Integrate the setpoint the controller is already tracking. Reset plants the spawn
    # there; reading the measured position instead would cancel the position error and
    # the drone would drift off its hover.
    prev = data.controls.state.cmd
    live = alive[..., None]
    ref_pos = jnp.where(live, prev[..., :3], held.pos)
    ref_vel = jnp.where(live, prev[..., 3:6], 0.0)
    cmd = action_to_command(ref_pos, ref_vel, action, alive, cfg)
    data = F.state_control(data, cmd)
    data = sim._step(data, n_steps=policy_ticks(sim, cfg))
    states = data.states
    return data.replace(states=states.replace(
        pos=jnp.where(live, states.pos, held.pos),
        vel=jnp.where(live, states.vel, 0.0),
        quat=jnp.where(live, states.quat, held.quat),
        ang_vel=jnp.where(live, states.ang_vel, 0.0),
    ))


def reset_worlds(data, key, mask, cfg: GameConfig, sim: Sim):
    """Reset the worlds selected by `mask` and write a fresh spawn into them.

    `mask` is a bool array of shape (W,). `sim._reset` clears pose and controller
    state for those worlds only. Crazyflow's default pose is a grid on the floor,
    outside the arena, so this then writes `rules.spawn_positions`, zero velocity,
    and an identity quaternion into the masked worlds.
    """
    mask = jnp.asarray(mask, dtype=bool)
    data = sim._reset(data, sim.default_data, mask)
    W, P = data.states.pos.shape[0], cfg.n_pursuers
    k1, k2, k3 = jax.random.split(key, 3)
    spawned = rules.spawn_positions(
        jax.random.uniform(k1, (W, 1)),
        jax.random.uniform(k2, (W, P, 3)),
        jax.random.uniform(k3, (W, 2)),
        cfg, jnp).astype(data.states.pos.dtype)
    select = mask[:, None, None]
    quat = jnp.zeros_like(data.states.quat).at[..., -1].set(1.0)
    states = data.states
    data = data.replace(states=states.replace(
        pos=jnp.where(select, spawned, states.pos),
        vel=jnp.where(select, jnp.zeros_like(states.vel), states.vel),
        quat=jnp.where(select, quat, states.quat),
        ang_vel=jnp.where(select, jnp.zeros_like(states.ang_vel), states.ang_vel),
    ))
    return _plant_hold(data, data.states.pos, mask)


def _plant_hold(data, pos, mask):
    """Make the state-control setpoint a hover at `pos` for the masked worlds.

    A later zero action integrates this setpoint and leaves it there, which is what
    holds altitude. Unmasked worlds keep the command they already had.
    """
    select = mask[:, None, None]
    state = data.controls.state

    def plant(cmd):
        held = jnp.zeros_like(cmd).at[..., :3].set(pos)
        return jnp.where(select, held, cmd)

    return data.replace(controls=data.controls.replace(state=state.replace(
        cmd=plant(state.cmd),
        staged_cmd=plant(state.staged_cmd),
    )))
