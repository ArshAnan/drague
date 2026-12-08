"""Change the viewer camera with a camera configuration.

The script renders the same flight twice, first with the default camera and then with a camera
that looks at the origin from a fixed distance, elevation, and azimuth.
"""

import json
import os
import argparse
import sys
from flax import serialization
import jax
import jax.numpy as jnp
from pathlib import Path
import glfw
import imageio.v2 as imageio

from drague.algos.policy import ActorCritic
from drague.algos.mappo import deterministic_role_actions
from drague.env import TrackingEnv

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from drague.config import GameConfig
from crazyflow.sim.visualize import draw_line, draw_capsule

os.environ["SCIPY_ARRAY_API"] = "1"

import numpy as np
from scipy.spatial.transform import Rotation as R

from crazyflow.sim import Sim

cam_config = {"distance": 0.8, "elevation": -45.0, "azimuth": -135.0, "lookat": [0.0, 0.0, 0.0]}

cfg = GameConfig()
r, z0, z1 = cfg.arena_radius, cfg.z_min, cfg.z_max

import mujoco

cam_config = {
    "distance": 5.2,
    "elevation": -25.0,
    "azimuth": -125.0,
    "lookat": np.array([0.0, 0.0, 1.0]),
}

def apply_cam(sim, cam_config):
    cam = sim.viewer.viewer.cam
    cam.type = mujoco.mjtCamera.mjCAMERA_FIXED if False else mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance = float(cam_config["distance"])
    cam.elevation = float(cam_config["elevation"])
    cam.azimuth = float(cam_config["azimuth"])
    cam.lookat[:] = np.asarray(cam_config["lookat"], dtype=np.float64)

def hide_floor(sim):
    gid = mujoco.mj_name2id(sim.mj_model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    if gid >= 0:
        sim.mj_model.geom_rgba[gid, 3] = 0.0  # fully transparent


from crazyflow.sim.visualize import change_material

def color_roles(sim, cfg):
    P = cfg.n_pursuers
    pursuers = np.arange(P)
    evader = np.array([cfg.evader_idx])

    # blue pursuers
    change_material(sim, "led_top", pursuers,
                    rgba=np.array([0.1, 0.35, 1.0, 1.0]), emission=1.0)
    change_material(sim, "led_bot", pursuers,
                    rgba=np.array([0.1, 0.35, 1.0, 1.0]), emission=1.0)

    # red evader
    change_material(sim, "led_top", evader,
                    rgba=np.array([1.0, 0.15, 0.15, 1.0]), emission=1.0)
    change_material(sim, "led_bot", evader,
                    rgba=np.array([1.0, 0.15, 0.15, 1.0]), emission=1.0)

from drague import rules
from crazyflow.sim.visualize import draw_line

def draw_track_ring(sim, evader_pos, radius, rgba, n=64):
    theta = np.linspace(0, 2 * np.pi, n, endpoint=True)
    c = np.asarray(evader_pos)
    pts = np.stack([
        c[0] + radius * np.cos(theta),
        c[1] + radius * np.sin(theta),
        np.full(n, c[2]),
    ], axis=1)
    draw_line(sim, pts, rgba=rgba, start_size=3.0, end_size=3.0)

def draw_arena(sim, cfg):
    r, z0, z1 = cfg.arena_radius, cfg.z_min, cfg.z_max # radius, minimum height, maximum height
    n = 128 # number of points on the circle
    theta = np.linspace(0, 2 * np.pi, n, endpoint=False) # angles of the points on the circle
    for t in theta: # draw the circle
        x, y = r * np.cos(t), r * np.sin(t)
        draw_capsule(
            sim, np.array([x, y, z0]), np.array([x, y, z1]),
            radius=0.02, rgba=np.array([0.3, 0.3, 0.3, 0.8]), cylinder=True,
        )
    for z in (z0, z1): # draw the top and bottom of the circle
        pts = np.stack([r * np.cos(theta), r * np.sin(theta), np.full(n, z)], axis=1)
        pts = np.concatenate([pts, pts[:1]], axis=0)
        draw_line(sim, pts, rgba=np.array([0.2, 0.2, 0.2, 1.0]), start_size=2.0, end_size=2.0)

def load_role(run_dir: Path):
    meta = json.loads((run_dir / "checkpoints" / "meta.json").read_text())
    cfg = GameConfig(n_pursuers=meta["n_pursuers"])
    env = TrackingEnv(cfg, n_worlds=1)  # point_mass is fine just to shape obs
    net = ActorCritic(hidden=meta["hidden"]) # initialize the network
    _, obs = env.reset(jax.random.PRNGKey(0)) # reset the environment and get the observations
    P = cfg.n_pursuers # number of pursuers
    p_tmpl = net.init(jax.random.PRNGKey(1), obs["self"][:, :P], obs["others"][:, :P]) # initialize the pursuer network
    e_tmpl = net.init(jax.random.PRNGKey(2), obs["self"][:, P:P+1], obs["others"][:, P:P+1]) # initialize the evader network
    pursuer = serialization.from_bytes(p_tmpl, (run_dir / "checkpoints" / "pursuer.msgpack").read_bytes()) # load the pursuer parameters
    evader = serialization.from_bytes(e_tmpl, (run_dir / "checkpoints" / "evader.msgpack").read_bytes()) # load the evader parameters
    return meta, net, pursuer, evader # return the meta data, network, pursuer parameters, and evader parameters

def make_act(env, net, pursuer_params, evader_params):
    P = env.cfg.n_pursuers

    def act(state):
        obs = env.observe(state)
        p = deterministic_role_actions(
            pursuer_params, net, obs["self"][:, :P], obs["others"][:, :P]
        )
        e = deterministic_role_actions(
            evader_params, net, obs["self"][:, P:P+1], obs["others"][:, P:P+1]
        )
        full = jnp.zeros((env.n_worlds, env.cfg.n_drones, 3))
        return full.at[:, :P].set(p).at[:, P:].set(e)

    return act

def play_episode(env, act, key, com_config, cfg, mode="view"):
    sim = env._sim
    state, _ = env.reset(key)
    done = False
    info = None
    frames = []
    render_mode = "human" if mode == "view" else "rgb_array"
    size = dict(width=1280, height=720) if mode == "video" else {}

    while not done:
        actions = act(state)
        key, subkey = jax.random.split(key)
        state, _, _, done, info = env.step(subkey, state, actions)
        done = bool(np.asarray(done)[0])

        sim.data = state["sim_data"]
        if sim.viewer is None:
            sim.render(mode=render_mode, cam_config=cam_config, **size)
        apply_cam(sim, cam_config)
        draw_arena(sim, cfg)

        # info is for the step you just took (before auto-reset); use it for HUD
        tracked_now = bool(np.asarray(info["tracked"])[0])
        steps = int(np.asarray(info["length_steps"])[0])
        tracked_steps = int(np.asarray(info["tracked_steps"])[0])
        t_s = steps * cfg.control_dt
        track_s = tracked_steps * cfg.control_dt
        frac = tracked_steps / cfg.max_steps

        # ring on the step's positions (info["pos"] avoids post-reset spawn flash)
        p = np.asarray(info["pos"][0])
        e = p[cfg.evader_idx]

        # color of the ring boundary the detect if tracked or not
        rgba = (np.array([0.2, 0.9, 0.3, 1.0]) if tracked_now
                else np.array([0.5, 0.5, 0.5, 0.35]))
        draw_track_ring(sim, e, cfg.tracking_radius, rgba)

        print(
            f"\r t={t_s:5.2f}s/{cfg.episode_seconds:.0f}s"
            f"  tracked={tracked_now}"
            f"  time_tracked={track_s:5.2f}s"
            f"  frac={frac:5.1%} (need ≥{cfg.win_tracked_fraction:.0%})",
            end="", flush=True,
        )
        apply_cam(sim, cam_config)
        frame = sim.render(mode=render_mode, **size)
        if mode == "video":
            frames.append(np.asarray(frame))

    print()
    return info, frames

def matchup_tag(pursuer_run: Path, evader_run: Path, seed: int):

    def bits(run: Path):
        meta = json.loads((run / "checkpoints" / "meta.json").read_text())
        method = meta.get("method", "unknown")

        label = run.parent.name
        return method, label

    
    p_method, p_label = bits(pursuer_run)
    e_method, e_label = bits(evader_run)
    
    if p_label == e_label:
        kind = "self" if p_method == e_method else "cross"
    else:
        kind = "cross" if p_method != e_method else "same_method"
    
    return f"{kind}_P-{p_label}_E-{e_label}_seed-{seed}"
 

def hold_viewer(env, cfg, cam_config):
    sim = env._sim
    try:
        while True:
            win = getattr(getattr(sim.viewer, "viewer", None), "window", None)
            if win is None or glfw.window_should_close(win):
                break
            apply_cam(sim, cam_config)
            draw_arena(sim, cfg)
            sim.render(cam_config=cam_config)
    finally:
        print("closing viewer")
        sim.close()
        print("viewer closed")


def main(cam_config=None):
    ap = argparse.ArgumentParser(description="Render a Crazyflow simulation")
    ap.add_argument("--seed", type=int, default=0, help="Seed for the episode reset")
    ap.add_argument("--pursuer-run", required=True, help="Path to a timestamped pursuer run folder containing checkpoints/")
    ap.add_argument("--evader-run", required=True, help="Path to a timestamped evader run folder containing checkpoints/")
    ap.add_argument("--out", default=None, help="mp4 path (default: results/renders/<matchup>.mp4)")
    ap.add_argument("--mode", default="video", choices=["video", "view"], help="Mode to run the simulation in")

    args = ap.parse_args()

    p_run, e_run = Path(args.pursuer_run), Path(args.evader_run)

    p_meta, net, p_params, _ = load_role(Path(args.pursuer_run))
    e_meta, _, _, e_params = load_role(Path(args.evader_run))
    assert p_meta["n_pursuers"] == e_meta["n_pursuers"]
    print("pursuer", p_meta.get("method"), p_meta.get("backend"))
    print("evader", e_meta.get("method"), e_meta.get("backend"))

    cfg = GameConfig(n_pursuers=p_meta["n_pursuers"])
    env = TrackingEnv(cfg, backend="crazyflow", n_worlds=1, device="cpu")
    color_roles(env._sim, cfg)
    color_roles(env._sim, cfg)
    hide_floor(env._sim)
    act = make_act(env, net, p_params, e_params)

    key = jax.random.PRNGKey(args.seed)
    info, frames = play_episode(env, act, key, cam_config, cfg, mode=args.mode)
    print(
        "outcome", int(np.asarray(info["outcome_code"])[0]),
        "tracked", float(np.asarray(info["tracked_fraction"])[0]),
    )

    if args.mode == "view":
        hold_viewer(env, cfg, cam_config)

    else: # video mode
        out = Path(args.out) if args.out else Path("results/renders") / f"{matchup_tag(p_run, e_run, args.seed)}.mp4"
        out.parent.mkdir(parents=True, exist_ok=True)
        fps = int(round(1.0 / cfg.control_dt))
        imageio.mimsave(out, frames, fps=fps)
        print(f"Saved video to {out}")
        env._sim.close()
        
if __name__ == "__main__":
    main(cam_config=cam_config)