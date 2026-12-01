"""Physics backends.

Both backends take a policy action of shape (W, D, 3) in [-1, 1]: a desired acceleration
direction and magnitude, scaled by each drone's max acceleration.

- `point_mass`: double-integrator drones. `step` returns the next position and velocity.
- `crazyflow`: Crazyflie state control and so_rpy dynamics. `build_sim` allocates the
  simulator; `step` and `reset_worlds` are pure functions of its `SimData` pytree.
"""
