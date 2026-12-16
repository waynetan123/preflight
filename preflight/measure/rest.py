"""When the scene is at rest. The rollout runs on until it is, and the comes_to_rest check reads the same test.

    moving = Moving(model)
    pose = moving.pose(data)                    # where each body that can move is
    moved = moving.moved(pose, moving.pose(other))   # how far a point of each body moved between the two, m

The scene is at rest when no point of any body that can move (the robot and the free objects) moved more than
REST_MOVE_M in the last REST_HOLD_S. The test uses distance, not speed: an object that the robot pushes against
the table shakes in place at a few cm/s, but its state does not change. A bouncing object is slow at the top of
each bounce, but it moves far in REST_HOLD_S.
"""

from __future__ import annotations

from collections import deque

import mujoco
import numpy as np

REST_MOVE_M = 0.005
REST_HOLD_S = 0.5

Pose = tuple[np.ndarray, np.ndarray]  # (B, 3) positions and (B, 4) quaternions (w x y z)


class Moving:
    """The bodies that are not fixed to the world, and how far a point of each one moves between two poses: the
    shift of its origin plus its turn times its radius, so that a body that turns in place counts as moving."""

    def __init__(self, model: mujoco.MjModel) -> None:
        self.bodies = np.flatnonzero(model.body_weldid != 0)
        self.names = tuple(model.body(b).name for b in self.bodies)
        reach = np.linalg.norm(model.geom_pos, axis=1) + model.geom_rbound  # from the body origin, per geom
        self._radius = np.array([reach[model.geom_bodyid == b].max(initial=0.0) for b in self.bodies])

    def pose(self, data: mujoco.MjData) -> Pose:
        return data.xpos[self.bodies].copy(), data.xquat[self.bodies].copy()

    def moved(self, a: Pose, b: Pose) -> np.ndarray:
        turn = 2 * np.arccos(np.clip(np.abs((a[1] * b[1]).sum(axis=1)), 0.0, 1.0))  # radians
        return np.linalg.norm(b[0] - a[0], axis=1) + turn * self._radius


class RestWatch:
    """Follows a rollout after its motion ends. `at_rest` is True once the last REST_HOLD_S after the motion has no
    move over REST_MOVE_M."""

    def __init__(self, model: mujoco.MjModel, start_s: float, every: int = 5) -> None:
        self._moving = Moving(model)
        self._start_s = start_s
        self._every = every
        self._steps = 0
        self._window: deque[tuple[float, Pose]] = deque()
        self.at_rest = False

    def step(self, t: float, data: mujoco.MjData) -> None:
        self._steps += 1
        if t < self._start_s - 1e-9 or self._steps % self._every:
            return
        now = self._moving.pose(data)
        self._window.append((t, now))
        while t - self._window[0][0] > REST_HOLD_S + 1e-9:
            self._window.popleft()
        full = t - self._window[0][0] >= REST_HOLD_S - 1e-9
        self.at_rest = full and all(self._moving.moved(p, now).max(initial=0.0) <= REST_MOVE_M
                                    for _, p in self._window)
