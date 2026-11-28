"""NumPy motion references and orientation helpers without the policy runtime."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from supermimic.data.schema import open_motion


def rotation(q_wxyz: np.ndarray) -> Rotation:
    return Rotation.from_quat(np.asarray(q_wxyz)[..., [1, 2, 3, 0]])


def gravity(q_wxyz: np.ndarray) -> np.ndarray:
    return rotation(q_wxyz).apply((0.0, 0.0, -1.0), inverse=True)


def heading_error(actual_wxyz: np.ndarray, reference_wxyz: np.ndarray) -> np.ndarray:
    """Signed actual-minus-reference yaw error, wrapped to [-pi, pi]."""

    def yaw(q):
        w, x, y, z = np.moveaxis(np.asarray(q), -1, 0)
        return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

    delta = yaw(actual_wxyz) - yaw(reference_wxyz)
    return np.arctan2(np.sin(delta), np.cos(delta))


class MotionReference:
    def __init__(self, path: Path, default_q: np.ndarray):
        with open_motion(path) as (data, info):
            self.info = info
            self.body_names = info["body_names"].copy()
            root = self.body_names.index("pelvis")
            anchor = self.body_names.index("torso_link")
            self.q = np.ascontiguousarray(data["joint_pos"])
            self.qd = np.ascontiguousarray(data["joint_vel"])
            bodies = [root, anchor]
            positions = data["body_pos_w"][:, bodies].swapaxes(0, 1)
            quaternions = data["body_quat_w"][:, bodies].swapaxes(0, 1)
            self.root_pos, self.anchor_pos = map(np.ascontiguousarray, positions)
            self.root_quat, self.anchor_quat = map(np.ascontiguousarray, quaternions)
            self.root_lin = data["body_lin_vel_w"][:, root].copy()
            self.root_ang = data["body_ang_vel_w"][:, root].copy()
        self.frames = len(self.q)
        r = rotation(self.root_quat)
        # Same yaw extraction as yaw_quat: preserve heading, discard pitch/roll.
        w, x, y, z = self.root_quat.T
        yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        zeros = np.zeros_like(yaw)
        heading = Rotation.from_quat(
            np.stack([zeros, zeros, np.sin(yaw / 2), np.cos(yaw / 2)], axis=-1)
        )
        root_gravity = gravity(self.root_quat)
        self.root_gravity_z = root_gravity[:, 2].copy()
        self.features = np.concatenate(
            [
                self.q - default_q,
                self.qd,
                root_gravity,
                r.inv().apply(self.root_ang),
                heading.inv().apply(self.root_lin),
                self.root_pos[:, 2:3],
            ],
            axis=1,
        ).astype(np.float32)

    def goal(self, frame: int, future_frames: int) -> np.ndarray:
        indices = np.minimum(np.arange(future_frames) + frame, self.frames - 1)
        return self.features[indices].reshape(-1)
