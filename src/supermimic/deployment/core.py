"""CPU policy input and command construction; independent of the mjlab runtime."""

from __future__ import annotations

import hashlib
import os
from io import BytesIO
from pathlib import Path

import numpy as np
import torch

from supermimic.artifacts import sha256, snapshot_file
from supermimic.deployment.evidence import read_json_evidence
from supermimic.deployment.reference import MotionReference as MotionReference
from supermimic.deployment.reference import gravity as gravity
from supermimic.deployment.reference import heading_error as heading_error
from supermimic.deployment.reference import rotation as rotation
from supermimic.deployment.validation import validate_contract
from supermimic.interfaces import ACT_DIM, OBS_DIM, OBS_OFFSETS


class ObservationHistory:
    def __init__(self, length: int):
        if length < 1:
            raise ValueError("History length must be positive")
        self.length = length
        self.frames = None

    def reset(self) -> None:
        self.frames = None

    def append(self, observation: np.ndarray) -> np.ndarray:
        value = np.asarray(observation, dtype=np.float32)
        if value.shape != (OBS_DIM,) or not np.isfinite(value).all():
            raise ValueError("Expected a finite 93-dimensional observation")
        if self.frames is None:
            self.frames = np.repeat(value[None], self.length, axis=0)
        else:
            self.frames[:-1] = self.frames[1:]
            self.frames[-1] = value
        offsets = OBS_OFFSETS
        return np.concatenate(
            [
                self.frames[:, a:b].reshape(-1)
                for a, b in zip(offsets[:-1], offsets[1:], strict=True)
            ]
        )


class PolicyRunner:
    def __init__(self, bundle: Path, *, _model_snapshot: Path | None = None):
        self.contract, self.contract_sha256 = read_json_evidence(bundle / "contract.json")
        c = self.contract
        validate_contract(c)
        policy_sha256 = c["files"]["policy.ts"]
        with (bundle / "policy.ts").open("rb", buffering=0) as source:
            size = os.fstat(source.fileno()).st_size
            # Check the archive before allocating its bytes. Read from the
            # same descriptor and verify the exact bytes passed to TorchScript.
            if hashlib.file_digest(source, "sha256").hexdigest() != policy_sha256:
                raise ValueError("Bundle hash mismatch: policy.ts")
            source.seek(0)
            policy = source.read(size)
            if hashlib.sha256(policy).hexdigest() != policy_sha256:
                raise ValueError("Bundle policy changed in place during loading")
        model_path = bundle / "model.mjb"
        model_sha256 = c["files"]["model.mjb"]
        if _model_snapshot is None:
            if sha256(model_path) != model_sha256:
                raise ValueError("Bundle hash mismatch: model.mjb")
        else:
            snapshot_file(model_path, _model_snapshot, expected_sha256=model_sha256)
        torch.set_num_threads(1)
        self.actor = torch.jit.load(BytesIO(policy), map_location="cpu").eval()
        self.history = ObservationHistory(c["history"])
        self.default_q = np.array(c["default_joint_pos"], dtype=np.float32)
        self.scale = np.array(c["action_scale"], dtype=np.float32)
        self.previous_action = np.zeros(ACT_DIM, dtype=np.float32)

    def reset(self) -> None:
        self.history.reset()
        self.previous_action.fill(0)

    def act(
        self,
        q: np.ndarray,
        qd: np.ndarray,
        root_quat: np.ndarray,
        angular_velocity_body: np.ndarray,
        goal: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        return self._act_with_gravity(q, qd, gravity(root_quat), angular_velocity_body, goal)

    @torch.inference_mode()
    def _act_with_gravity(
        self,
        q: np.ndarray,
        qd: np.ndarray,
        projected_gravity: np.ndarray,
        angular_velocity_body: np.ndarray,
        goal: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        observation = np.concatenate(
            [
                q - self.default_q,
                qd,
                angular_velocity_body,
                projected_gravity,
                self.previous_action,
            ]
        )
        history = self.history.append(observation)
        goal = np.asarray(goal, dtype=np.float32)
        if goal.shape != (self.contract["goal_dim"],) or not np.isfinite(goal).all():
            raise ValueError("Invalid policy goal")
        action = (
            self.actor(torch.from_numpy(history)[None], torch.from_numpy(goal)[None])[0]
            .numpy()
            .copy()
        )
        if action.shape != (ACT_DIM,) or not np.isfinite(action).all():
            raise ValueError("Policy returned invalid actions")
        self.previous_action[:] = action
        return action, self.default_q + self.scale * action
