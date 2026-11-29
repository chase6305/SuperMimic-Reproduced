"""Create a short G1 reference with a perturbation applied to its initial frame."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from tempfile import TemporaryDirectory

FRAME_FIELDS = (
    "joint_pos",
    "joint_vel",
    "body_pos_w",
    "body_quat_w",
    "body_lin_vel_w",
    "body_ang_vel_w",
)


def prepare(source: Path, output: Path, steps: int, initialization: list[float]) -> None:
    import numpy as np
    from scipy.spatial.transform import Rotation

    from supermimic.data.schema import open_motion, validate_motion
    from supermimic.interfaces import ROOT_BODY

    with open_motion(source) as (archive, info):
        if not 1 <= steps < info["frames"]:
            raise ValueError(f"Steps must be in [1, {info['frames'] - 1}]")
        reference = {}
        for name in archive.files:
            array = archive[name]
            reference[name] = array[: steps + 1].copy() if name in FRAME_FIELDS else array

    if any(initialization):
        for name in FRAME_FIELDS[2:]:
            if reference[name].dtype.kind == "i":
                reference[name] = reference[name].astype(np.float64)
        x, y, z, vx, vy, pitch, roll = initialization
        transform = Rotation.from_euler("yx", [pitch, roll], degrees=True)
        root = info["body_names"].index(ROOT_BODY)
        position = reference["body_pos_w"][0]
        origin = position[root]
        position[:] = transform.apply(position - origin) + origin + [x, y, z]
        quaternion = reference["body_quat_w"][0]
        rotated = transform * Rotation.from_quat(quaternion[:, [1, 2, 3, 0]])
        quaternion[:] = rotated.as_quat()[:, [3, 0, 1, 2]]
        linear = reference["body_lin_vel_w"][0]
        linear[:] = transform.apply(linear) + [vx, vy, 0]
        angular = reference["body_ang_vel_w"][0]
        angular[:] = transform.apply(angular)

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".stand-perturbation-", dir=output.parent) as temporary:
        staged = Path(temporary) / "reference.npz"
        np.savez(staged, **reference)
        validate_motion(staged)
        output.hardlink_to(staged)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument(
        "--initialization",
        type=float,
        metavar=("X_M", "Y_M", "Z_M", "VX_M_S", "VY_M_S", "PITCH_DEG", "ROLL_DEG"),
        nargs=7,
        required=True,
    )
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        parser.error(f"Output already exists at {args.output}")
    if not all(math.isfinite(value) for value in args.initialization):
        parser.error("Initialization values must be finite")
    prepare(args.source, args.output, args.steps, args.initialization)


if __name__ == "__main__":
    main()
