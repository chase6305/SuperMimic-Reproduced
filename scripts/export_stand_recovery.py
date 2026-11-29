"""Export the independently evaluated G1 standing recovery policy for CPU MuJoCo."""

from __future__ import annotations

import argparse
import os
from contextlib import suppress
from pathlib import Path
from tempfile import TemporaryDirectory

SIGNALS = ("gravity_xy_norm", "roll_pitch_angular_velocity_norm_rad_s", "planar_anchor_error_m")
LOWER_BOUNDS = (0.09, 1.573, 0.064)
BLEND_WIDTHS = (0.05, 0.55, 0.085)


def recovery_actor(primary, secondary, contract):
    import torch
    from torch import nn

    from supermimic.interfaces import OBS_OFFSETS

    layers = list(primary.decoder.mlp.net.children())
    history = contract["history"]
    omega_end = history * OBS_OFFSETS[3]
    gravity_end = history * OBS_OFFSETS[4]

    class StandingRecovery(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = primary.encoders["motion"]
            self.backbone = nn.Sequential(*layers[:-1])
            self.primary = layers[-1]
            self.recovery = secondary.decoder.mlp.net[-1]
            self.register_buffer("scale", primary.decoder.scale)
            self.register_buffer("floor", torch.tensor(LOWER_BOUNDS, dtype=torch.float32))
            self.register_buffer("width", torch.tensor(BLEND_WIDTHS, dtype=torch.float32))

        def forward(self, observations, goal):
            signals = torch.stack(
                (
                    observations[..., gravity_end - 3 : gravity_end - 1].norm(dim=-1),
                    observations[..., omega_end - 3 : omega_end - 1].norm(dim=-1),
                    goal[..., -9:-7].norm(dim=-1),
                ),
                dim=-1,
            )
            hidden = self.backbone(torch.cat((self.encoder(goal), observations * self.scale), -1))
            nominal = self.primary(hidden).clamp(-8, 8)
            recovery = self.recovery(hidden).clamp(-8, 8)
            blend = ((signals - self.floor) / self.width).clamp(0, 1).amax(-1, keepdim=True)
            return torch.where(blend > 0, nominal + (recovery - nominal) * blend, nominal)

    return StandingRecovery().eval()


def export(base_bundle: Path, base_checkpoint: Path, recovery_checkpoint: Path, output: Path):
    import torch

    from supermimic.artifacts import sha256, snapshot_file, write_json
    from supermimic.checkpoints import policy_from_checkpoint, read_checkpoint, write_checkpoint
    from supermimic.deployment.core import PolicyRunner
    from supermimic.deployment.validation import validate_contract

    output = output.expanduser().absolute()
    if os.path.lexists(output):
        raise FileExistsError(output)
    torch.set_num_threads(1)
    runner = PolicyRunner(base_bundle)
    contract = runner.contract
    nominal, recovery = (
        read_checkpoint(path, mmap=True, fingerprint=True)
        for path in (base_checkpoint, recovery_checkpoint)
    )
    if nominal.sha256 != contract["checkpoint_sha256"]:
        raise ValueError("The base checkpoint fingerprint differs from the base bundle")
    if nominal.data["control_contract"] != recovery.data["control_contract"]:
        raise ValueError("The checkpoints require different robot control contracts")
    primary, secondary = (
        policy_from_checkpoint(checkpoint.data) for checkpoint in (nominal, recovery)
    )
    if (
        primary.cfg != secondary.cfg
        or primary.cfg.history != contract["history"]
        or primary.cfg.goal_dim != contract["goal_dim"]
        or primary.cfg.action_clip != 8
        or not contract["anchor_obs"]
    ):
        raise ValueError("Expected matching anchor-conditioned actors with action clipping at ±8")
    source, alternate = nominal.data["policy"], recovery.data["policy"]
    last = f"decoder.mlp.net.{len(primary.decoder.mlp.net) - 1}"
    changed = {key for key in source if not torch.equal(source[key], alternate[key])}
    if frozen_changes := changed.difference({f"{last}.weight", f"{last}.bias"}):
        raise ValueError(
            f"The recovery checkpoint changes frozen parameters {sorted(frozen_changes)}"
        )
    if not changed:
        raise ValueError("The recovery checkpoint must contain a different final decoder layer")

    model = recovery_actor(primary, secondary, contract)
    observations = torch.zeros(1, contract["observation_dim"])
    goal = torch.zeros(1, contract["goal_dim"])
    with torch.inference_mode():
        actor = torch.jit.freeze(torch.jit.trace(model, (observations, goal)))
        torch.testing.assert_close(
            actor(observations, goal), runner.actor(observations, goal), rtol=0, atol=0
        )
        generator = torch.Generator().manual_seed(1164)
        noisy_observations = torch.randn(11, observations.shape[1], generator=generator)
        noisy_goals = torch.randn(11, goal.shape[1], generator=generator)
        torch.testing.assert_close(
            actor(noisy_observations, noisy_goals),
            model(noisy_observations, noisy_goals),
            rtol=1e-6,
            atol=1e-6,
        )

    evidence = {
        "base_checkpoint_sha256": nominal.sha256,
        "recovery_checkpoint_sha256": recovery.sha256,
        "mode": "smooth",
        "gate_signals": SIGNALS,
        "lower_bounds": LOWER_BOUNDS,
        "interval_width": BLEND_WIDTHS,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".stand-recovery-", dir=output.parent) as temporary:
        package = Path(temporary) / "output"
        bundle = package / "bundle"
        bundle.mkdir(parents=True)
        weights = package / "source-heads.pt"
        write_checkpoint(
            weights,
            {
                "nominal_policy": source,
                "recovery_policy": alternate,
                "config": nominal.data["config"],
                "control_contract": nominal.data["control_contract"],
                **evidence,
            },
        )
        for name, digest in contract["files"].items():
            if not name or Path(name).name != name or name in (".", ".."):
                raise ValueError("Bundled filenames must be direct children")
            if name != "policy.ts":
                snapshot_file(base_bundle / name, bundle / name, expected_sha256=digest)
        actor.save(str(bundle / "policy.ts"))
        contract["files"]["policy.ts"] = sha256(bundle / "policy.ts")
        contract["checkpoint_sha256"] = sha256(weights)
        contract["standing_recovery_head"] = evidence
        validate_contract(contract)
        write_json(bundle / "contract.json", contract)
        output.mkdir()
        try:
            os.replace(package, output)
        except BaseException:
            with suppress(OSError):
                output.rmdir()
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-bundle", type=Path, required=True)
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--recovery-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if os.path.lexists(args.output.expanduser()):
        parser.error(f"Output already exists at {args.output}")

    from supermimic.cpu_resources import cpu_guard
    from supermimic.resources import ResourceLimits

    with cpu_guard(args.output, limits=ResourceLimits(max_rss_gib=2)):
        export(args.base_bundle, args.base_checkpoint, args.recovery_checkpoint, args.output)


if __name__ == "__main__":
    main()
