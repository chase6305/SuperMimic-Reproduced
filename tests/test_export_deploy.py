"""Small synthetic actor: package, reload, physical rollout and failure provenance."""

import hashlib
import importlib
import json
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_deployment import make_motion

import supermimic
import supermimic.deployment.mujoco as runtime
from supermimic.artifacts import sha256
from supermimic.deployment.core import PolicyRunner
from supermimic.deployment.export import export_policy
from supermimic.deployment.mujoco import deploy
from supermimic.policy.nets import Policy, PolicyCfg


def test_export_reload_and_physical_rollout(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    torch.manual_seed(4)
    pcfg = PolicyCfg(encoder_hidden=(16, 8), decoder_hidden=(16, 8))
    actor = Policy(pcfg).eval()
    checkpoint = tmp_path / "test.pt"
    torch.save(
        {
            "iteration": 0,
            "policy": actor.state_dict(),
            "config": {"policy": asdict(pcfg), "env": {"future_frames": 10, "anchor_obs": False}},
        },
        checkpoint,
    )
    bundle = tmp_path / "export"
    with monkeypatch.context() as patch:
        patch.setattr(
            runtime.mujoco, "mj_saveModel", lambda model, path: Path(path).write_bytes(b"partial")
        )
        with pytest.raises(OSError, match="incomplete binary model"):
            export_policy(checkpoint, bundle)
    assert not bundle.exists()
    contract = export_policy(checkpoint, bundle)
    contract_path = bundle / "contract.json"
    original_contract = contract_path.read_bytes()
    original_contract_hash = sha256(contract_path)
    assert contract["export_parity_max_abs_error"] < 1e-6
    assert (bundle / "Unitree-BSD-3-Clause.txt").is_file()
    assert contract["hardware_validated"] is False
    runner = PolicyRunner(bundle)
    q = np.array(contract["default_joint_pos"], dtype=np.float32)
    goal = np.zeros(680, dtype=np.float32)
    action, target = runner.act(q, np.zeros(29), np.array([1.0, 0.0, 0.0, 0.0]), np.zeros(3), goal)
    assert action.shape == target.shape == (29,) and np.isfinite(target).all()
    motion = tmp_path / "test-motion.npz"
    make_motion(motion)
    original_motion = tmp_path / "original-motion.npz"
    original_motion.write_bytes(motion.read_bytes())
    original_motion_hash = sha256(motion)
    replacement = tmp_path / "replacement.npz"
    with np.load(motion, allow_pickle=False) as data:
        arrays = {}
        for name in data.files:
            value = data[name]
            arrays[name] = value[:7].copy() if value.ndim and value.shape[0] == 20 else value.copy()
    np.savez(replacement, **arrays)
    replacement_contract = tmp_path / "replacement-contract.json"
    replacement_contract.write_text(json.dumps({**contract, "revision": "after load"}))
    original_snapshot = runtime.snapshot_file
    original_reference = runtime.MotionReference
    scoring = importlib.import_module("supermimic.deployment.tracking_metrics")
    original_tracking = scoring.tracking_metrics
    snapshots, references, tracked = [], [], []

    def copy_then_publish(source, destination, **kwargs):
        digest = original_snapshot(source, destination, **kwargs)
        assert Path(source) == motion
        snapshots.append(Path(destination))
        replacement.replace(motion)
        replacement_contract.replace(contract_path)
        return digest

    def read_pinned_reference(path, default_q):
        references.append(Path(path))
        assert Path(path) == snapshots[0]
        assert sha256(path) == original_motion_hash
        reference = original_reference(path, default_q)
        assert reference.frames == 20
        return reference

    def score_pinned_motion(states, actions, frames, motion, contract):
        tracked.append(Path(motion))
        assert Path(motion) == snapshots[0]
        assert sha256(motion) == original_motion_hash
        with np.load(motion, allow_pickle=False) as data:
            assert data["joint_pos"].shape == (20, 29)
        return original_tracking(states, actions, frames, motion, contract)

    monkeypatch.setattr(runtime, "snapshot_file", copy_then_publish)
    monkeypatch.setattr(runtime, "MotionReference", read_pinned_reference)
    monkeypatch.setattr(scoring, "tracking_metrics", score_pinned_motion)

    policy_path = bundle / "policy.ts"
    model_path = bundle / "model.mjb"
    policy_copy = tmp_path / "original-policy.ts"
    model_copy = tmp_path / "original-model.mjb"
    original_policy_loader = torch.jit.load
    original_model_loader = runtime.mujoco.MjModel.from_binary_path

    def replace_path(path):
        replacement = tmp_path / ("published-" + path.name)
        replacement.write_bytes(b"next export")
        replacement.replace(path)

    def load_policy(stream, **kwargs):
        replace_path(policy_path)
        return original_policy_loader(stream, **kwargs)

    def load_model(path):
        assert Path(path) != model_path
        assert sha256(path) == contract["files"]["model.mjb"]
        replace_path(model_path)
        return original_model_loader(path)

    for path, backup in ((policy_path, policy_copy), (model_path, model_copy)):
        backup.hardlink_to(path)
    monkeypatch.setattr(torch.jit, "load", load_policy)
    monkeypatch.setattr(runtime.mujoco.MjModel, "from_binary_path", load_model)
    result = deploy(bundle, motion, tmp_path / "rollout", steps=4)
    monkeypatch.setattr(torch.jit, "load", original_policy_loader)
    monkeypatch.setattr(runtime.mujoco.MjModel, "from_binary_path", original_model_loader)
    for path, backup in ((policy_path, policy_copy), (model_path, model_copy)):
        assert path.read_bytes() == b"next export"
        backup.replace(path)
    assert result["status"] == "complete" and result["hardware_deployed"] is False
    assert result["steps"] == 4 and result["contacts"]["physics_substeps"] == 16
    assert result["motion_sha256"] == original_motion_hash != sha256(motion)
    assert result["contract_sha256"] == original_contract_hash != sha256(contract_path)
    with np.load(motion, allow_pickle=False) as data:
        assert data["joint_pos"].shape == (7, 29)
    assert len(snapshots) == 1 and references == tracked == snapshots
    assert not snapshots[0].exists() and not snapshots[0].parent.exists()
    assert set(result["implementation_sha256"]) == {"mujoco.py", "core.py", "metrics.py"}
    package = Path(supermimic.__file__).parent
    package_sources = result["implementation_package_sha256"]
    for name in (
        "deployment/reference.py",
        "deployment/tracking_metrics.py",
        "deployment/validation.py",
        "deployment/assessment.py",
        "deployment/evidence.py",
        "deployment/trajectory.py",
        "numpy_io.py",
        "interfaces.py",
    ):
        assert package_sources[name] == sha256(package / name)
    with np.load(tmp_path / "rollout/trajectory.npz") as data:
        assert data["states"].shape == (5, 71)
        assert data["physical_contacts"].shape == (16, 13)
        assert np.isfinite(data["physical_contacts"]).all()
    from supermimic.deployment.assessment import open_assessment_inputs

    contract_path.write_bytes(original_contract)
    with open_assessment_inputs(
        bundle, original_motion, tmp_path / "rollout", tmp_path / "assessment.json"
    ) as inputs:
        assert inputs.trajectory.contact_layout_verified is True
        assert inputs.trajectory.states.shape == (5, 71)
        assert inputs.trajectory.arrays["actions"].shape == (4, 29)
        assert inputs.motion_frames == 20
        assert inputs.completed_motion is False
        assert inputs.evidence["artifact_identity"]["status"] == "verified"
        model = runtime.mujoco.MjModel.from_binary_path(str(inputs.model_path))
        assert model.nq + model.nv == inputs.trajectory.states.shape[1]
        assessment_paths = (inputs.motion_path, inputs.model_path)
        assessment_directory = inputs.model_path.parent
    assert all(not path.exists() for path in assessment_paths)
    assert not assessment_directory.exists()
    original_digest = hashlib.file_digest

    def fingerprint_then_rewrite(source, *args, **kwargs):
        digest = original_digest(source, *args, **kwargs)
        assert Path(source.name) == policy_path
        with policy_path.open("r+b") as stream:
            stream.write(b"changed")
        return digest

    with monkeypatch.context() as patch:
        patch.setattr(hashlib, "file_digest", fingerprint_then_rewrite)
        with pytest.raises(ValueError, match="policy changed in place"):
            PolicyRunner(bundle)
    with pytest.raises(ValueError, match="hash mismatch"):
        PolicyRunner(bundle)


def test_cli_export_failure_can_retry_without_replacing_the_resource_report(tmp_path, monkeypatch):
    from supermimic.cli import main

    exporter = importlib.import_module("supermimic.deployment.export")
    bundle = tmp_path / "export"
    report = bundle.with_suffix(".resources.json")
    args = ["export", "--checkpoint", str(tmp_path / "input.pt"), "--output", str(bundle)]
    checkpoint = None

    def build_partial(archive, staged):
        nonlocal checkpoint
        checkpoint = archive
        assert tuple(bundle.iterdir()) == ()
        staged.mkdir()
        (staged / "policy.ts").write_bytes(b"incomplete policy")
        raise OSError("simulated model write failure")

    monkeypatch.setattr(exporter, "_build_policy_bundle", build_partial)
    assert main(args) == 2
    assert checkpoint == tmp_path / "input.pt"
    assert not bundle.exists()
    assert not tuple(tmp_path.glob(".supermimic-export-*"))
    assert json.loads(report.read_text())["status"] == "failed"
    failed_report = report.read_bytes()

    def build_complete(archive, staged):
        assert archive == checkpoint
        assert tuple(bundle.iterdir()) == ()
        assert main(args) == 2
        assert report.read_bytes() == failed_report
        staged.mkdir()
        (staged / "contract.json").write_text("{}")
        return {}

    monkeypatch.setattr(exporter, "_build_policy_bundle", build_complete)
    assert main(args) == 0
    assert tuple(bundle.iterdir()) == (bundle / "contract.json",)
    assert not tuple(tmp_path.glob(".supermimic-export-*"))
    assert json.loads(report.read_text())["status"] == "complete"
    complete_report = report.read_bytes()
    assert main(args) == 2
    assert report.read_bytes() == complete_report


def test_cli_deploy_reserves_output_before_recording_resources(tmp_path, monkeypatch):
    from supermimic.cli import main

    output = tmp_path / "nested/rollout"
    resources = output.with_suffix(".resources.json")
    args = [
        "deploy", "--bundle", str(tmp_path / "bundle"), "--motion", str(tmp_path / "motion.npz"),
        "--output", str(output),
    ]

    def fail_validation(bundle, motion, destination, steps, viewer, *, _output_reserved):
        assert _output_reserved and destination == output
        assert tuple(output.iterdir()) == ()
        raise OSError("validation failed before rollout")

    monkeypatch.setattr(runtime, "deploy", fail_validation)
    assert main(args) == 2
    assert not output.exists()
    initial_report = resources.read_bytes()
    assert json.loads(initial_report)["status"] == "failed"

    def interrupted_rollout(bundle, motion, destination, steps, viewer, *, _output_reserved):
        assert _output_reserved and destination == output
        assert main(args) == 2
        assert resources.read_bytes() == initial_report
        (destination / "result.json").write_text('{"status":"aborted","steps":3}')
        raise OSError("rollout stopped after recording")

    monkeypatch.setattr(runtime, "deploy", interrupted_rollout)
    assert main(args) == 2
    result = output / "result.json"
    assert json.loads(result.read_bytes()) == {"status": "aborted", "steps": 3}
    completed_report = resources.read_bytes()
    assert "rollout stopped after recording" in json.loads(completed_report)["error"]
    assert main(args) == 2
    assert result.is_file() and resources.read_bytes() == completed_report


def test_public_deploy_removes_private_motion_when_consumer_fails(tmp_path, monkeypatch):
    motion = tmp_path / "motion.npz"
    make_motion(motion)
    original = motion.read_bytes()
    replacement = tmp_path / "replacement.npz"
    replacement.write_bytes(b"new publication")
    output = tmp_path / "not-created/rollout"
    model = object()
    runner = SimpleNamespace(contract={"packages": {"mujoco": "test-version"}})
    fake_mujoco = SimpleNamespace(
        __version__="test-version",
        MjModel=SimpleNamespace(from_binary_path=lambda path: model),
    )
    monkeypatch.setattr(runtime, "mujoco", fake_mujoco)

    def fake_runner(bundle, *, _model_snapshot):
        _model_snapshot.touch()
        return runner

    monkeypatch.setattr(runtime, "PolicyRunner", fake_runner)
    monkeypatch.setattr(runtime, "validate_model_contract", lambda model, contract: None)
    validate_headers = runtime.validate_motion_headers

    def replace_after_validation(stream, path):
        validate_headers(stream, path)
        replacement.replace(path)

    monkeypatch.setattr(runtime, "validate_motion_headers", replace_after_validation)
    snapshots = []

    def fail_after_snapshot(
        actual_runner, actual_model, pinned_motion, motion_sha256, actual_output, steps, viewer,
        *, _output_reserved,
    ):
        assert _output_reserved is False
        assert actual_runner is runner and actual_model is model
        assert motion_sha256 == hashlib.sha256(original).hexdigest()
        assert actual_output == output and steps == 4 and viewer is False
        snapshots.append(Path(pinned_motion))
        assert Path(pinned_motion) != motion
        assert Path(pinned_motion).read_bytes() == original
        assert motion.read_bytes() == b"new publication"
        raise RuntimeError("consumer failed")

    monkeypatch.setattr(runtime, "_deploy", fail_after_snapshot)
    with pytest.raises(RuntimeError, match="consumer failed"):
        runtime.deploy(tmp_path / "bundle", motion, output, steps=4)

    assert len(snapshots) == 1
    assert not snapshots[0].exists() and not snapshots[0].parent.exists()
    assert not output.parent.exists()


def test_atomic_checkpoint_publication_cannot_change_export_provenance(tmp_path, monkeypatch):
    pcfg = PolicyCfg(encoder_hidden=(8,), decoder_hidden=(8,))
    actor = Policy(pcfg)
    checkpoint = tmp_path / "latest.pt"
    torch.save(
        {
            "iteration": 12,
            "policy": actor.state_dict(),
            "config": {"policy": asdict(pcfg), "env": {"future_frames": 10}},
        },
        checkpoint,
    )
    expected = sha256(checkpoint)
    original_load = torch.load

    def load_and_publish(stream, **kwargs):
        loaded = original_load(stream, **kwargs)
        replacement = tmp_path / "replacement.pt"
        replacement.write_bytes(b"new checkpoint published concurrently")
        replacement.replace(Path(stream.name))
        return loaded

    monkeypatch.setattr(torch, "load", load_and_publish)
    contract = export_policy(checkpoint, tmp_path / "export")
    assert contract["checkpoint_sha256"] == expected
    assert contract["checkpoint_sha256"] != sha256(checkpoint)
    assert contract["checkpoint_iteration"] == 12


def test_contact_rows_accumulate_in_native_order_and_clear_previous_sample(monkeypatch):
    frames = np.tile(np.eye(3).reshape(1, 9), (5, 1))
    frames[1] = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]).ravel()
    contacts = SimpleNamespace(
        geom=np.array([[5, 2], [3, 5], [5, -1], [5, 7], [2, 3]]),
        frame=frames,
        dist=np.array([0.0, 0.0, -0.02, -0.03, -1.0]),
    )
    data = SimpleNamespace(time=0.02, ncon=5, contact=contacts)
    applied = [(1, 2, 3), (4, 5, 6), (0, 0, 0.002), (0, 0, 0.0005)]
    calls = []

    def contact_force(model, current, index, out):
        assert current is data
        calls.append(index)
        out[:3] = applied[index]
        out[3:] = 0

    monkeypatch.setattr(runtime.mujoco, "mj_contactForce", contact_force)
    row, scratch = np.empty(13), runtime._ContactBatch()
    runtime._record_contact_row(None, data, {5}, {2: 0, 3: 1}, scratch, row)

    assert calls == [0, 1, 2, 3]
    np.testing.assert_array_equal(
        row, [0.02, 1, 2, 3, -5, 4, -6, 0, 0, 0.0025, 1, 0.03, 5]
    )

    data.time = 0.025
    data.ncon = 0
    data.contact = SimpleNamespace(geom=np.empty((0, 2)), frame=np.empty((0, 9)), dist=[])
    runtime._record_contact_row(None, data, {5}, {2: 0, 3: 1}, scratch, row)
    np.testing.assert_array_equal(row, [0.025, *([0] * 12)])

    calls.clear()
    data.time = 0.03
    data.ncon = 23
    larger_geom = np.tile([2, 3], (23, 1))
    floor_ids = [1, 17, 22]
    larger_geom[floor_ids] = [5, 2]
    data.contact = SimpleNamespace(
        geom=larger_geom,
        frame=np.tile(np.eye(3).reshape(1, 9), (23, 1)),
        dist=np.zeros(23),
    )
    applied = {1: (1e16, 0, 0), 17: (1, 0, 0), 22: (-1e16, 0, 0)}
    runtime._record_contact_row(None, data, {5}, {2: 0, 3: 1}, scratch, row)
    assert calls == floor_ids
    np.testing.assert_array_equal(row, [0.03, *([0] * 11), 23])


def test_native_anchor_goal_uses_torso_coordinates(tmp_path):
    from supermimic.deployment.contract import build_model_and_contract

    model, contract = build_model_and_contract(history=3, future_frames=2, anchor_obs=True)
    contract["checkpoint_sha256"] = "0" * 64
    motion = tmp_path / "yawing-reference.npz"
    make_motion(motion, yaw_degrees=(33.0, 49.0))
    default_q = np.asarray(contract["default_joint_pos"], dtype=np.float32)
    action = np.zeros(29, dtype=np.float32)
    anchor_goals = []

    def observe(q, qd, projected_gravity, angular_velocity, goal):
        anchor_goals.append(goal[-9:].copy())
        return action, default_q

    runner = SimpleNamespace(
        contract=contract,
        contract_sha256="0" * 64,
        default_q=default_q,
        _act_with_gravity=observe,
    )
    output = tmp_path / "anchor-rollout"
    evidence = runtime._deploy(runner, model, motion, sha256(motion), output, 3, False)
    assert evidence["steps"] == 3
    reference = runtime.MotionReference(motion, default_q)
    torso = model.body("robot/torso_link").id
    state = runtime.mujoco.MjData(model)
    with np.load(output / "trajectory.npz", allow_pickle=False) as archive:
        for goal, pose, frame in zip(
            anchor_goals, archive["states"][:-1], archive["reference_frame"], strict=True
        ):
            state.qpos[:] = pose[:model.nq]
            runtime.mujoco.mj_kinematics(model, state)
            to_torso = runtime.rotation(state.xquat[torso]).inv()
            delta = to_torso.apply(reference.anchor_pos[frame] - state.xpos[torso])
            basis = (to_torso * runtime.rotation(reference.anchor_quat[frame])).as_matrix()[:, :2]
            expected = np.concatenate((delta, basis.reshape(-1))).astype(np.float32)
            np.testing.assert_allclose(goal, expected, atol=1e-7, rtol=2e-7)


def test_native_archive_write_failure_leaves_a_failed_record_without_partial_npz(
    tmp_path, monkeypatch
):
    from supermimic.deployment.contract import build_model_and_contract

    model, contract = build_model_and_contract(history=3, future_frames=2, anchor_obs=False)
    contract["checkpoint_sha256"] = "0" * 64
    motion = tmp_path / "reference.npz"
    make_motion(motion)
    default_q = np.asarray(contract["default_joint_pos"], dtype=np.float32)
    action = np.zeros(29, dtype=np.float32)
    runner = SimpleNamespace(
        contract=contract,
        contract_sha256="0" * 64,
        default_q=default_q,
        _act_with_gravity=lambda *args: (action, default_q),
    )
    output = tmp_path / "rollout"

    def fail_during_save(path, **arrays):
        assert arrays["states"].shape == (3, 71)
        assert path.parent != output
        path.write_bytes(b"partial trajectory")
        assert not (output / "trajectory.npz").exists()
        raise OSError("archive write interrupted")

    monkeypatch.setattr(runtime.np, "savez", fail_during_save)
    with pytest.raises(OSError, match="archive write interrupted"):
        runtime._deploy(runner, model, motion, sha256(motion), output, 2, False)

    assert {path.name for path in output.iterdir()} == {"result.json", "progress.json"}
    result = json.loads((output / "result.json").read_text())
    progress = json.loads((output / "progress.json").read_text())
    assert result["status"] == progress["status"] == "failed"
    assert result["steps"] == progress["steps"] == 2
    assert result["trajectory_save_error"] == "OSError: archive write interrupted"
    assert "trajectory_sha256" not in result


def test_recording_budget_uses_model_decimation_before_allocation(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    cfg = PolicyCfg(encoder_hidden=(8,), decoder_hidden=(8,))
    checkpoint = tmp_path / "actor.pt"
    torch.save(
        {
            "iteration": 0,
            "policy": Policy(cfg).state_dict(),
            "config": {"policy": asdict(cfg), "env": {"future_frames": 10, "anchor_obs": False}},
        },
        checkpoint,
    )
    bundle = tmp_path / "bundle"
    contract = export_policy(checkpoint, bundle)
    model_file = bundle / "model.mjb"
    model = runtime.mujoco.MjModel.from_binary_path(str(model_file))
    contract["decimation"] = 16
    contract["physics_dt"] = contract["control_dt"] / contract["decimation"]
    model.opt.timestep = contract["physics_dt"]
    runtime.mujoco.mj_saveModel(model, str(model_file), None)
    contract["files"]["model.mjb"] = sha256(model_file)
    (bundle / "contract.json").write_text(json.dumps(contract))
    motion = tmp_path / "motion.npz"
    make_motion(motion)

    small = deploy(bundle, motion, tmp_path / "small-rollout", steps=2)
    assert small["steps"] == 2
    assert small["contacts"]["physics_substeps"] == 32

    requested = 300_000
    empty = np.empty

    def record_arrays(shape, *args, **kwargs):
        if isinstance(shape, tuple) and shape and shape[0] >= requested:
            pytest.fail("An over-budget rollout reached recording allocation")
        return empty(shape, *args, **kwargs)

    monkeypatch.setattr(runtime.np, "empty", record_arrays)
    output = tmp_path / "large-rollout"
    with pytest.raises(ValueError, match="512 MiB recording budget"):
        deploy(bundle, motion, output, steps=requested)
    assert not output.exists()
