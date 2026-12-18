# SPDX-License-Identifier: Apache-2.0
"""CPU grasp check for floating Sharpa EMR motions, independent of Isaac Lab."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
import pyarrow.parquet as pq
import trimesh
from scipy.spatial.transform import Rotation, Slerp

from .config import ROBOTIC_ROOT, load_task_profile

ASSETS = ROBOTIC_ROOT / "source/robotic_grounding/robotic_grounding/assets"
SIDES = ("left", "right")


def _numbers(x):
    return " ".join(map(str, x))


def _hand(side, world, actuators, exclusions, constraints):
    """Keep the shipped MJCF kinematics and servos. Substitute the training collision primitives."""
    hand = ET.parse(ASSETS / f"xmls/sharpawave/{side}_sharpawave.xml")
    urdf = ET.parse(ASSETS / f"urdfs/sharpawave/{side}_sharpa_wave_primitive.urdf")
    root = hand.find("worldbody/body")
    for body in root.iter("body"):
        for geom in body.findall("geom"):
            body.remove(geom)
    for link in urdf.findall("link"):
        for collision in link.findall("collision"):
            name = link.get("name")
            body = root if name == root.get("name") else root.find(f".//body[@name='{name}']")
            origin = collision.find("origin")
            shape = collision.find("geometry")[0]
            size = shape.get("radius")
            if shape.tag == "capsule":
                size += f" {float(shape.get('length')) / 2}"
            orientation = Rotation.from_euler("xyz", np.fromstring(origin.get("rpy"), sep=" "))
            ET.SubElement(
                body,
                "geom",
                type=shape.tag,
                size=size,
                pos=origin.get("xyz"),
                quat=_numbers(np.roll(orientation.as_quat(), 1)),
            )
    ET.SubElement(root, "freejoint", name=f"{side}_wrist")
    world.append(root)
    # A compliant six-axis wrist servo, never attached to the object.
    ET.SubElement(world, "body", name=f"{side}_target", mocap="true")
    ET.SubElement(
        constraints,
        "weld",
        body1=root.get("name"),
        body2=f"{side}_target",
        solref="0.008 1",
        torquescale="0.1",
    )
    actuators.extend(hand.findall("actuator/*"))
    exclusions.extend(hand.findall("contact/*"))


def build_model(mesh, initial_pose, mass, friction, dt):
    if not np.isfinite([mass, friction, dt]).all() or min(mass, friction, dt) <= 0:
        raise ValueError("Mass, friction and timestep must be positive and finite")
    scene = ET.Element("mujoco")
    ET.SubElement(scene, "compiler", angle="radian")
    ET.SubElement(scene, "option", timestep=str(dt), integrator="implicitfast", cone="elliptic")
    defaults = ET.parse(ASSETS / "xmls/sharpawave/left_sharpawave.xml").find("default")
    ET.SubElement(defaults, "geom", friction=f"{friction} 0.005 0.0001", solref="0.006 1")
    scene.append(defaults)
    world = ET.SubElement(scene, "worldbody")
    actuators = ET.SubElement(scene, "actuator")
    exclusions = ET.SubElement(scene, "contact")
    constraints = ET.SubElement(scene, "equality")
    for side in SIDES:
        _hand(side, world, actuators, exclusions, constraints)
    # The loader centers the object on its initial support. Infer height again
    # here so older partitions with a nonzero table offset are also usable.
    vertices = mesh.convex_hull.vertices
    initial = Rotation.from_quat(np.roll(initial_pose[3:], -1))
    floor = initial_pose[2] + initial.apply(vertices)[:, 2].min()
    ET.SubElement(world, "geom", type="plane", size="1 1 0.01", pos=f"0 0 {floor}", name="table")
    ET.SubElement(
        ET.SubElement(scene, "asset"), "mesh", name="hull", vertex=_numbers(vertices.ravel())
    )
    obj = ET.SubElement(
        world,
        "body",
        name="object",
        pos=_numbers(initial_pose[:3]),
        quat=_numbers(initial_pose[3:]),
    )
    ET.SubElement(obj, "freejoint", name="object")
    ET.SubElement(obj, "geom", type="mesh", mesh="hull", mass=str(mass), name="object")
    return mujoco.MjModel.from_xml_string(ET.tostring(scene, encoding="unicode"))


def _commands(row, model, frames, substeps):
    """Resample wrist SE(3) and position actuator targets by name, never by column order."""
    t = np.arange(frames)
    time = np.arange((frames - 1) * substeps + 1) / substeps
    wrists = np.empty((len(time), 2, 7))
    ctrl = np.full((len(time), model.nu), np.nan)
    for i, side in enumerate(SIDES):
        position = np.array(row[f"robot_{side}_wrist_position"])
        quat = np.array(row[f"robot_{side}_wrist_wxyz"])
        angles = np.array(row[f"robot_{side}_finger_joints"])
        names = row[f"{side}_robot_finger_joint_names"]
        if position.shape != (frames, 3) or quat.shape != (frames, 4):
            raise ValueError(f"Invalid {side} wrist trajectory")
        if angles.shape != (frames, len(names)) or len(set(names)) != len(names):
            raise ValueError(f"Invalid {side} finger trajectory")
        wrists[:, i, :3] = np.stack([np.interp(time, t, x) for x in position.T], axis=1)
        slerp = Slerp(t, Rotation.from_quat(np.roll(quat, -1, axis=1)))
        wrists[:, i, 3:] = np.roll(slerp(time).as_quat(), 1, axis=1)
        for a, joint_id in enumerate(model.actuator_trnid[:, 0]):
            name = model.joint(joint_id).name
            if name.startswith(side + "_"):
                ctrl[:, a] = np.interp(time, t, angles[:, names.index(name)])
    if not np.isfinite(wrists).all() or not np.isfinite(ctrl).all():
        raise ValueError("Non-finite robot command")
    return wrists, np.clip(ctrl, *model.actuator_ctrlrange.T)


def replay(row, mesh, mass=0.3, friction=1.0, feedback=False):
    """Initialize once. All subsequent object states come from mj_step."""
    fps = float(row["fps"])
    pos = np.asarray(row["object_body_position"])
    quat = np.asarray(row["object_body_wxyz"])
    frames = len(pos)
    if frames < 2 or pos.shape != (frames, 1, 3) or quat.shape != (frames, 1, 4):
        raise ValueError("Expected at least two frames and exactly one rigid body")
    reference = np.c_[pos[:, 0], quat[:, 0]]
    if not np.isfinite(fps) or fps <= 0 or not np.isfinite(reference).all():
        raise ValueError("Invalid fps or object pose")
    if not np.allclose(np.linalg.norm(quat, axis=-1), 1, atol=1e-4):
        raise ValueError("Object rotations must be unit wxyz quaternions")
    substeps = int(np.ceil(480 / fps))
    model = build_model(mesh, reference[0], mass, friction, 1 / (fps * substeps))
    data = mujoco.MjData(model)
    wrists, ctrl = _commands(row, model, frames, substeps)
    for i, side in enumerate(SIDES):
        data.joint(f"{side}_wrist").qpos[:] = wrists[0, i]
    data.qpos[model.jnt_qposadr[model.actuator_trnid[:, 0]]] = ctrl[0]
    data.mocap_pos[:] = wrists[0, :, :3]
    data.mocap_quat[:] = wrists[0, :, 3:]
    data.ctrl[:] = ctrl[0]
    mujoco.mj_forward(model, data)
    obj = model.geom("object").id
    side_by_geom = {
        i: side
        for i, body in enumerate(model.geom_bodyid)
        for side, name in enumerate(SIDES)
        if model.body(body).name.startswith(name + "_")
    }
    qpos = [data.qpos.copy()]
    qvel = [data.qvel.copy()]
    force = np.zeros((frames, 2))
    desired = np.stack(
        [np.asarray(row[f"mano_{side}_object_contact_part_ids"]).any(-1) for side in SIDES], axis=1
    )
    if desired.shape != force.shape:
        raise ValueError("Expected frame-aligned hand contact references")
    residual = np.zeros((frames, 2, 3))
    wrench = np.zeros(6)
    for step in range(1, len(ctrl)):
        frame, phase = divmod(step - 1, substeps)
        if feedback and phase == 0:
            # A bounded proportional correction, gated by both the demonstration
            # and measured contact. A lost grasp cannot drag the object along.
            # The lift/hold task only needs vertical feedback. Lateral corrections
            # from a noisy object center can break an otherwise stable pinch.
            error = reference[frame, 2] - data.joint("object").qpos[2]
            correction = np.array([0.0, 0.0, np.clip(0.8 * error, -0.05, 0.05)])
            grasp = desired[frame] & (force[frame] > 0.1)
            change = 0.25 * (grasp[:, None] * correction - residual[frame])
            scale = np.maximum(1, np.linalg.norm(change, axis=1, keepdims=True) * fps / 0.15)
            residual[frame + 1] = residual[frame] + change / scale
        wrists[step, :, :3] += residual[frame] + (phase + 1) / substeps * (
            residual[frame + 1] - residual[frame]
        )
        data.mocap_pos[:] = wrists[step, :, :3]
        data.mocap_quat[:] = wrists[step, :, 3:]
        data.ctrl[:] = ctrl[step]
        mujoco.mj_step(model, data)
        for index, contact in enumerate(data.contact):
            g1, g2 = contact.geom
            if g1 == obj or g2 == obj:
                hand = side_by_geom.get(g2 if g1 == obj else g1)
                if hand is not None:
                    mujoco.mj_contactForce(model, data, index, wrench)
                    force[frame + 1, hand] += wrench[0] / substeps
        if step % substeps == 0:
            if data.warning.number.any() or not np.isfinite(data.qpos).all():
                raise RuntimeError(f"Unstable simulation at step {step}")
            qpos.append(data.qpos.copy())
            qvel.append(data.qvel.copy())
    qpos = np.array(qpos)
    address = model.joint("object").qposadr[0]
    return {
        "time_s": np.arange(frames) / fps,
        "qpos": qpos,
        "qvel": np.array(qvel),
        "object_pose": qpos[:, address : address + 7],
        "reference_pose": reference,
        "mean_normal_force_n": force,
        "wrist_targets": wrists,
        "controls": ctrl,
        "desired_contact": desired,
        "wrist_residual_m": residual,
        "actuator_names": np.array([model.actuator(i).name for i in range(model.nu)]),
        "timestep_s": model.opt.timestep,
        "substeps": substeps,
    }


def main():
    # The E2E config module adds robotic_grounding to the import path.
    from groot_finetune.closed_loop.evaluation import evaluate_lift_hold

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--motion", type=Path, required=True, help="Floating Sharpa parquet file or partition"
    )
    parser.add_argument(
        "--mesh", type=Path, help="Metric object mesh, defaults to the processed asset"
    )
    parser.add_argument("--task-profile", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mass-kg", type=float, default=0.3)
    parser.add_argument("--friction", type=float, default=1.0)
    parser.add_argument(
        "--feedback", action="store_true", help="Enable contact-gated wrist tracking"
    )
    args = parser.parse_args()
    files = list(args.motion.glob("*.parquet")) if args.motion.is_dir() else [args.motion]
    if len(files) != 1:
        parser.error("Select one sequence_id=.../robot_name=sharpa_wave partition")
    with files[0].open("rb") as stream:
        if stream.read(7) == b"version":
            parser.error("Materialize the motion with Git LFS before running the grasp check")
    rows = pq.ParquetFile(files[0]).read().to_pylist()
    if len(rows) != 1:
        parser.error("Expected a single ManoSharpaData trajectory")
    row = rows[0]
    path = args.mesh or files[0].parents[2] / Path(row["object_mesh_paths"][0]).name
    with path.open("rb") as stream:
        if stream.read(7) == b"version":
            parser.error("Materialize the object mesh with Git LFS before running the grasp check")
    mesh = trimesh.load(path, force="mesh", skip_materials=True)
    profile = load_task_profile(args.task_profile)
    profile.target_object.resolve(tuple(row["object_body_names"]))
    log = replay(row, mesh, args.mass_kg, args.friction, args.feedback)
    actual, ref = log["object_pose"], log["reference_pose"]
    stats = asdict(evaluate_lift_hold(actual[:, 2], config=profile.evaluator))
    stats["reference_max_lift_m"] = float(ref[:, 2].max() - ref[0, 2])
    stats["max_descent_step_m"] = float(np.maximum(-np.diff(actual[:, 2]), 0).max())
    stats["position_rmse_m"] = float(
        np.sqrt(np.mean(np.sum((actual[:, :3] - ref[:, :3]) ** 2, axis=1)))
    )
    stats["contact_frames_left_right"] = (log["mean_normal_force_n"] > 0.1).sum(0).tolist()
    stats.update(
        mass_kg=args.mass_kg,
        friction=args.friction,
        feedback=args.feedback,
        mujoco_version=mujoco.__version__,
        fps=row["fps"],
    )
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output / "rollout.npz", **log)
    report = json.dumps(stats, indent=2, allow_nan=False)
    (args.output / "metrics.json").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
