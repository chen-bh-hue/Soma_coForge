"""Collect single floating-gripper interceptions using the existing rigid-body assets."""

from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from itertools import product
import json
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .environment_collision import CONTACT_FIELDS, DT, SOLIMP, _assets, _contacts, _events, _mesh, _quat, _set_launch
from .environment_collision import _model as _environment_model
from .flight_contact import (
    SCENE, _apply_gripper_command, _intercept_reference, _observe, _plan_intercept, _smooth_transition,
)
from .free_flight import AIR_DENSITY, GRAVITY, _vector

PAD_RADIUS = .006
FINGER_DROP = .084
PHASE_NAMES = ("before_grasp", "after_grasp", "before_release", "after_release")
FRICTION = (.62, .78, .94)
DURATION = .38


def _grasp_candidates(vertices, faces):
    """Find opposing exterior intersections of a pad axis with the actual mesh."""
    triangles = vertices[faces]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    candidates = []
    for direction in product((-1, 0, 1), repeat=3):
        nonzero = [component for component in direction if component]
        if not nonzero or nonzero[0] < 0:
            continue
        axis = np.asarray(direction, dtype=float)
        axis /= np.linalg.norm(axis)
        u = np.cross(axis, np.eye(3)[np.argmin(np.abs(axis))])
        u /= np.linalg.norm(u)
        basis = np.column_stack((u, np.cross(u, axis)))
        valid = np.abs(normals @ axis) > 1e-5
        projected, along, outer = triangles[valid] @ basis, triangles[valid] @ axis, normals[valid] @ axis
        ab, ac = projected[:, 1] - projected[:, 0], projected[:, 2] - projected[:, 0]
        det = ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]
        extent = np.max(np.abs(vertices @ basis), axis=0)
        best = None
        for x, y in product(np.linspace(-.65, .65, 7), repeat=2):
            p = np.array([x, y]) * extent
            diff = p - projected[:, 0]
            b = (diff[:, 0] * ac[:, 1] - diff[:, 1] * ac[:, 0]) / det
            c = (ab[:, 0] * diff[:, 1] - ab[:, 1] * diff[:, 0]) / det
            inside = (b > -.00001) & (c > -.00001) & (b + c < 1.00001)
            if np.count_nonzero(inside) < 2:
                continue
            hit = along[inside]
            depth = hit[:, 0] + b[inside] * (hit[:, 1] - hit[:, 0]) + c[inside] * (hit[:, 2] - hit[:, 0])
            near, far = np.argmin(depth), np.argmax(depth)
            normal_score = min(-outer[inside][near], outer[inside][far])
            width = depth[far] - depth[near]
            if normal_score < .68 or width < .012:
                continue
            center = basis @ p + axis * ((depth[far] + depth[near]) / 2)
            score = normal_score - 11 * np.linalg.norm(center)
            if best is None or score > best[0]:
                best = (score, center, axis, u, width)
        if best is not None:
            candidates.append(best)
    return sorted(candidates, key=lambda item: item[0], reverse=True)


def _model(asset, opening, close_width, friction, start, environment=None):
    root = deepcopy(asset["xml"])
    root.set("model", f'{asset["asset_id"]}-single-grasp')
    root.find("option").attrib.update(timestep=str(DT), integrator="Euler", cone="elliptic",
                                     iterations="70", tolerance="1e-11")
    world = root.find("worldbody")
    obj = world.find("body")
    obj.set("name", "block")
    prototype = ET.parse(SCENE).getroot()
    gripper = deepcopy(prototype.find("worldbody/body[@name='gripper']"))
    gripper.set("pos", _vector(start))
    spread = opening / 2 + PAD_RADIUS
    gripper.find("geom").set("size", _vector([.017, spread + .012, .009]))
    max_travel = (opening - close_width) / 2 + .004
    motors = deepcopy(prototype.find("actuator"))
    for side, sign in (("left", 1), ("right", -1)):
        finger = gripper.find(f"body[@name='{side}_finger']")
        finger.set("pos", _vector([0, sign * spread, -FINGER_DROP]))
        finger.find("joint").set("range", _vector([0, max_travel]))
        finger.find("geom[@type='capsule']").set("fromto", _vector([0, 0, .007, 0, 0, FINGER_DROP - .007]))
        finger.find("geom[@type='sphere']").set("size", str(PAD_RADIUS))
        finger.find("site").set("pos", _vector([0, -sign * PAD_RADIUS, 0]))
        motors.find(f"position[@name='{side}_motor']").attrib.update(
            kp="650", ctrlrange=_vector([0, max_travel]), forcerange="-18 18")
    world.append(gripper)
    root.append(motors)
    pairs = ET.SubElement(root, "contact")
    for i, geom in enumerate(obj.findall("geom")):
        name = f"block_geom{i}"
        geom.set("name", name)
        for pad in ("left_pad", "right_pad"):
            ET.SubElement(pairs, "pair", geom1=name, geom2=pad, condim="3",
                          friction=_vector([friction, friction, 0, 0, 0]), solref=".0028 .85",
                          solimp=_vector(SOLIMP), margin="0", gap="0")
    files = {Path(asset["mesh"]).name: asset["mesh_bytes"]}
    if environment is not None:
        counterpart = environment.get("asset")
        _, env_xml = _environment_model(asset, counterpart, environment)
        env_root = ET.fromstring(env_xml)
        world.append(env_root.find("worldbody/body[@name='environment']"))
        environment_asset = env_root.find("asset/mesh[@name='environment_mesh']")
        if environment_asset is not None:
            parent = root.find("asset")
            if parent is None:
                parent = ET.SubElement(root, "asset")
            parent.append(environment_asset)
        for pair in env_root.findall("contact/pair"):
            pair.set("geom1", pair.get("geom1").replace("entity0_geom", "block_geom"))
            pairs.append(pair)
        if counterpart is not None:
            files[Path(counterpart["mesh"]).name] = counterpart["mesh_bytes"]
    xml = ET.tostring(root, encoding="unicode")
    return mujoco.MjModel.from_xml_string(xml, assets=files), xml


def _phase_data(data, model, contact, plan_start, release_command_step, *, pad_prefix=""):
    step, pair = contact["contact_step"], contact["contact_geom"]
    axis = (data["tip_endpoints"][:, 1] - data["tip_endpoints"][:, 0]) / data["opening"][:, None]
    pad = np.full(len(step), -1, dtype=np.int8)
    force = np.zeros((len(data["time"]) - 1, 2))
    for i, name in enumerate(("left_pad", "right_pad")):
        rows = np.any(pair == model.geom(pad_prefix + name).id, axis=1)
        pad[rows] = i
        load = (contact["contact_force"][rows] * axis[step[rows]]).sum(axis=1) * (1 if i == 0 else -1)
        np.add.at(force[:, i], step[rows], load)
    bilateral = np.all(force > .5, axis=1)
    loaded = np.flatnonzero(bilateral)
    if not len(loaded) or np.any(pad < 0):
        return "no_bilateral_contact"
    hold = max(np.split(loaded, np.flatnonzero(np.diff(loaded) > 1) + 1), key=len)
    relative = data["block_pose"][hold, :3] - data["tip_line_center"][hold]
    drift = float(np.linalg.norm(relative - relative[0], axis=1).max())
    if len(hold) * DT < .025 or drift > .012:
        return "grasp_unstable"
    first, fall = int(step[0]), int(step[-1]) + 1
    if (first < plan_start or data["time"][first] < data["planned_intercept_time"] - .020
            or fall > len(data["time"]) - 1 - round(.025 / DT)
            or fall <= release_command_step or hold[-1] < release_command_step - round(.012 / DT)):
        return "missing_approach_hold_or_release"
    release_boundary = int(np.clip(release_command_step, hold[0] + 1, fall - 1))
    phases = np.array([first, hold[0] + 1, release_boundary, fall])
    data.update(contact_pad_id=pad, pad_inward_force=force, bilateral_grasp_mask=bilateral,
                phase_names=np.asarray(PHASE_NAMES), phase_step=phases, phase_time=phases * DT,
                phase_block_pose=data["block_pose"][phases], phase_block_velocity=data["block_velocity"][phases],
                phase_gripper_pose=data["gripper_pose"][phases], phase_tip_line_velocity=data["tip_line_velocity"][phases],
                phase_opening=data["opening"][phases])
    return {"first_contact_s": first * DT, "released_s": fall * DT, "hold_start_s": int(hold[0]) * DT,
            "hold_duration_s": len(hold) * DT, "hold_drift_m": drift,
            "hold_mean_pad_force_N": force[hold].mean(axis=0).tolist(), "contact_rows": len(step)}


def _episode(asset, vertices, candidate, rng, friction, *, conservative=False, environment=None):
    _, center, axis, u, width = candidate
    body_rotation = Rotation.from_rotvec([0, rng.uniform(-np.pi, np.pi), 0]) * Rotation.from_matrix(
        np.stack([u, axis, np.cross(u, axis)]))
    opening = float(max(width, np.ptp(vertices @ axis)) + .042)
    close_width = float(max(.003, width - .021))
    start = np.array([rng.uniform(.033, .078), -(.084 + .42 * opening), .88])
    launch = np.r_[rng.uniform(2.4, 4.1), rng.uniform(-.18, .18), rng.uniform(.26, 1.15),
                   rng.uniform(-.09, .09), rng.uniform(-2.8, 2.8), rng.uniform(-.09, .09)]
    if conservative:
        launch = np.array([rng.uniform(2.7, 3.5), 0., .72, 0., rng.uniform(-.45, .45), 0.])
    before = environment is not None and environment["order"] == "collision_then_grasp"
    position0 = np.array([-.24, 0., .81])
    if before:
        start[0], start[2] = environment["gripper_xz"]
        launch = environment["target_vel"].copy()
        position0 = environment["target_position"]
        if "target_rotation" in environment:
            body_rotation = environment["target_rotation"] @ body_rotation
    model, xml = _model(asset, opening, close_width, friction, start, environment)
    data = mujoco.MjData(model)
    block, gripper = model.body("block").id, model.body("gripper").id
    tips = [model.site(name).id for name in ("left_tip", "right_tip")]
    motors = [model.actuator(name).id for name in ("left_motor", "right_motor")]
    _set_launch(data, model, block, np.r_[position0, _quat(body_rotation)], launch)
    env_body = model.body("environment").id if environment is not None else None
    env_dynamic = environment is not None and environment["kind"] == "free_block"
    if env_dynamic:
        _set_launch(data, model, env_body, environment["env_pose"], environment["env_vel"])
    mass = float(model.body_mass[block])
    area = asset["area"]
    drag_factor = -.5 * AIR_DENSITY * asset["drag_coefficient"]
    sphere_area = np.pi * (asset["size_xyz_m"][0] / 2)**2 if asset["family"] == "sphere" else None

    def drag_for(v, orientation):
        area_speed = sphere_area * np.linalg.norm(v) if sphere_area is not None else .5 * np.abs(area @ (orientation.T @ v)).sum()
        return drag_factor * area_speed * v

    plan_step = int(rng.integers(18, 35))
    if before:
        plan_step = None
    plan = None
    speed_drop = min(float(rng.uniform(.32, .67)), .34 / max(mass, .08))
    command_release = .073 + float(rng.uniform(-.006, .010))
    states, commands, wrenches, drag_forces, rows = [], [], [], [], []
    env_states, env_rows, env_drag = [], [], []
    wrench_buf = np.empty(6)
    initial = None
    steps = round((DURATION if environment is None else .70) / DT)
    desired_rotation = Rotation.identity()
    rotation_vector = np.zeros(3)
    pads = {model.geom(name).id for name in ("left_pad", "right_pad")}
    if env_dynamic:
        other = environment["asset"]
        other_area = other["area"]
        other_radius = other["size_xyz_m"][0] / 2 if other["family"] == "sphere" else None
    for step in range(steps + 1):
        mujoco.mj_step1(model, data)
        state = _observe(model, data, block, gripper, tips)
        states.append(state)
        if env_body is not None:
            speed = np.zeros(6)
            if env_dynamic:
                world_velocity = np.empty(6)
                mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, env_body, world_velocity, 0)
                speed = np.r_[world_velocity[3:], world_velocity[:3]]
            env_states.append((np.r_[data.xpos[env_body], data.xquat[env_body]], speed))
        if step == steps:
            break
        if before and plan_step is None and env_rows and step - env_rows[-1][0] >= round(.003 / DT) + 1:
            plan_step = step
        if step == plan_step:
            initial = state
            rotation_at_plan = data.xmat[block].reshape(3, 3).copy()
            omega_at_plan = state["block_velocity"][3:].copy()

            def grip_rotation(t):
                orientation = Rotation.from_rotvec(omega_at_plan * t).as_matrix() @ rotation_at_plan
                direction = orientation @ axis
                if direction[1] < 0:
                    direction *= -1
                return Rotation.align_vectors(direction[None, :], [[0., 1., 0.]])[0]

            def offset(t):
                future = Rotation.from_rotvec(omega_at_plan * t).as_matrix() @ rotation_at_plan
                shaft = np.array([0., 0., FINGER_DROP])
                return future @ center + (grip_rotation(t).apply(shaft) if before else shaft)

            try:
                plan = _plan_intercept(model, data, block, gripper, area, grip_offset=offset,
                                       drag_callback=drag_for, maximum_time=.175)
            except RuntimeError:
                return "no_feasible_rendezvous"
            if before:
                desired_rotation = grip_rotation(plan[0])
                rotation_vector = desired_rotation.as_rotvec()
        elapsed = (step - plan_step) * DT if plan_step is not None else 0.
        orientation, omega = None, None
        if plan is None:
            position, velocity, acceleration, aperture = start, np.zeros(3), np.zeros(3), opening
        else:
            relative = elapsed - plan[0]
            position, velocity, acceleration = _intercept_reference(model, plan, elapsed, speed_drop=speed_drop)
            closure = _smooth_transition(relative, -.007, .022) - _smooth_transition(
                relative, command_release, command_release + .023)
            aperture = opening - (opening - close_width) * closure
            if before:
                rotation_duration = .80 * plan[0]
                fraction = np.clip(elapsed / rotation_duration, 0., 1.)
                orientation = Rotation.from_rotvec(rotation_vector * fraction**2 * (3 - 2 * fraction))
                omega = rotation_vector * (6 * fraction * (1 - fraction) / rotation_duration)
        command, applied = _apply_gripper_command(model, data, gripper, motors, position, velocity,
                                                   acceleration, aperture, open_width=opening,
                                                   orientation=orientation, angular_velocity=omega)
        drag = drag_for(state["block_velocity"][:3], data.xmat[block].reshape(3, 3))
        data.xfrc_applied[block, :3] = drag
        commands.append(command)
        wrenches.append(applied)
        drag_forces.append(drag)
        if env_body is not None:
            force = np.zeros(3)
            if env_dynamic:
                v = env_states[-1][1][:3]
                orientation = data.xmat[env_body].reshape(3, 3)
                area_speed = (np.pi * other_radius**2 * np.linalg.norm(v) if other_radius is not None
                              else .5 * np.abs(other_area @ (orientation.T @ v)).sum())
                force = -.5 * AIR_DENSITY * other["drag_coefficient"] * area_speed * v
                data.xfrc_applied[env_body, :3] = force
            env_drag.append(force)
        com = data.xipos[block].copy()
        mujoco.mj_step2(model, data)
        solved = []
        _contacts(model, data, step, block, com, solved, wrench_buf)
        for row in solved:
            (rows if any(g in pads for g in row[1]) else env_rows).append(row)
    if not rows or plan is None:
        return "missed"
    result = {key: np.stack([state[key] for state in states]) for key in states[0]}
    if not np.isfinite(result["qpos"]).all() or not np.isfinite(result["qvel"]).all():
        raise RuntimeError("Non-finite simulation state.")
    intercept = plan_step * DT + plan[0]
    result.update(time=np.arange(len(states)) * DT, gripper_command=np.stack(commands),
                  gripper_applied_wrench=np.stack(wrenches), block_drag_force=np.stack(drag_forces),
                  planned_intercept_time=intercept, planned_intercept_block_state=plan[1],
                  planning_step=plan_step, planning_block_pose=initial["block_pose"],
                  planning_block_velocity=initial["block_velocity"], scene_xml=xml, timestep=DT,
                  record_dt=DT, gravity=GRAVITY, mass_kg=mass, principal_inertia_kg_m2=model.body_inertia[block],
                  principal_axes_quat_wxyz=model.body_iquat[block], surface_friction=friction,
                  planned_grasp_center_body=center, planned_grasp_axis_body=axis, planned_grasp_width=width,
                  pad_radius=PAD_RADIUS, finger_drop=FINGER_DROP, gripper_open_width=opening)
    if np.linalg.norm(result["tip_line_velocity"][plan_step, :3]) > 1e-7:
        raise RuntimeError("The gripper moved before planning began.")
    for name in ("block", "tip_line"):
        acceleration = np.diff(result[f"{name}_velocity"], axis=0) / DT
        result[f"{name}_acceleration"] = np.vstack((acceleration[0], acceleration))
    result.update(initial_pose=result["block_pose"][0], initial_velocity=result["block_velocity"][0],
                  initial_acceleration=result["block_acceleration"][0])
    contacts = {f"contact_{key}": np.asarray(values) for key, values in zip(CONTACT_FIELDS, zip(*rows))}
    summary = _phase_data(result, model, contacts, plan_step, round((intercept + command_release) / DT))
    if isinstance(summary, str):
        return summary
    result.update(contacts)
    if environment is not None:
        return _finish_environment(result, summary, environment, env_rows, env_states, env_drag, model, env_body)
    events, residual = _events(contacts["contact_step"], result["block_velocity"][:, None],
                               result["block_pose"][:, None], result["block_drag_force"][:, None],
                               contacts["contact_force"], contacts["contact_torque_about_com"], [mass])
    result.update(events)
    return result, {**summary, "linear_momentum_residual_N_s": residual,
                    "plan_start_s": plan_step * DT, "planned_intercept_s": float(intercept)}


def _finish_environment(result, summary, spec, rows, env_states, env_drag, model, env_body):
    if not rows:
        return "missing_environment_collision"
    grip_steps = result["contact_step"]
    env_contact = {f"contact_{key}": np.asarray(column) for key, column in zip(CONTACT_FIELDS, zip(*rows))}
    env_steps = env_contact["contact_step"]
    before = spec["order"] == "collision_then_grasp"
    if before:
        if env_steps[0] >= result["planning_step"] or np.any(
                (env_steps >= result["planning_step"]) & (env_steps <= grip_steps[-1])):
            return "environment_interrupted_approach_or_grasp"
    elif env_steps[0] <= grip_steps[-1] + round(.008 / DT):
        return "environment_contact_before_full_release"
    if np.intersect1d(grip_steps, env_steps).size:
        return "overlapping_contact_sources"
    env_pose, env_velocity = (np.stack(column) for column in zip(*env_states))
    drag = np.stack(env_drag)
    target_pose, target_velocity = result["block_pose"], result["block_velocity"]
    poses, velocities = np.stack([target_pose, env_pose], axis=1), np.stack([target_velocity, env_velocity], axis=1)
    source_events = []
    residuals = []
    for source, contacts in enumerate((result, env_contact)):
        dynamic = source == 1 and spec["kind"] == "free_block"
        masses = [result["mass_kg"], model.body_mass[env_body]] if dynamic else [result["mass_kg"]]
        if dynamic:
            drags = np.stack([result["block_drag_force"], drag], axis=1)
        else:
            drags = result["block_drag_force"][:, None]
        events, residual = _events(contacts["contact_step"], velocities, poses, drags, contacts["contact_force"],
                                   contacts["contact_torque_about_com"], masses)
        events["event_source"] = np.full(len(events["event_start_step"]), source, dtype=np.int8)
        source_events.append(events)
        residuals.append(residual)
    event_order = np.argsort(np.concatenate([events["event_start_step"] for events in source_events]))
    result.update({key: np.concatenate([events[key] for events in source_events])[event_order]
                   for key in source_events[0]})
    order = np.argsort(np.r_[grip_steps, env_steps], kind="stable")
    for name in env_contact:
        result[name] = np.concatenate([result[name], env_contact[name]])[order]
    result["contact_source"] = np.r_[np.zeros(len(grip_steps), dtype=np.int8),
                                     np.ones(len(env_steps), dtype=np.int8)][order]
    result["contact_pad_id"] = np.r_[result["contact_pad_id"], np.full(len(env_steps), -1, dtype=np.int8)][order]
    result["contact_time"] = result["contact_step"] * DT
    dynamic = spec["kind"] == "free_block"
    env_a = np.diff(env_velocity, axis=0) / DT
    result.update(environment_pose=env_pose, environment_velocity=env_velocity,
                  environment_acceleration=np.vstack((env_a[0], env_a)), environment_drag_force=drag,
                  environment_half_size=spec["env_half_size"], environment_dynamic=dynamic,
                  environment_mass_kg=model.body_mass[env_body] if dynamic else np.nan,
                  environment_principal_inertia_kg_m2=model.body_inertia[env_body] if dynamic else np.full(3, np.nan),
                  environment_principal_axes_quat_wxyz=model.body_iquat[env_body] if dynamic else np.full(4, np.nan),
                  environment_kind=spec["kind"], event_order=spec["order"],
                  environment_asset_id=spec["asset"]["asset_id"] if spec.get("asset") else "",
                  environment_friction=spec["friction"], environment_solref=np.array(spec["solref"]),
                  environment_solimp=np.array(SOLIMP), gripper_solref=np.array([.0028, .85]),
                  gripper_solimp=np.array(SOLIMP))
    return result, {**summary, "gripper_contact_rows": len(grip_steps), "environment_contact_rows": len(env_steps),
                    "environment_first_contact_s": int(env_steps[0]) * DT, "environment_last_contact_s": env_steps[-1].item() * DT,
                    "plan_start_s": result["planning_step"] * DT,
                    "planned_intercept_s": float(result["planned_intercept_time"]),
                    "event_count": len(event_order), "linear_momentum_residual_N_s": max(residuals)}


def collect(source, output, seed, trials, limit_per_family=None):
    source_manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    assets = _assets(source, source_manifest)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError(f"Output directory must be empty: {output}")
    shutil.copytree(source / "models", output / "models")
    (output / "episodes").mkdir()
    manifest = {"schema_version": 1, "stage": "single_gripper_no_environment", "seed": seed,
                "mujoco_version": mujoco.__version__, "physics_dt_s": DT, "record_dt_s": DT,
                "source_manifest": source.resolve().as_posix(), "frames": source_manifest["frames"],
                "assets": source_manifest["assets"], "episodes": []}
    rng = np.random.default_rng(seed)
    counts, rejected = Counter(), Counter()
    for asset_id, asset in assets.items():
        family = asset["family"]
        if limit_per_family and counts[family] >= limit_per_family:
            continue
        vertices, faces = _mesh(source / asset["mesh"])
        candidates = _grasp_candidates(vertices, faces)
        if not candidates:
            raise RuntimeError(f"No antipodal grasp line found: {asset_id}")
        for trial in range(trials):
            episode_id = f"{asset_id}-grasp-{trial + 1:02d}"
            for attempt in range(1, 25):
                choice = candidates[int(rng.integers(min(5, len(candidates))))] if attempt < 7 else candidates[0]
                result = _episode(asset, vertices, choice, rng, FRICTION[trial % len(FRICTION)],
                                  conservative=attempt >= 7)
                if not isinstance(result, str):
                    break
                rejected[result] += 1
            else:
                raise RuntimeError(f"Unable to collect a validated grasp for {episode_id}: {rejected}")
            data, summary = result
            relative = f"episodes/{episode_id}.npz"
            np.savez_compressed(output / relative, **data, asset_id=asset_id, schema_version=1)
            manifest["episodes"].append({"episode_id": episode_id, "asset_id": asset_id, "split": asset["split"],
                                         "file": relative, "frames": len(data["time"]), "attempts": attempt,
                                         "surface_friction": float(data["surface_friction"]), **summary})
        counts[family] += 1
        print(f"{asset_id}: {trials} validated trajectories", flush=True)
    rows = manifest["episodes"]
    manifest["summary"] = {
        "asset_count": sum(counts.values()), "episode_count": len(rows),
        "frame_count": sum(ep["frames"] for ep in rows), "contact_rows": sum(ep["contact_rows"] for ep in rows),
        "episodes_by_split": dict(Counter(ep["split"] for ep in rows)), "rejected_attempts": dict(rejected),
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest["summary"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("datasets/free_flight_v1"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261215)
    parser.add_argument("--trials", type=int, default=8)
    parser.add_argument("--limit-per-family", type=int)
    args = parser.parse_args()
    if args.seed < 0 or args.trials < 1 or (args.limit_per_family is not None and args.limit_per_family < 1):
        parser.error("Use a non-negative seed and positive trial and asset counts.")
    print(json.dumps(collect(args.source, args.out, args.seed, args.trials, args.limit_per_family), indent=2))
    print(f"Saved {args.out.resolve()}")


if __name__ == "__main__":
    main()
