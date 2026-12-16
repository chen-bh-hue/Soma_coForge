"""Collect and replay a flying block intercepted by one or two floating grippers."""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.integrate import solve_ivp
from scipy.spatial.transform import Rotation


SCENE = Path(__file__).with_name("model") / "flight_contact.xml"
CAMERAS = ("upper_left", "upper_right", "lower_left", "lower_right")
WIDTH, HEIGHT = 320, 240
DURATION = 0.24
RELAY_DURATION = 0.45
CLOUD_PERIOD = 0.01
DEFAULT_LAUNCH_XZ = (4.0, .65)
AIR_DENSITY = 1.225
BLOCK_DRAG_COEFFICIENT = 1.1
GRIPPER_FORCE_LIMIT = 40.0
GRIPPER_STATE_KEYS = ("gripper_pose", "tip_endpoints", "tip_line_center", "tip_line_velocity",
                      "opening", "opening_rate")


def _scene_xml(relay):
    xml = SCENE.read_text(encoding="utf-8")
    if not relay:
        return xml
    root = ET.fromstring(xml)
    root.set("model", "two-gripper flight relay")
    world = root.find("worldbody")
    for name in ("block", "gripper"):
        body = world.find(f"body[@name='{name}']")
        x, y, z = np.fromstring(body.get("pos"), sep=" ")
        body.set("pos", f"{x} {y} {z + .7}")
    second = deepcopy(world.find("body[@name='gripper']"))
    second.set("pos", ".66 .12 1.08")
    for element in second.iter():
        if "name" in element.attrib:
            element.set("name", "g2_" + element.get("name"))
        if element.tag == "geom":
            element.set("rgba", ".33 .76 .36 1")
    world.append(second)
    for tag, reference in (("contact", "geom2"), ("actuator", "joint")):
        section = root.find(tag)
        for element in list(section):
            duplicate = deepcopy(element)
            duplicate.set(reference, "g2_" + duplicate.get(reference))
            if "name" in duplicate.attrib:
                duplicate.set("name", "g2_" + duplicate.get("name"))
            section.append(duplicate)
    world.find("body[@name='camera_target']").set("pos", ".53 0 1.01")
    positions = ("-.81 -1.10 1.69", "1.72 1.13 1.71", "-.79 1.05 .41", "1.80 -1.05 .36")
    for name, position in zip(CAMERAS, positions):
        world.find(f"camera[@name='{name}']").set("pos", position)
    world.find("light").set("pos", ".50 -.65 2.1")
    return ET.tostring(root, encoding="unicode")


def _drag(velocity, rotation, face_areas):
    # Project the three box-face areas onto the plane normal to the airflow.
    area_times_speed = np.abs(rotation.T @ velocity) @ face_areas
    return -.5 * AIR_DENSITY * BLOCK_DRAG_COEFFICIENT * area_times_speed * velocity


def _approach_state(coefficients, durations, time):
    phase = np.clip(time / durations, 0, 1)
    a, b, c, d = coefficients
    position = a + phase**3 * (b + phase * (c + phase * d))
    velocity = phase**2 * (3 * b + phase * (4 * c + phase * 5 * d)) / durations
    acceleration = phase * (6 * b + phase * (12 * c + phase * 20 * d)) / durations**2
    position += np.maximum(time - durations, 0) * velocity
    acceleration[time > durations] = 0
    return position, velocity, acceleration


def _plan_intercept(model, data, block, gripper, face_areas, grip_offset=(.012, 0, .058), *,
                    drag_callback=None, maximum_time=.125, force_limit=GRIPPER_FORCE_LIMIT):
    """Predict contact-free flight from the launch observation and plan a rendezvous."""
    block_velocity = _velocity(model, data, mujoco.mjtObj.mjOBJ_BODY, block)
    initial = np.r_[data.xpos[block], block_velocity[:3]]
    rotation = data.xmat[block].reshape(3, 3).copy()
    gravity = model.opt.gravity
    mass = model.body_mass[block]

    def flight(t, state):
        velocity = state[3:]
        orientation = Rotation.from_rotvec(block_velocity[3:] * t).as_matrix() @ rotation
        drag = _drag(velocity, orientation, face_areas) if drag_callback is None else drag_callback(velocity, orientation)
        return np.r_[velocity, gravity + drag / mass]

    candidates = np.arange(55, round(maximum_time * 1000) + 1) * .001
    prediction = solve_ivp(flight, (0, candidates[-1]), initial, t_eval=candidates,
                           rtol=1e-9, atol=1e-10)
    start = data.xpos[gripper].copy()
    for hit_time, state in zip(prediction.t, prediction.y.T):
        # Finish the lateral transit early so the open fingers straddle the path at interception.
        durations = hit_time * np.array([1., .80, 1.])
        hit_position = state[:3] + (grip_offset(hit_time) if callable(grip_offset) else grip_offset)
        target = hit_position - (hit_time - durations) * state[3:]
        delta = target - start
        v = state[3:] * durations
        a = flight(hit_time, state)[3:] * durations**2
        coefficients = np.stack((start, 10 * delta - 4 * v + .5 * a,
                                 -15 * delta + 7 * v - a, 6 * delta - 3 * v + .5 * a))
        accelerations = np.stack([
            _approach_state(coefficients, durations, t)[2]
            for t in np.linspace(0, hit_time, 41)
        ])
        required_force = model.body_subtreemass[gripper] * (accelerations - gravity)
        if np.linalg.norm(required_force, axis=1).max() <= .82 * force_limit:
            return hit_time, state, coefficients, durations, hit_position
    raise RuntimeError("No predicted rendezvous fits the gripper force budget.")


def _velocity(model, data, kind, index):
    velocity = np.empty(6)
    mujoco.mj_objectVelocity(model, data, kind, index, velocity, 0)
    return np.r_[velocity[3:], velocity[:3]]


def _observe(model, data, block, gripper, tips):
    body = mujoco.mjtObj.mjOBJ_BODY
    site = mujoco.mjtObj.mjOBJ_SITE
    endpoints = data.site_xpos[tips].copy()
    tip_velocity = np.stack([_velocity(model, data, site, i)[:3] for i in tips])
    segment = endpoints[1] - endpoints[0]
    opening = np.linalg.norm(segment)
    return {
        "qpos": data.qpos.copy(),
        "qvel": data.qvel.copy(),
        "block_pose": np.r_[data.xpos[block], data.xquat[block]],
        "block_velocity": _velocity(model, data, body, block),
        "gripper_pose": np.r_[data.xpos[gripper], data.xquat[gripper]],
        "tip_endpoints": endpoints,
        "tip_line_center": endpoints.mean(axis=0),
        "tip_line_velocity": np.r_[tip_velocity.mean(axis=0), _velocity(model, data, body, gripper)[3:]],
        "opening": opening,
        "opening_rate": (tip_velocity[1] - tip_velocity[0]) @ (segment / opening),
    }


def _limit(vector, maximum):
    return vector * (maximum / max(maximum, np.linalg.norm(vector)))


def _smooth_transition(t, start, end):
    phase = np.clip((t - start) / (end - start), 0, 1)
    return phase**2 * (3 - 2 * phase)


def _drive(model, data, gripper, actuators, plan, start_time):
    if plan is None:
        return _apply_gripper_command(model, data, gripper, actuators, model.body_pos[gripper],
                                      np.zeros(3), np.zeros(3), .072)
    elapsed = data.time - start_time
    t = elapsed - plan[0]
    position, velocity, acceleration = _intercept_reference(model, plan, elapsed)
    closure = _smooth_transition(t, -.007, .016) - _smooth_transition(t, .067, .088)
    return _apply_gripper_command(model, data, gripper, actuators, position, velocity,
                                  acceleration, .072 - .047 * closure)


def _intercept_reference(model, plan, elapsed, *, speed_drop=.65, retreat_delay=0.):
    hit_time, predicted, coefficients, durations, hit_position = plan
    t = elapsed - hit_time
    brake_start, brake_duration = .024, .043
    braking = np.clip(t - brake_start, 0, brake_duration)
    phase = braking / brake_duration
    speed_fraction = phase**2 * (3 - 2 * phase)
    slowdown_distance = speed_drop * (
        brake_duration * (phase**3 - .5 * phase**4)
        + max(t - brake_start - brake_duration, 0)
    )
    if t < 0:
        position, velocity, acceleration = _approach_state(coefficients, durations, elapsed)
    else:
        acceleration = model.opt.gravity.copy()
        position = hit_position + predicted[3:] * t + .5 * acceleration * t**2
        velocity = predicted[3:] + acceleration * t
        position[0] -= slowdown_distance
        velocity[0] -= speed_drop * speed_fraction
        acceleration[0] -= speed_drop * 6 * phase * (1 - phase) / brake_duration
        retreat = np.clip((t - .088 - retreat_delay) / .046, 0, 1)
        position[2] += .045 * _smooth_transition(t, .088 + retreat_delay, .134 + retreat_delay)
        velocity[2] += .045 * 6 * retreat * (1 - retreat) / .046
        if 0 < retreat < 1:
            acceleration[2] += .045 * 6 * (1 - 2 * retreat) / .046**2
    return position, velocity, acceleration


def _apply_gripper_command(model, data, gripper, actuators, position, velocity, acceleration, opening,
                           *, open_width=.072, orientation=None, angular_velocity=None, force_limit=GRIPPER_FORCE_LIMIT):
    actual = _velocity(model, data, mujoco.mjtObj.mjOBJ_BODY, gripper)
    force = 1500 * (position - data.xpos[gripper]) + 30 * (velocity - actual[:3])
    force += model.body_subtreemass[gripper] * (acceleration - model.opt.gravity)
    actual_rotation = Rotation.from_matrix(data.xmat[gripper].reshape(3, 3))
    goal_rotation = Rotation.identity() if orientation is None else orientation
    rotation_error = (goal_rotation * actual_rotation.inv()).as_rotvec()
    goal_omega = np.zeros(3) if angular_velocity is None else angular_velocity
    torque = 12 * rotation_error + .45 * (goal_omega - actual[3:])
    wrench = np.r_[_limit(force, force_limit), _limit(torque, 2)]
    data.xfrc_applied[gripper] = wrench
    data.ctrl[actuators] = (open_width - opening) / 2
    return np.r_[position, goal_rotation.as_quat()[[3, 0, 1, 2]], velocity, opening], wrench


def _record_contacts(model, data, step, block_geom, com, records):
    for index in range(data.ncon):
        contact = data.contact[index]
        if block_geom not in (contact.geom1, contact.geom2) or contact.efc_address < 0:
            continue
        wrench = np.empty(6)
        mujoco.mj_contactForce(model, data, index, wrench)
        if wrench[0] <= 0:
            continue
        frame = contact.frame.reshape(3, 3)
        sign = 1 if contact.geom2 == block_geom else -1
        force = sign * (frame.T @ wrench[:3])
        torque = sign * (frame.T @ wrench[3:])
        records.append((step, (contact.geom1, contact.geom2), contact.pos.copy(),
                        sign * frame[0].copy(), force, torque,
                        torque + np.cross(contact.pos - com, force), contact.dist))


def _simulate(model, timestep, launch_xz=DEFAULT_LAUNCH_XZ, *, relay=False):
    model.opt.timestep = timestep
    data = mujoco.MjData(model)
    block = model.body("block").id
    prefixes = ("", "g2_") if relay else ("",)
    grippers = [model.body(f"{prefix}gripper").id for prefix in prefixes]
    actuators = [[model.actuator(f"{prefix}{side}_motor").id for side in ("left", "right")]
                 for prefix in prefixes]
    block_geom = model.geom("block_geom").id
    tips = [[model.site(f"{prefix}{side}_tip").id for side in ("left", "right")] for prefix in prefixes]
    start = model.joint("block_free").dofadr.item()
    data.qvel[start:start + 3] = (launch_xz[0], 0, launch_xz[1])
    half_size = model.geom_size[block_geom]
    face_areas = 4 * half_size[[1, 2, 0]] * half_size[[2, 0, 1]]
    mujoco.mj_forward(model, data)
    plans = [_plan_intercept(model, data, block, grippers[0], face_areas)]
    plan_steps = [0]
    steps = round((RELAY_DURATION if relay else DURATION) / timestep)
    states, commands, wrenches, contacts, drag_forces = [], [], [], [], []
    release_clear_steps = 0

    def observe():
        observations = [_observe(model, data, block, gripper, pair)
                        for gripper, pair in zip(grippers, tips)]
        if relay:
            return {key: np.stack([obs[key] for obs in observations]) if key in GRIPPER_STATE_KEYS else value
                    for key, value in observations[0].items()}
        return observations[0]

    for step in range(steps):
        mujoco.mj_step1(model, data)
        states.append(observe())
        if relay and len(plans) == 1 and data.time >= plans[0][0] + .067:
            # Only past solved forces enter the release decision. The second plan
            # starts at the current observed state, after a contact-free interval.
            clear = bool(contacts) and contacts[-1][0] < step - 1
            release_clear_steps = release_clear_steps + 1 if clear else 0
            if release_clear_steps * timestep >= .002:
                plans.append(_plan_intercept(model, data, block, grippers[1], face_areas,
                                             grip_offset=(.012, 0, .056)))
                plan_steps.append(step)
        drives = [
            _drive(model, data, gripper, motors, plans[i] if i < len(plans) else None,
                   plan_steps[i] * timestep if i < len(plans) else 0.)
            for i, (gripper, motors) in enumerate(zip(grippers, actuators))
        ]
        target, applied = zip(*drives)
        drag = _drag(states[-1]["block_velocity"][:3], data.xmat[block].reshape(3, 3), face_areas)
        data.xfrc_applied[block, :3] = drag
        drag_forces.append(drag)
        commands.append(np.stack(target) if relay else target[0])
        wrenches.append(np.stack(applied) if relay else applied[0])
        com = data.xipos[block].copy()
        mujoco.mj_step2(model, data)
        # The constraint solution still belongs to this interval's start state.
        _record_contacts(model, data, step, block_geom, com, contacts)

    mujoco.mj_forward(model, data)
    states.append(observe())
    if not contacts or len(plans) != len(grippers):
        raise RuntimeError("The episode did not reach the required contact and release sequence.")
    result = {key: np.stack([state[key] for state in states]) for key in states[0]}
    result.update(time=np.arange(steps + 1) * timestep, gripper_command=np.stack(commands),
                  gripper_applied_wrench=np.stack(wrenches), block_drag_force=np.stack(drag_forces))
    if relay:
        result.update(gripper_names=np.asarray(["gripper", "g2_gripper"]),
                      gripper_plan_start_step=np.asarray(plan_steps),
                      planned_intercept_time=np.asarray([k * timestep + p[0] for k, p in zip(plan_steps, plans)]),
                      planned_intercept_block_state=np.stack([p[1] for p in plans]),
                      planning_block_pose=result["block_pose"][plan_steps],
                      planning_block_velocity=result["block_velocity"][plan_steps])
    else:
        result.update(planned_intercept_time=plans[0][0], planned_intercept_block_state=plans[0][1])
    for name in ("block", "tip_line"):
        velocity = result[f"{name}_velocity"]
        acceleration = np.diff(velocity, axis=0) / timestep
        result[f"{name}_acceleration"] = np.concatenate((np.full_like(velocity[:1], np.nan), acceleration))
    for key, values in zip(("step", "geom", "point", "normal", "force", "torque",
                            "torque_about_com", "distance"), zip(*contacts)):
        result[f"contact_{key}"] = np.asarray(values)
    if not np.isfinite(result["qpos"]).all() or not np.isfinite(result["qvel"]).all():
        raise RuntimeError("Simulation produced a non-finite state.")
    return result


def _load_frame(model, data, trajectory, frame):
    data.time = float(trajectory["time"][frame])
    data.qpos[:] = trajectory["qpos"][frame]
    data.qvel[:] = trajectory["qvel"][frame]
    mujoco.mj_forward(model, data)


def _depth_clouds(model, trajectory):
    data = mujoco.MjData(model)
    block_geom = model.geom("block_geom").id
    stride = max(1, round(CLOUD_PERIOD / model.opt.timestep))
    frames = np.arange(0, len(trajectory["time"]), stride)
    camera_ids = [model.camera(name).id for name in CAMERAS]
    rows, cols = np.indices((HEIGHT, WIDTH))
    points, point_camera, intrinsics, poses, offsets = [], [], [], [], [0]
    with mujoco.Renderer(model, height=HEIGHT, width=WIDTH) as renderer:
        for frame in frames:
            _load_frame(model, data, trajectory, frame)
            frame_poses = []
            count = 0
            for camera_id, camera in zip(camera_ids, CAMERAS):
                renderer.update_scene(data, camera=camera)
                renderer.enable_depth_rendering()
                depth = renderer.render()
                renderer.disable_depth_rendering()
                renderer.enable_segmentation_rendering()
                segmentation = renderer.render()
                renderer.disable_segmentation_rendering()

                f = HEIGHT / (2 * np.tan(np.deg2rad(model.cam_fovy[camera_id]) / 2))
                cx, cy = (WIDTH - 1) / 2, (HEIGHT - 1) / 2
                mask = ((segmentation[..., 0] == block_geom)
                        & (segmentation[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM))
                        & np.isfinite(depth) & (depth > 0))
                z = depth[mask]
                local = np.column_stack(((cols[mask] - cx) * z / f, -(rows[mask] - cy) * z / f, -z))
                rotation = data.cam_xmat[camera_id].reshape(3, 3)
                translation = data.cam_xpos[camera_id]
                world = local @ rotation.T + translation
                points.append(world.astype(np.float32))
                point_camera.append(np.full(len(world), len(frame_poses), dtype=np.uint8))
                count += len(world)
                frame_poses.append(np.column_stack((rotation, translation)))
                if frame == 0:
                    intrinsics.append([[f, 0, cx], [0, f, cy], [0, 0, 1]])
            if count == 0:
                raise RuntimeError(f"The block is invisible to all depth cameras at frame {frame}.")
            offsets.append(offsets[-1] + count)
            poses.append(frame_poses)
    xyz = np.concatenate(points)
    initial_pos = trajectory["block_pose"][0, :3]
    # The initial scan uses an identity block orientation and precedes the contact.
    return dict(cloud_xyz_world=xyz, cloud_offsets=np.asarray(offsets), cloud_state_index=frames,
                cloud_camera_index=np.concatenate(point_camera), camera_names=np.asarray(CAMERAS),
                camera_intrinsics=np.asarray(intrinsics), camera_to_world=np.asarray(poses),
                initial_cloud_xyz_block=(xyz[:offsets[1]] - initial_pos).astype(np.float32))


def _verify(model, data, *, prefix="", all_contact_steps=None, plan_start=0):
    contact_steps = np.unique(data["contact_step"])
    first, last = int(contact_steps[0]), int(contact_steps[-1]) + 1
    dt = model.opt.timestep
    if first < 2 or last >= len(data["time"]) - 1:
        raise RuntimeError("Expected free flight before the grasp and after release.")

    pad_load = np.zeros((len(data["time"]) - 1, 2))
    segment = data["tip_endpoints"][:, 1] - data["tip_endpoints"][:, 0]
    axes = segment / data["opening"][:, None]
    for i, name in enumerate(("left_pad", "right_pad")):
        matches = np.any(data["contact_geom"] == model.geom(prefix + name).id, axis=1)
        steps = data["contact_step"][matches]
        inward = axes[steps] * (1 if i == 0 else -1)
        # Project onto the inward direction of that pad on the jaw axis.
        load = np.einsum("ij,ij->i", data["contact_force"][matches], inward)
        np.add.at(pad_load[:, i], steps, load)
    bilateral = np.all(pad_load > .5, axis=1)
    loaded = np.flatnonzero(bilateral)
    if not len(loaded):
        raise RuntimeError("Both pads must exert opposing forces on the block.")
    runs = np.split(loaded, np.flatnonzero(np.diff(loaded) != 1) + 1)
    hold = max(runs, key=len)
    relative_position = data["block_pose"][hold, :3] - data["tip_line_center"][hold]
    drift = float(np.linalg.norm(relative_position - relative_position[0], axis=1).max())
    if len(hold) * dt < .02 or drift > .005:
        raise RuntimeError(f"Grasp moved {drift:.4f} m relative to the jaws over {len(hold) * dt:.4f} s; "
                           "expected at least 0.02 s with at most 0.005 m drift.")
    data["pad_inward_force"] = pad_load
    data["bilateral_grasp_mask"] = bilateral
    block = model.body("block").id
    mass = float(model.body_mass[block])
    block_velocity = data["block_velocity"][:, :3]
    free_steps = np.ones(len(block_velocity) - 1, dtype=bool)
    free_steps[contact_steps if all_contact_steps is None else all_contact_steps] = False
    expected_free_dv = dt * (model.opt.gravity + data["block_drag_force"] / mass)
    free_error = np.linalg.norm((np.diff(block_velocity, axis=0) - expected_free_dv)[free_steps], axis=1).max()
    initial_jaw_speed = np.linalg.norm(data["tip_line_velocity"][plan_start, :3])
    if initial_jaw_speed > 1e-8 or free_error > 1e-7 or data["time"][first] < data["planned_intercept_time"]:
        raise RuntimeError("Expected a stationary initial gripper and contact-free flight up to interception.")
    before, after = data["block_velocity"][[first, last]]
    impulse = dt * data["contact_force"].sum(axis=0)
    angular_impulse = dt * data["contact_torque_about_com"].sum(axis=0)
    drag_impulse = dt * data["block_drag_force"][first:last].sum(axis=0)
    linear_change = mass * (after[:3] - before[:3] - model.opt.gravity * (last - first) * dt) - drag_impulse
    quat = data["block_pose"][[first, last], 3:]
    rotation = Rotation.from_quat(quat[:, [1, 2, 3, 0]]).as_matrix()
    inertia = rotation @ np.diag(model.body_inertia[block]) @ rotation.transpose(0, 2, 1)
    angular_change = inertia[1] @ after[3:] - inertia[0] @ before[3:]
    linear_error = np.linalg.norm(impulse - linear_change)
    angular_error = np.linalg.norm(angular_impulse - angular_change)
    if (np.linalg.norm(after[:3] - before[:3]) < .1 or np.linalg.norm(after[3:] - before[3:]) < 1
            or linear_error > .01 * np.linalg.norm(impulse)
            or angular_error > .03 * np.linalg.norm(angular_impulse)):
        raise RuntimeError(f"Grasp verification failed: momentum residuals {linear_error}, {angular_error}.")
    return {
        "planned_intercept_s": float(data["planned_intercept_time"]),
        "initial_gripper_speed_m_s": float(initial_jaw_speed),
        "initial_block_velocity_m_s": block_velocity[plan_start].tolist(),
        "max_free_flight_step_velocity_residual_m_s": float(free_error),
        "contact_start_s": float(data["time"][first]),
        "contact_end_s": float(data["time"][last]),
        "contact_substeps": len(contact_steps),
        "bilateral_hold_start_s": float(data["time"][hold[0]]),
        "bilateral_hold_end_s": float(data["time"][hold[-1] + 1]),
        "bilateral_hold_duration_s": len(hold) * dt,
        "hold_block_to_jaw_center_drift_m": drift,
        "hold_mean_inward_pad_force_N": pad_load[hold].mean(axis=0).tolist(),
        "velocity_before_m_s": before[:3].tolist(),
        "velocity_after_m_s": after[:3].tolist(),
        "angular_velocity_before_rad_s": before[3:].tolist(),
        "angular_velocity_after_rad_s": after[3:].tolist(),
        "linear_impulse_N_s": impulse.tolist(),
        "angular_impulse_N_m_s": angular_impulse.tolist(),
        "linear_momentum_residual_N_s": float(linear_error),
        "angular_momentum_residual_N_m_s": float(angular_error),
    }


def _verify_relay(model, data):
    contact_geom = data["contact_geom"]
    gripper_id = np.full(len(contact_geom), -1, dtype=np.int8)
    pad_id = np.full(len(contact_geom), -1, dtype=np.int8)
    stages, forces, masks = [], [], []
    plan_steps = data["gripper_plan_start_step"]
    for i, prefix in enumerate(("", "g2_")):
        for j, side in enumerate(("left", "right")):
            rows = np.any(contact_geom == model.geom(f"{prefix}{side}_pad").id, axis=1)
            gripper_id[rows] = i
            pad_id[rows] = j
        selected = gripper_id == i
        stage = {
            key: (value[selected] if key.startswith("contact_") else
                  value[:, i] if key in GRIPPER_STATE_KEYS else value)
            for key, value in data.items()
        }
        if not np.any(selected):
            raise RuntimeError(f"Gripper {i + 1} never touched the block.")
        stage["planned_intercept_time"] = data["planned_intercept_time"][i]
        summary = _verify(model, stage, prefix=prefix, all_contact_steps=data["contact_step"],
                          plan_start=plan_steps[i])
        summary["gripper_id"] = i
        summary["plan_start_s"] = float(data["time"][plan_steps[i]])
        stages.append(summary)
        forces.append(stage["pad_inward_force"])
        masks.append(stage["bilateral_grasp_mask"])
    if (np.any(gripper_id < 0)
            or not stages[0]["contact_end_s"] < stages[1]["plan_start_s"] < stages[1]["contact_start_s"]):
        raise RuntimeError("Expected the first gripper to release before the second gripper starts.")
    data.update(contact_gripper_id=gripper_id, contact_pad_id=pad_id,
                pad_inward_force=np.stack(forces, axis=1), bilateral_grasp_mask=np.stack(masks, axis=1))
    return {"grippers": stages,
            "relay_free_flight_s": stages[1]["contact_start_s"] - stages[0]["contact_end_s"]}


def collect(path, timestep, launch_xz=DEFAULT_LAUNCH_XZ, *, relay=False):
    xml = _scene_xml(relay)
    model = mujoco.MjModel.from_xml_string(xml)
    trajectory = _simulate(model, timestep, launch_xz, relay=relay)
    summary = _verify_relay(model, trajectory) if relay else _verify(model, trajectory)
    trajectory.update(_depth_clouds(model, trajectory))
    half_size = model.geom("block_geom").size
    cloud_error = np.abs(trajectory["initial_cloud_xyz_block"])
    on_face = np.isclose(cloud_error, half_size, atol=.001)
    within_box = np.all(cloud_error <= half_size + .001, axis=1)
    if not np.all(within_box & on_face.any(axis=1)):
        raise RuntimeError("The initial depth cloud does not match the block surface.")
    for axis in range(3):
        for side in (-1, 1):
            if not np.any(on_face[:, axis] & (side * trajectory["initial_cloud_xyz_block"][:, axis] > 0)):
                raise RuntimeError("The initial depth views did not cover all six block faces.")
    summary["depth_cloud_frames"] = len(trajectory["cloud_state_index"])
    summary["initial_depth_points"] = len(trajectory["initial_cloud_xyz_block"])
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **trajectory, scene_xml=xml, timestep=timestep, schema_version=4 if relay else 3,
                        mujoco_version=mujoco.__version__, verification_json=json.dumps(summary))
    return summary


def replay(path, speed):
    from mujoco import viewer

    with np.load(path, allow_pickle=False) as archive:
        trajectory = {key: archive[key] for key in ("scene_xml", "timestep", "time", "qpos", "qvel")}
    model = mujoco.MjModel.from_xml_string(trajectory["scene_xml"].item())
    model.opt.timestep = trajectory["timestep"].item()
    data = mujoco.MjData(model)
    _load_frame(model, data, trajectory, 0)
    times = trajectory["time"]
    relay = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "g2_gripper") >= 0
    with viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False) as window:
        with window.lock():
            window.cam.lookat[:] = [.55, 0, 1.0] if relay else [.19, 0, .41]
            window.cam.distance = 2.2 if relay else 1.3
            window.cam.azimuth = 115
            window.cam.elevation = -21
        started = time.monotonic()
        while window.is_running():
            elapsed = (time.monotonic() - started) % (times[-1] / speed + .6)
            frame = np.searchsorted(times, elapsed * speed, side="right") - 1
            with window.lock():
                _load_frame(model, data, trajectory, frame)
            window.sync()
            time.sleep(1 / 60)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--out", type=Path, help="Collect a new .npz episode at this path.")
    modes.add_argument("--replay", type=Path, help="Loop an existing episode in the MuJoCo viewer.")
    parser.add_argument("--relay", action="store_true", help="Collect a sequential two-gripper relay.")
    parser.add_argument("--dt", type=float, default=.0001, help="Physics timestep in seconds.")
    parser.add_argument("--launch-xz", type=float, nargs=2, metavar=("VX", "VZ"),
                        default=DEFAULT_LAUNCH_XZ, help="Initial forward and vertical block velocity in m/s.")
    parser.add_argument("--speed", type=float, default=.05, help="Replay speed relative to real time.")
    args = parser.parse_args()
    if args.out is not None:
        if (args.out.suffix.lower() != ".npz"
                or not np.isfinite(args.dt) or not 0 < args.dt <= .001):
            parser.error("--out requires a .npz path and 0 < --dt <= .001.")
        if not np.isfinite(args.launch_xz).all() or args.launch_xz[0] <= 0:
            parser.error("--launch-xz requires finite components and positive VX.")
        print(json.dumps(collect(args.out, args.dt, args.launch_xz, relay=args.relay), indent=2))
        print(f"Saved {args.out.resolve()}")
    else:
        if not np.isfinite(args.speed) or args.speed <= 0:
            parser.error("--speed must be positive and finite.")
        replay(args.replay, args.speed)


if __name__ == "__main__":
    main()
