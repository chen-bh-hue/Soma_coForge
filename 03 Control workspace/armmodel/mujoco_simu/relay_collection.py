"""Collect two sequential floating-gripper interceptions without an environment."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from copy import deepcopy
import json
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .environment_collision import CONTACT_FIELDS, DT, _assets, _contacts, _events, _mesh, _set_launch
from .flight_contact import (
    GRIPPER_FORCE_LIMIT, _apply_gripper_command, _intercept_reference, _observe, _plan_intercept, _smooth_transition,
)
from .free_flight import AIR_DENSITY, GRAVITY
from .grasp_collection import FINGER_DROP, FRICTION, PAD_RADIUS, _grasp_candidates, _model, _phase_data


NAMES = ("gripper", "g2_gripper")
PREFIXES = ("", "g2_")
LIFT = np.array([0., 0., .77])
DURATION = .76
RELEASE_CLEAR = .003
GRIPPER_KEYS = ("gripper_pose", "tip_endpoints", "tip_line_center", "tip_line_velocity", "opening", "opening_rate")


def _relay_model(asset, opening, closed, friction, starts, environment=None):
    # Reuse exactly the same floating-gripper MJCF construction for both slots.
    roots = []
    for i in range(2):
        _, xml = _model(asset, opening[i], closed[i], friction[i], starts[i], environment if i == 0 else None)
        roots.append(ET.fromstring(xml))
    root, extra = roots
    other = deepcopy(extra.find("worldbody/body[@name='gripper']"))
    for element in other.iter():
        if "name" in element.attrib:
            element.set("name", "g2_" + element.get("name"))
        if element.tag == "geom":
            element.set("rgba", ".29 .72 .41 1")
    root.find("worldbody").append(other)
    for motor in extra.findall("actuator/position"):
        motor.set("name", "g2_" + motor.get("name"))
        motor.set("joint", "g2_" + motor.get("joint"))
        root.find("actuator").append(motor)
    for pair in extra.findall("contact/pair"):
        pair.set("geom2", "g2_" + pair.get("geom2"))
        root.find("contact").append(pair)
    root.set("model", f'{asset["asset_id"]}-sequential-two-gripper')
    xml = ET.tostring(root, encoding="unicode")
    files = {Path(asset["mesh"]).name: asset["mesh_bytes"]}
    counterpart = environment.get("asset") if environment else None
    if counterpart:
        files[Path(counterpart["mesh"]).name] = counterpart["mesh_bytes"]
    return mujoco.MjModel.from_xml_string(xml, assets=files), xml


def _align_axis(axis):
    """Minimum rotation of the gripper's lateral axis onto the antipodal line."""
    if axis[1] < 0:
        axis = -axis
    return Rotation.align_vectors(axis[None, :], [[0., 1., 0.]])[0]


def _contacts_by_gripper(model, grouped, base, names):
    if not all(grouped):
        return "missing_gripper_contact"
    if grouped[0][-1][0] >= grouped[1][0][0]:
        return "overlapping_grippers"
    phases, forces, masks, summaries, events = [], [], [], [], []
    merged = {}
    for i, rows in enumerate(grouped):
        contacts = {f"contact_{key}": np.asarray(values) for key, values in zip(CONTACT_FIELDS, zip(*rows))}
        local = {**base, **{key: base[key][:, i] for key in GRIPPER_KEYS},
                 "planned_intercept_time": base["planned_intercept_time"][i]}
        summary = _phase_data(local, model, contacts, int(base["gripper_plan_start_step"][i]),
                              int(base["release_command_step"][i]), pad_prefix=PREFIXES[i])
        if isinstance(summary, str):
            return f"gripper_{i + 1}_{summary}"
        phase_step = local["phase_step"]
        phases.append(phase_step)
        forces.append(local["pad_inward_force"])
        masks.append(local["bilateral_grasp_mask"])
        impact, residual = _events(contacts["contact_step"], base["block_velocity"][:, None],
                                   base["block_pose"][:, None], base["block_drag_force"][:, None],
                                   contacts["contact_force"], contacts["contact_torque_about_com"], [base["mass_kg"]])
        impact["event_gripper_id"] = np.full(len(impact["event_start_step"]), i, dtype=np.int8)
        events.append(impact)
        summary.update(gripper=names[i], gripper_id=i, linear_momentum_residual_N_s=residual,
                       plan_start_s=float(base["gripper_plan_start_step"][i] * DT),
                       planned_intercept_s=float(base["planned_intercept_time"][i]))
        summaries.append(summary)
        contacts["contact_pad_id"] = local["contact_pad_id"]
        contacts["contact_gripper_id"] = np.full(len(rows), i, dtype=np.int8)
        for key, values in contacts.items():
            merged.setdefault(key, []).append(values)
    phase_step = np.stack(phases)
    if phase_step[0, -1] >= base["gripper_plan_start_step"][1]:
        return "first_recontact_after_second_plan"
    if base["gripper_plan_start_step"][1] >= phase_step[1, 0]:
        return "parked_second_gripper_contact"
    base.update({key: np.concatenate(values) for key, values in merged.items()})
    base.update({key: np.concatenate([stage[key] for stage in events]) for key in events[0]})
    base.update(phase_step=phase_step, phase_time=phase_step * DT,
                contact_time=base["contact_step"] * DT, phase_names=np.asarray(
                    ["before_grasp", "after_grasp", "before_release", "after_release"]),
                pad_inward_force=np.stack(forces, axis=1), bilateral_grasp_mask=np.stack(masks, axis=1),
                phase_block_pose=base["block_pose"][phase_step], phase_block_velocity=base["block_velocity"][phase_step],
                phase_gripper_pose=base["gripper_pose"][phase_step], phase_tip_line_velocity=base["tip_line_velocity"][phase_step],
                phase_opening=base["opening"][phase_step])
    return base, {"grippers": summaries, "contact_rows": len(base["contact_step"]),
                  "free_between_grippers_s": float((phase_step[1, 0] - phase_step[0, -1]) * DT)}


def _combine_environment(outcome, environment, rows, states, drag, model, env_body, dynamic):
    if not rows:
        return "no_environment_contact"
    base, summary = outcome
    phases = base["phase_step"]
    first, second = phases[0], phases[1]
    env_contact = {f"contact_{key}": np.asarray(values) for key, values in zip(CONTACT_FIELDS, zip(*rows))}
    step = env_contact["contact_step"]
    prior = step < first[0]
    during_gap = (step >= first[-1]) & (step < second[0])
    after = step >= second[-1]
    if not np.all(prior | during_gap | after):
        return "environment_contact_during_grasp"
    stage = environment["stage"]
    if stage == "before_first":
        if not np.any(prior) or np.any(prior & (step >= base["gripper_plan_start_step"][0])):
            return "wrong_before_first_order"
        if np.any(during_gap & (step >= base["gripper_plan_start_step"][1])):
            return "collision_interrupted_second_approach"
    elif stage == "between":
        if np.any(prior) or not np.any(during_gap) or np.any(during_gap & (step >= base["gripper_plan_start_step"][1])):
            return "wrong_between_order"
    elif np.any(prior | during_gap) or step[0] < second[-1] + round(.007 / DT):
        return "wrong_after_second_order"

    env_pose, env_velocity = (np.stack(column) for column in zip(*states))
    env_drag = np.stack(drag)
    poses = np.stack([base["block_pose"], env_pose], axis=1)
    velocities = np.stack([base["block_velocity"], env_velocity], axis=1)
    drags = np.stack([base["block_drag_force"], env_drag], axis=1)
    masses = [base["mass_kg"], model.body_mass[env_body]] if dynamic else [base["mass_kg"]]
    events, residual = _events(step, velocities, poses, drags, env_contact["contact_force"],
                               env_contact["contact_torque_about_com"], masses)
    order = np.argsort(np.r_[base["contact_step"], step], kind="stable")
    n_grip = len(base["contact_step"])
    for key in env_contact:
        base[key] = np.concatenate([base[key], env_contact[key]])[order]
    base["contact_gripper_id"] = np.r_[base["contact_gripper_id"], np.full(len(step), -1, dtype=np.int8)][order]
    base["contact_pad_id"] = np.r_[base["contact_pad_id"], np.full(len(step), -1, dtype=np.int8)][order]
    base["contact_source"] = np.r_[np.zeros(n_grip, dtype=np.int8), np.ones(len(step), dtype=np.int8)][order]
    base["contact_time"] = base["contact_step"] * DT
    event_order = np.argsort(np.r_[base["event_start_step"], events["event_start_step"]])
    n_events = len(base["event_start_step"])
    for key, value in events.items():
        if key in ("event_pose_before", "event_pose_after", "event_velocity_before", "event_velocity_after"):
            boundaries = base["event_start_step" if key.endswith("before") else "event_end_step"]
            old = poses[boundaries] if "pose" in key else velocities[boundaries]
        else:
            old = base[key]
        # Keep boundaries available while attaching pose and velocity below.
        base[f"_merged_{key}"] = np.concatenate([old, value])[event_order]
    for key in events:
        base[key] = base.pop(f"_merged_{key}")
    base["event_source"] = np.r_[np.zeros(n_events, dtype=np.int8), np.ones(len(events["event_start_step"]), dtype=np.int8)][event_order]
    base["event_gripper_id"] = np.r_[base["event_gripper_id"], np.full(len(events["event_start_step"]), -1, dtype=np.int8)][event_order]
    base["event_environment_phase"] = np.where(base["event_source"] == 0, -1,
        np.where(base["event_start_step"] < first[0], 0, np.where(base["event_start_step"] < second[0], 1, 2)))
    env_a = np.diff(env_velocity, axis=0) / DT
    base.update(environment_kind=environment["kind"], environment_asset_id=environment["asset"]["asset_id"] if environment.get("asset") else "",
                environment_friction=environment["friction"], environment_solref=np.array(environment["solref"]),
                environment_half_size=np.asarray(environment["env_half_size"]), environment_dynamic=dynamic,
                environment_pose=env_pose, environment_velocity=env_velocity,
                environment_acceleration=np.vstack((env_a[0], env_a)), environment_drag_force=env_drag,
                environment_mass_kg=model.body_mass[env_body] if dynamic else np.nan,
                environment_principal_inertia_kg_m2=model.body_inertia[env_body] if dynamic else np.full(3, np.nan),
                environment_principal_axes_quat_wxyz=model.body_iquat[env_body] if dynamic else np.full(4, np.nan),
                event_order=stage)
    event_mask = prior if stage == "before_first" else during_gap if stage == "between" else after
    summary.update(contact_rows=len(order), gripper_contact_rows=n_grip, environment_contact_rows=len(step),
                   environment_first_contact_s=float(step[event_mask][0] * DT),
                   environment_event_count=int(np.count_nonzero(base["event_source"])),
                   environment_linear_momentum_residual_N_s=residual)
    return base, summary


def _episode(asset, vertices, source, candidate, rng, second_friction, *,
             environment=None, second_start=None, reference=None, probe=False, first_lift=0., feedback=False,
             first_delay=0., second_quick=False, second_clearance=RELEASE_CLEAR, recover_second=False):
    _, center2, axis2, _, width2 = candidate
    round_target = asset["family"] == "sphere"
    if round_target:
        center2 = np.zeros(3)
        width2 = float(asset["size_xyz_m"][0])
    friction = np.array([float(source["surface_friction"]), second_friction])
    center1 = source["planned_grasp_center_body"]
    release_reference = int(source["phase_step"][-1])
    expected = source["block_pose"][release_reference, :3] + LIFT
    expected_v = source["block_velocity"][release_reference, :3]
    # The initial parking region is sampled using the source launch as a fixture
    # guide. The second controller does not use that source state to plan.
    lead = float(rng.uniform(.075, .108))
    start2 = expected + expected_v * lead + .5 * GRAVITY * lead**2
    start2[0] += rng.uniform(.005, .055)
    start2[2] += FINGER_DROP + rng.uniform(-.015, .035)
    opening = np.array([float(source["gripper_open_width"]), max(width2, np.ptp(vertices @ axis2)) + .042])
    start2[1] += .100 + .43 * opening[1]
    if reference is not None:
        start2 = reference["gripper_pose"][0, 1, :3].copy()
    if second_start is not None:
        start2 = second_start.copy()
    if probe:
        start2[1] = 4.
    starts = np.stack([source["gripper_pose"][0, :3] + LIFT, start2])
    closed = np.array([source["gripper_command"][:, -1].min(), max(.003, width2 - .023)])
    model, xml = _relay_model(asset, opening, closed, friction, starts, environment)
    data = mujoco.MjData(model)
    block = model.body("block").id
    bodies = [model.body(name).id for name in NAMES]
    tips = [[model.site(f"{p}{side}_tip").id for side in ("left", "right")] for p in PREFIXES]
    motors = [[model.actuator(f"{p}{side}_motor").id for side in ("left", "right")] for p in PREFIXES]
    pads = [{model.geom(f"{p}{side}_pad").id for side in ("left", "right")} for p in PREFIXES]
    initial_pose = source["block_pose"][0].copy()
    initial_pose[:3] += LIFT
    _set_launch(data, model, block, initial_pose, source["block_velocity"][0])
    env_body = model.body("environment").id if environment else None
    dynamic = environment is not None and environment["kind"] == "free_block"
    if dynamic:
        _set_launch(data, model, env_body, environment["env_pose"], environment["env_vel"])
    mass = float(model.body_mass[block])
    drag_factor = -.5 * AIR_DENSITY * asset["drag_coefficient"]
    area = asset["area"]
    sphere_area = np.pi * (asset["size_xyz_m"][0] / 2)**2 if asset["family"] == "sphere" else None

    def drag_for(v, orientation):
        area_speed = (sphere_area * np.linalg.norm(v) if sphere_area is not None else
                      .5 * np.abs(area @ (orientation.T @ v)).sum())
        return drag_factor * area_speed * v

    before = environment is not None and environment["stage"] == "before_first"
    between = environment is not None and environment["stage"] == "between"
    plan_steps = [None if before else int(source["planning_step"]), None]
    plans, observed = [None, None], [None, None]
    source_aperture = source["gripper_command"][:, -1]
    opening_step = int(np.flatnonzero(np.diff(source_aperture) > 1e-10)[0]) + 1
    if first_delay:
        extra = round(first_delay / DT)
        source_aperture = np.insert(source_aperture, opening_step,
                                    np.repeat(source_aperture[opening_step-1], extra))
        opening_step += extra
    release_steps = [opening_step, None]
    reduction = float(source["planned_intercept_block_state"][3] - source["gripper_command"][-1, 7])
    speed_drops = [reduction, min(float(rng.uniform(.24, .48)), .31 / max(mass, .08))]
    end_hold = float(rng.uniform(.068, .085))
    force_limits = np.array([GRIPPER_FORCE_LIMIT, 55. if second_quick else GRIPPER_FORCE_LIMIT])
    if second_quick:
        end_hold = float(rng.uniform(.052, .065))
    if reference is not None:
        speed_drops[1] = float(reference["planned_intercept_block_state"][1, 3] -
                               reference["gripper_command"][-1, 1, 7])
        end_hold = float(reference["release_command_step"][1] * DT - reference["planned_intercept_time"][1])
    rotations = np.zeros((2, 3))
    trim = np.zeros(3)
    corrected_orientation = None
    env_rows, env_states, env_drags = [], [], []
    previous_env = -100000
    second_ready = None
    states, commands, wrenches, drag_forces = [], [], [], []
    grouped = [[], []]
    second_pad_contacts = set()
    wrench_buf = np.empty(6)
    steps = round((DURATION if environment is None else .88) / DT)
    for step in range(steps + 1):
        mujoco.mj_step1(model, data)
        obs = [_observe(model, data, block, body, pair) for body, pair in zip(bodies, tips)]
        state = {key: np.stack([o[key] for o in obs]) if key in GRIPPER_KEYS else value
                 for key, value in obs[0].items()}
        states.append(state)
        if environment:
            speed = np.zeros(6)
            if dynamic:
                raw_velocity = np.empty(6)
                mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, env_body, raw_velocity, 0)
                speed = np.r_[raw_velocity[3:], raw_velocity[:3]]
            env_states.append((np.r_[data.xpos[env_body], data.xquat[env_body]], speed))
        if step == steps:
            break
        if environment and not probe and release_steps[1] is not None and not grouped[1] and step > release_steps[1] + round(.036 / DT):
            return "second_missed"
        if before and plan_steps[0] is None and env_rows and step - previous_env >= round(RELEASE_CLEAR / DT) + 1:
            plan_steps[0] = step
        if (second_ready is None and step >= opening_step and grouped[0]
                and source_aperture[min(step, len(source_aperture)-1)] >= .98 * opening[0]
                and step - grouped[0][-1][0] >= round(RELEASE_CLEAR / DT) + 1
                and (not between or previous_env > grouped[0][-1][0])
                and (not environment or step - previous_env >= round(second_clearance / DT) + 1)):
            second_ready = step
            if not probe:
                plan_steps[1] = step
        output = []
        for i, body in enumerate(bodies):
            if step == plan_steps[i]:
                observed[i] = state
                reference_rot = data.xmat[block].reshape(3, 3).copy()
                omega = state["block_velocity"][3:].copy()

                def future(t):
                    return Rotation.from_rotvec(omega * t).as_matrix() @ reference_rot

                def aim(t):
                    rot = future(t)
                    shaft = np.array([0., 0., FINGER_DROP])
                    if i == 0:
                        first_axis = source["planned_grasp_axis_body"]
                        return rot @ center1 + (_align_axis(rot @ first_axis).apply(shaft) if before else shaft)
                    if round_target:
                        return shaft
                    return rot @ center2 + _align_axis(rot @ axis2).apply(shaft)

                try:
                    plans[i] = _plan_intercept(model, data, block, body, area, grip_offset=aim,
                                               drag_callback=drag_for, maximum_time=.175 if i == 0 else .20,
                                               force_limit=force_limits[i])
                except RuntimeError:
                    return f"gripper_{i + 1}_no_feasible_rendezvous"
                if i == 0 and before:
                    rotations[0] = _align_axis(future(plans[0][0]) @ source["planned_grasp_axis_body"]).as_rotvec()
                if i == 1:
                    if not round_target:
                        rotations[1] = _align_axis(future(plans[i][0]) @ axis2).as_rotvec()
                    release_steps[i] = round((plan_steps[i] * DT + plans[i][0] + end_hold) / DT)
            orientation, angular_velocity = None, None
            if plans[i] is None:
                position, velocity, acceleration, aperture = starts[i], np.zeros(3), np.zeros(3), opening[i]
            else:
                elapsed = (step - plan_steps[i]) * DT
                t = elapsed - plans[i][0]
                position, velocity, acceleration = _intercept_reference(model, plans[i], elapsed,
                    speed_drop=speed_drops[i], retreat_delay=first_delay if i == 0 else 0.)
                if i == 0:
                    aperture = source_aperture[min(step, len(source_aperture) - 1)]
                    if first_lift:
                        # Add a finite upward command while holding; the block
                        # gains vertical velocity only through fingertip forces.
                        elapsed_lift = t - .020
                        duration_lift = .058
                        u = np.clip(elapsed_lift / duration_lift, 0., 1.)
                        position[2] += first_lift * (duration_lift * (u**3 - .5*u**4) +
                                                     max(0., elapsed_lift-duration_lift))
                        velocity[2] += first_lift * u**2 * (3 - 2*u)
                        acceleration[2] += first_lift * 6*u*(1-u) / duration_lift
                else:
                    closure = _smooth_transition(t, -.007, .022) - _smooth_transition(t, end_hold, end_hold + .023)
                    aperture = opening[1] - (opening[1] - closed[1]) * closure
                if i == 1 or before:
                    pitch_duration = .80 * plans[i][0]
                    fraction = np.clip(elapsed / pitch_duration, 0, 1)
                    orientation = Rotation.from_rotvec(rotations[i] * fraction**2 * (3 - 2 * fraction))
                    angular_velocity = rotations[i] * 6 * fraction * (1 - fraction) / pitch_duration
                if i == 1 and feedback and t >= -.029:
                    needs_alignment = len(second_pad_contacts) < 2 if recover_second else not grouped[1]
                    if needs_alignment and t <= .028:
                        attitude = data.xmat[block].reshape(3, 3)
                        shaft = np.array([0., 0., FINGER_DROP])
                        if round_target:
                            correction_rotation = Rotation.identity()
                        elif recover_second:
                            actual_axis = attitude @ axis2
                            planned_axis = orientation.apply([0.,1.,0.])
                            actual_axis *= 1. if np.dot(planned_axis,actual_axis)>=0 else -1.
                            correction_rotation = Rotation.align_vectors(actual_axis[None,:],planned_axis[None,:])[0]*orientation
                        else:
                            correction_rotation = _align_axis(attitude @ axis2)
                        desired = state["block_pose"][:3] + attitude @ center2 + correction_rotation.apply(shaft)
                        expected = plans[i][4] + plans[i][1][3:] * t + .5 * GRAVITY * t**2
                        weight = _smooth_transition(t, -.029, .004)
                        trim = weight * np.clip(desired - expected, -.055, .055)
                        adjustment = (correction_rotation * orientation.inv()).as_rotvec()
                        corrected_orientation = Rotation.from_rotvec(weight * adjustment) * orientation
                    position += trim
                    if corrected_orientation is not None:
                        orientation = corrected_orientation
            output.append(_apply_gripper_command(model, data, body, motors[i], position, velocity, acceleration,
                                                  aperture, open_width=opening[i], orientation=orientation,
                                                  angular_velocity=angular_velocity, force_limit=force_limits[i]))
        command, applied = zip(*output)
        commands.append(command)
        wrenches.append(applied)
        drag = drag_for(state["block_velocity"][:3], data.xmat[block].reshape(3, 3))
        data.xfrc_applied[block, :3] = drag
        drag_forces.append(drag)
        if environment:
            force = np.zeros(3)
            if dynamic:
                other = environment["asset"]
                v = env_states[-1][1][:3]
                attitude = data.xmat[env_body].reshape(3, 3)
                area_speed = .5 * np.abs(other["area"] @ (attitude.T @ v)).sum()
                if other["family"] == "sphere":
                    area_speed = np.pi * (other["size_xyz_m"][0] / 2)**2 * np.linalg.norm(v)
                force = -.5 * AIR_DENSITY * other["drag_coefficient"] * area_speed * v
                data.xfrc_applied[env_body, :3] = force
            env_drags.append(force)
        com = data.xipos[block].copy()
        mujoco.mj_step2(model, data)
        solved = []
        _contacts(model, data, step, block, com, solved, wrench_buf)
        for row in solved:
            if any(g in pads[0] for g in row[1]):
                grouped[0].append(row)
            elif any(g in pads[1] for g in row[1]):
                if environment and (probe or plan_steps[1] is None):
                    return "parked_second_gripper_contact"
                grouped[1].append(row)
                second_pad_contacts.update(g for g in row[1] if g in pads[1])
            else:
                if environment and not probe and (before or between) and plan_steps[1] is not None and not grouped[1]:
                    return "collision_interrupted_second_approach"
                env_rows.append(row)
                previous_env = step
        if probe and second_ready is not None and step >= second_ready + round(.015 / DT):
            if grouped[0][-1][0] >= second_ready or previous_env >= second_ready:
                second_ready = None
            else:
                first = states[second_ready]
                return first["block_pose"], first["block_velocity"]
    if probe:
        return "no_probe_handoff"
    if plan_steps[1] is None:
        return "first_release_not_detected"
    if not all(grouped):
        return "second_missed" if grouped[0] else "first_missed"
    result = {key: np.stack([state[key] for state in states]) for key in states[0]}
    if not np.isfinite(result["qpos"]).all() or not np.isfinite(result["qvel"]).all():
        raise RuntimeError("Simulation produced non-finite coordinates.")
    for i, k in enumerate(plan_steps):
        if np.linalg.norm(result["tip_line_velocity"][:k+1, i], axis=1).max() > 1e-7:
            raise RuntimeError("A gripper moved prior to its rendezvous observation.")
    result.update(time=np.arange(len(states)) * DT, gripper_command=np.asarray(commands),
                  gripper_applied_wrench=np.asarray(wrenches), block_drag_force=np.stack(drag_forces),
                  gripper_names=np.asarray(NAMES), gripper_plan_start_step=np.asarray(plan_steps),
                  planned_intercept_time=np.array([k * DT + plan[0] for k, plan in zip(plan_steps, plans)]),
                  planned_intercept_block_state=np.stack([plan[1] for plan in plans]),
                  planning_block_pose=np.stack([state["block_pose"] for state in observed]),
                  planning_block_velocity=np.stack([state["block_velocity"] for state in observed]),
                  planned_grasp_center_body=np.stack([center1, center2]),
                  planned_grasp_axis_body=np.stack([source["planned_grasp_axis_body"], axis2]),
                  planned_grasp_width=np.array([source["planned_grasp_width"], width2]),
                  scene_xml=xml, timestep=DT, record_dt=DT, gravity=GRAVITY, mass_kg=mass,
                  principal_inertia_kg_m2=model.body_inertia[block].copy(),
                  principal_axes_quat_wxyz=model.body_iquat[block].copy(),
                  pad_radius=PAD_RADIUS, finger_drop=FINGER_DROP, gripper_open_width=opening,
                  surface_friction=friction, release_command_step=np.asarray(release_steps),
                  gripper_force_limit_N=force_limits, programmed_first_hold_extension_s=first_delay)
    for name in ("block", "tip_line"):
        acceleration = np.diff(result[f"{name}_velocity"], axis=0) / DT
        result[f"{name}_acceleration"] = np.concatenate((acceleration[:1], acceleration))
    result.update(initial_pose=result["block_pose"][0], initial_velocity=result["block_velocity"][0],
                  initial_acceleration=result["block_acceleration"][0])
    if environment and any(
            any(group[0][0] <= row[0] <= group[-1][0] for row in env_rows) for group in grouped):
        return "environment_contact_during_grasp"
    outcome = _contacts_by_gripper(model, grouped, result, NAMES)
    if isinstance(outcome, str) or not environment:
        return outcome
    return _combine_environment(outcome, environment, env_rows, env_states, env_drags, model, env_body, dynamic)


def _collect_asset(task):
    source, output, asset, clips, seed, trials = task
    asset_id = asset["asset_id"]
    vertices, faces = _mesh(source / asset["mesh"])
    options = _grasp_candidates(vertices, faces)
    rng = np.random.default_rng(seed)
    episodes, failures, rejected = [], [], Counter()
    saved_sources = []
    for row in clips:
        with np.load(source / row["file"], allow_pickle=False) as archive:
            saved_sources.append({key: archive[key] for key in (
                "gripper_open_width", "gripper_command", "surface_friction", "gripper_pose", "phase_step",
                "block_pose", "block_velocity", "planning_step", "planned_grasp_center_body",
                "planned_grasp_axis_body", "planned_grasp_width", "planned_intercept_block_state")})
    for trial in range(trials):
        result = None
        for attempt in range(1, 43):
            source_index = (trial + (attempt - 1) // 5) % len(clips)
            launch = saved_sources[source_index]
            same = (1., launch["planned_grasp_center_body"], launch["planned_grasp_axis_body"], None,
                    float(launch["planned_grasp_width"]))
            choice = same if attempt % 4 else options[int(rng.integers(min(4, len(options))))]
            outcome = _episode(asset, vertices, launch, choice, rng, FRICTION[(trial + 1) % len(FRICTION)])
            if not isinstance(outcome, str):
                result = outcome
                break
            rejected[outcome] += 1
        if result is None:
            failures.append({"asset_id": asset_id, "trial": trial})
            continue
        data, summary = result
        episode_id = f"{asset_id}-relay-{trial + 1:02d}"
        relative = f"episodes/{episode_id}.npz"
        np.savez_compressed(output / relative, **data, asset_id=asset_id, schema_version=2,
                            source_episode_id=clips[source_index]["episode_id"])
        episodes.append({"episode_id": episode_id, "asset_id": asset_id, "split": asset["split"],
                         "file": relative, "frames": len(data["time"]), "attempts": attempt,
                         "surface_friction": data["surface_friction"].tolist(),
                         "source_episode_id": clips[source_index]["episode_id"], **summary})
    return asset_id, episodes, rejected, failures


def collect(source, output, seed, trials, jobs, limit_per_family=None):
    original = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    assets = _assets(source, original)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError(f"Output directory must be empty: {output}")
    shutil.copytree(source / "models", output / "models")
    (output / "episodes").mkdir()
    grouped = {key: [] for key in assets}
    for episode in original["episodes"]:
        grouped[episode["asset_id"]].append(episode)
    counts, tasks = Counter(), []
    for i, (asset_id, asset) in enumerate(assets.items()):
        if not grouped[asset_id] or (limit_per_family and counts[asset["family"]] >= limit_per_family):
            continue
        tasks.append((source, output, asset, grouped[asset_id], [seed, i], trials))
        counts[asset["family"]] += 1
    rows, gaps, missed = [], [], Counter()
    with (ProcessPoolExecutor(max_workers=jobs) if jobs > 1 else nullcontext()) as pool:
        results = pool.map(_collect_asset, tasks) if pool else map(_collect_asset, tasks)
        for asset_id, episodes, rejected, failures in results:
            rows.extend(episodes); gaps.extend(failures); missed.update(rejected)
            print(f"{asset_id}: {len(episodes)}/{trials} validated relays; total {len(rows)}", flush=True)
    summary = {"asset_count": len({r["asset_id"] for r in rows}), "episode_count": len(rows),
               "frame_count": sum(r["frames"] for r in rows), "contact_rows": sum(r["contact_rows"] for r in rows),
               "episodes_by_split": dict(Counter(r["split"] for r in rows)),
               "rejected_attempts": dict(missed), "unfilled_cases": len(gaps)}
    manifest = {"schema_version": 2, "stage": "two_grippers_sequential_no_environment", "seed": seed,
                "mujoco_version": mujoco.__version__, "physics_dt_s": DT, "record_dt_s": DT,
                "source_manifest": source.resolve().as_posix(), "frames": original["frames"],
                "assets": original["assets"], "episodes": rows, "summary": summary, "unfilled_cases": gaps,
                "gripper_names": list(NAMES)}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("datasets/single_gripper_v1"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261217)
    parser.add_argument("--trials", type=int, default=4)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--limit-per-family", type=int)
    args = parser.parse_args()
    if args.seed < 0 or min(args.trials, args.jobs, args.limit_per_family or 1) < 1:
        parser.error("Use a non-negative seed and positive trial, worker and asset counts.")
    print(json.dumps(collect(args.source, args.out, args.seed, args.trials, args.jobs, args.limit_per_family), indent=2))


if __name__ == "__main__":
    main()
