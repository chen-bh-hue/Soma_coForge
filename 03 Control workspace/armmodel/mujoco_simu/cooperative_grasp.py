"""Collect simultaneous dual-gripper manipulation with independent moving grippers."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from itertools import product
import json
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .environment_collision import CONTACT_FIELDS, DT, EVENT_GAP, SOLIMP, _assets, _contacts, _cross3, _mesh, _quat, _set_launch
from .flight_contact import _apply_gripper_command, _observe, _smooth_transition
from .free_flight import AIR_DENSITY, GRAVITY, RECORD_DT, _vector
from .grasp_collection import FINGER_DROP, PAD_RADIUS
from .relay_collection import GRIPPER_KEYS, NAMES as GRIPPERS, PREFIXES, _relay_model
from .sustained_grasp import KP, MAX_PAD_FORCE, STRIDE, _actions, _coefficients, _local_pose, _reference


ACTIONS = ("settle", "translate", "rotate", "translate_and_rotate", "differential")
ENV_ACTIONS = ("settle", "touch_environment", "withdraw", *ACTIONS[1:])
DIFFERENTIAL_CASES = ("position_offset", "orientation_offset", "combined_offset", "motion_lag")
PAD_HALF_SIZE = np.array([.0055, PAD_RADIUS, .010])


def _dual_candidates(vertices, faces):
    """Find two exterior closing lines with a shared axis and spaced finger positions."""
    triangle = vertices[faces]
    normals = np.cross(triangle[:, 1] - triangle[:, 0], triangle[:, 2] - triangle[:, 0])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    choices = []
    for components in product((-1, 0, 1), repeat=3):
        first = next((c for c in components if c), 0)
        if first != 1:
            continue
        axis = np.asarray(components, dtype=float)
        axis /= np.linalg.norm(axis)
        u = np.cross(axis, np.eye(3)[np.argmin(abs(axis))])
        u /= np.linalg.norm(u)
        basis = np.column_stack([u, np.cross(u, axis)])
        keep = abs(normals @ axis) > 1e-7
        projected, depths, facing = triangle[keep] @ basis, triangle[keep] @ axis, normals[keep] @ axis
        ab, ac = projected[:, 1] - projected[:, 0], projected[:, 2] - projected[:, 0]
        det = ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]
        bounds = vertices @ basis
        grid = [np.linspace(np.min(bounds[:, i])*.72, np.max(bounds[:, i])*.72, 9) for i in range(2)]
        candidates = []
        for xy in product(*grid):
            p = np.asarray(xy)
            df = p - projected[:, 0]
            b = (df[:, 0] * ac[:, 1] - df[:, 1] * ac[:, 0]) / det
            c = (ab[:, 0] * df[:, 1] - ab[:, 1] * df[:, 0]) / det
            inside = (b >= -1e-5) & (c >= -1e-5) & (b+c <= 1+1e-5)
            if np.count_nonzero(inside) < 2:
                continue
            long = depths[inside]
            along = long[:, 0] + b[inside]*(long[:, 1]-long[:, 0]) + c[inside]*(long[:, 2]-long[:, 0])
            lo, hi = np.argmin(along), np.argmax(along)
            width = along[hi] - along[lo]
            strength = min(-facing[inside][lo], facing[inside][hi])
            if width > .013 and strength >= .69:
                center = basis @ p + axis*(along[hi]+along[lo])/2
                candidates.append((center, width, strength))
        best = []
        for i, (p, width_p, n1) in enumerate(candidates):
            for q, width_q, n2 in candidates[i+1:]:
                delta = q-p - axis*np.dot(axis,q-p)
                distance = np.linalg.norm(delta)
                if not .0175 <= distance <= .12:
                    continue
                x = delta / distance
                rotation = np.stack((x, axis, np.cross(x, axis)))
                balance = np.linalg.norm((p+q)/2)
                score = n1+n2 - 31*balance - 5*abs(width_p-width_q) + min(distance, .060)*5
                # Prefer hands that are far enough apart to move without intersecting.
                best.append((score, np.stack((p,q)), np.array([width_p,width_q]), rotation))
        best.sort(key=lambda entry: entry[0], reverse=True)
        choices.extend(best[:8])
    choices.sort(key=lambda entry: entry[0], reverse=True)
    return choices


def _scene(asset, opening, closed, friction, starts, torsion, pad_size, environment=None):
    _, xml = _relay_model(asset, opening, closed, friction, starts, environment)
    root = ET.fromstring(xml)
    root.set("model", f'{asset["asset_id"]}-cooperative-hold')
    for i, name in enumerate(GRIPPERS):
        body = root.find(f"worldbody/body[@name='{name}']")
        rail = body.find("geom")
        rail.set("size", _vector([.0073, opening[i]/2 + PAD_RADIUS+.010,.008]))
        travel = (opening[i]-.001) / 2
        for finger in body.findall("body"):
            finger.find("joint").set("range", _vector([0.,travel]))
            finger.find("geom[@type='capsule']").set("size", ".0035")
            pad = finger.find("geom[@type='sphere']")
            pad.attrib.update(type="box", size=_vector(pad_size))
        for motor in root.findall("actuator/position"):
            if motor.get("name").startswith("g2_") == bool(i):
                motor.attrib.update(ctrlrange=_vector([0.,travel+.045]), forcerange=_vector([-MAX_PAD_FORCE,MAX_PAD_FORCE]))
    for pair in root.findall("contact/pair"):
        if not pair.get("geom2").endswith("_pad"):
            continue
        g = int(pair.get("geom2").startswith("g2_"))
        pair.attrib.update(condim="4", friction=_vector([friction[g],friction[g],torsion[g],0.,0.]),
                           solref=".0030 .9")
    xml = ET.tostring(root, encoding="unicode")
    files = {Path(asset["mesh"]).name: asset["mesh_bytes"]}
    other = environment.get("asset") if environment else None
    if other:
        files[Path(other["mesh"]).name] = other["mesh_bytes"]
    return mujoco.MjModel.from_xml_string(xml, assets=files), xml


def _drag_for_asset(asset, velocity, rotation):
    if asset["family"] == "sphere":
        area_speed = np.pi * (asset["size_xyz_m"][0] / 2)**2 * np.linalg.norm(velocity)
    else:
        area_speed = .5 * np.abs(asset["area"] @ (rotation.T @ velocity)).sum()
    return -.5 * AIR_DENSITY * asset["drag_coefficient"] * area_speed * velocity


def _command_motion(spec, duration, u):
    coefficients, initial, delta = spec
    p,v,a = _reference(coefficients,duration,u)
    progress = u**3*(10.-15.*u+6.*u*u)
    orientation = Rotation.from_rotvec(progress*delta)*initial
    velocity = delta*(30.*u*u*(1.-u)**2/duration)
    acceleration = delta*(60.*u*(1.-u)*(1.-2.*u)/duration**2)
    return p,v,a,orientation,velocity,acceleration


def _differential_pulses(rng, case, attempt):
    position_axis = np.array([rng.uniform(-.7,.7), 0., 1.])
    position_axis /= np.linalg.norm(position_axis)
    orientation_axis = rng.normal(size=3)
    orientation_axis /= np.linalg.norm(orientation_axis)
    scale = 1. if attempt <= 4 else .75 if attempt <= 9 else .55
    displacement = position_axis * rng.uniform(.0035,.0070) * scale
    angle = orientation_axis * np.deg2rad(rng.uniform(4.,9.)) * scale
    if case == "position_offset":
        angle[:] = 0.
    elif case == "orientation_offset":
        displacement[:] = 0.
    elif case == "combined_offset":
        displacement *= .8
        angle *= .8
    lag = round(float(rng.uniform(.105,.165))/DT) if case == "motion_lag" else 0
    first = int(rng.integers(2))
    starts = np.tile(np.rint(np.array([.045,.705])/DT).astype(int)[:,None],(1,2))
    starts[0,1-first] += lag
    starts[1,first] += lag
    signs = (np.ones((2,2)) if lag else np.array([[1.,-1.],[1.,-1.]]))
    signs *= (-1 if first else 1)*np.array([[1.],[-1.]])
    return displacement, angle, starts, signs, lag, round(.49/DT)


def _pulse(step, starts, signs, width):
    """Return the offset multiplier and its first two derivatives in seconds."""
    for start, sign in zip(starts, signs):
        if start < step < start+width:
            duration = width*DT
            rate = np.pi/duration
            s,c = np.sin((step-start)*DT*rate),np.cos((step-start)*DT*rate)
            return sign*np.array([s**4,4*rate*s**3*c,4*rate*rate*(3*s*s*c*c-s**4)])
    return np.zeros(3)


def _differential_result(result, summary, case, plan, base_rotation):
    displacement,angle,starts,signs,lag,width = plan
    start = result["action_boundary_step"][-3]
    end = result["action_boundary_step"][-2]
    simultaneous = result["simultaneous_grasp_mask"]
    fractions = [float(simultaneous[a:b].mean()) for a,b in
                 ((start,end),(end,len(simultaneous)))]
    if min(fractions) < .97:
        return "differential_hold_lost"

    steps = result["physics_step_at_frame"]
    begin, finish = np.searchsorted(steps,[start,end])
    offsets = result["differential_offset_world"][steps.clip(max=len(simultaneous)-1)]
    relative_position = offsets[:,1,:3]-offsets[:,0,:3]
    relative_angle = offsets[:,1,3:]-offsets[:,0,3:]
    tips = result["tip_line_center"]
    target = tips[:,1]-tips[:,0]
    actual_position = target-target[begin]
    poses = result["gripper_pose"]
    rotations = [Rotation.from_quat(poses[:,i][:,[4,5,6,3]]) for i in range(2)]
    relative = rotations[1]*rotations[0].inv()
    actual_angle = (relative*relative[begin].inv()).as_rotvec()

    def comparison(command, actual, direction):
        length = np.linalg.norm(direction)
        if length:
            unit = direction/length
            return np.stack([command@unit,actual@unit],axis=1)
        return np.stack([np.linalg.norm(command,axis=1),np.linalg.norm(actual,axis=1)],axis=1)

    position = comparison(relative_position,actual_position,base_rotation.apply(displacement))
    orientation = comparison(relative_angle,actual_angle,base_rotation.apply(angle))
    active = slice(begin,finish+1)
    position_peak = np.max(np.abs(position[active]),axis=0)
    orientation_peak = np.max(np.abs(orientation[active]),axis=0)
    if ((np.linalg.norm(displacement) and position_peak[1] < .00025) or
        (np.linalg.norm(angle) and orientation_peak[1] < np.deg2rad(.18))):
        return "differential_response_too_small"
    result.update(differential_case=case,differential_pulse_start_step=start+starts,
                  differential_pulse_end_step=start+starts+width,differential_pulse_sign=signs,
                  differential_lag_s=lag*DT,differential_pulse_translation_world=base_rotation.apply(displacement),
                  differential_pulse_rotation_vector_world=base_rotation.apply(angle),
                  differential_relative_position=position,differential_relative_angle_rad=orientation)
    summary.update(differential_case=case,differential_lag_s=lag*DT,
                   differential_position_peaks_m=position_peak.tolist(),
                   differential_orientation_peaks_rad=orientation_peak.tolist(),
                   differential_hold_fraction=fractions[0],recovery_hold_fraction=fractions[1])
    return result,summary


def _body_states(model, body, qpos, qvel):
    joint = model.body_jntadr[body]
    q, v = model.jnt_qposadr[joint], model.jnt_dofadr[joint]
    pose = qpos[:,q:q+7]
    attitude = Rotation.from_quat(pose[:,[4,5,6,3]])
    velocity = np.c_[qvel[:,v:v+3], attitude.apply(qvel[:,v+3:v+6])]
    return pose, velocity


def _environment_result(data, summary, model, block, bodies, env, dynamic, spec, qpos, qvel, drag):
    owner, step = data["contact_gripper_id"], data["contact_step"]
    environmental = owner == -1
    if not np.any(environmental):
        return "missed_environment"
    unique = np.unique(step[environmental])
    splits = np.flatnonzero(np.diff(unique) > round(EVENT_GAP/DT)+1)+1
    groups = np.split(unique,splits)
    starts = np.array([group[0] for group in groups])
    ends = np.array([group[-1]+1 for group in groups])
    env_steps = step[environmental]
    simultaneous = data["simultaneous_grasp_mask"]
    if np.mean(simultaneous[unique]) < .97 or not simultaneous[starts[0]]:
        return "not_jointly_held_at_contact"
    touch_start, touch_end = data["action_boundary_step"][[1,3]]
    complete = ends+round(EVENT_GAP/DT) < len(qpos)
    if not np.any((starts>=touch_start)&(starts<touch_end)&complete):
        return "no_completed_touch_in_programmed_window"
    points = data["contact_force"]
    if np.linalg.norm(points[environmental],axis=1).max() < .08:
        return "environment_force_too_small"

    pose, velocity = _body_states(model,block,qpos,qvel)
    grippers = [_body_states(model,body,qpos,qvel) for body in bodies]
    grip_pose,grip_velocity = (np.stack(a,axis=1) for a in zip(*grippers))
    if dynamic:
        env_pose,env_velocity = _body_states(model,env,qpos,qvel)
    else:
        env_pose = np.tile(spec["env_pose"],(len(qpos),1))
        env_velocity = np.zeros((len(qpos),6))
    impulse_env, impulse_grip, impulse_angular = [],[],[]
    residual_max = 0.
    for a,b in zip(starts,ends):
        relevant = (step>=a)&(step<b)
        e, g = relevant & environmental, relevant & ~environmental
        e_impulse = DT * points[e].sum(axis=0)
        g_impulse = DT * points[g].sum(axis=0)
        impulse_env.append(e_impulse)
        impulse_grip.append(g_impulse)
        impulse_angular.append(DT*data["contact_torque_about_com"][e].sum(axis=0))
        dv = velocity[b,:3]-velocity[a,:3]-GRAVITY*(b-a)*DT
        expected = e_impulse+g_impulse+DT*data["block_drag_force"][a:b].sum(axis=0)
        residual_max = max(residual_max,float(np.linalg.norm(data["mass_kg"]*dv-expected)))
        if dynamic:
            dv = env_velocity[b,:3]-env_velocity[a,:3]-GRAVITY*(b-a)*DT
            expected = -e_impulse+DT*drag[a:b].sum(axis=0)
            residual_max = max(residual_max,float(np.linalg.norm(model.body_mass[env]*dv-expected)))
    if residual_max > 1e-7:
        raise RuntimeError(f"Environmental contact event momentum residual: {residual_max:g}")
    frames = data["physics_step_at_frame"]
    data.update(contact_source=environmental.astype(np.int8),
                environment_kind=spec["kind"], environment_asset_id=spec["asset"]["asset_id"] if spec.get("asset") else "",
                environment_pose=env_pose[frames], environment_velocity=env_velocity[frames],
                environment_initial_pose=env_pose[0], environment_initial_velocity=env_velocity[0],
                environment_dynamic=dynamic, environment_half_size=np.asarray(spec["env_half_size"]),
                environment_mass_kg=model.body_mass[env] if dynamic else np.nan,
                environment_principal_inertia_kg_m2=model.body_inertia[env] if dynamic else np.full(3,np.nan),
                environment_drag_force=drag, environment_friction=spec["friction"],
                environment_solref=np.asarray(spec["solref"]), environment_solimp=np.asarray(SOLIMP),
                environment_event_start_step=starts,environment_event_end_step=ends,
                environment_event_start_time=starts*DT,environment_event_end_time=ends*DT,
                environment_event_complete=complete,environment_event_impulse=np.stack(impulse_env),
                environment_event_gripper_impulse=np.stack(impulse_grip),
                environment_event_angular_impulse=np.stack(impulse_angular),
                environment_event_block_pose_before=pose[starts],environment_event_block_pose_after=pose[ends],
                environment_event_block_velocity_before=velocity[starts],environment_event_block_velocity_after=velocity[ends],
                environment_event_gripper_pose_before=grip_pose[starts],environment_event_gripper_pose_after=grip_pose[ends],
                environment_event_gripper_velocity_before=grip_velocity[starts],
                environment_event_gripper_velocity_after=grip_velocity[ends],
                environment_event_environment_pose_before=env_pose[starts],
                environment_event_environment_pose_after=env_pose[ends],
                environment_event_environment_velocity_before=env_velocity[starts],
                environment_event_environment_velocity_after=env_velocity[ends],
                planned_environment_touch_delta=spec["touch_delta"],
                planned_environment_touch_rotation_rad=spec["touch_rotation"])
    summary.update(gripper_contact_rows=int(np.count_nonzero(~environmental)), environment_contact_rows=len(env_steps),
                   environment_event_count=len(starts),environment_residual_N_s=residual_max,
                   environment_first_contact_s=float(starts[0]*DT),environment_friction=spec["friction"],
                   environment_kind=spec["kind"],environment_asset_id=data["environment_asset_id"],
                   environment_half_size_m=spec["env_half_size"].tolist(),
                   jointly_held_environment_step_fraction=float(simultaneous[unique].mean()))
    return data, summary


def _episode(asset, setup, rng, trial, attempt, *, rescue=False, probe=False, environment=None, lift_height=0.,
             differential_case=None):
    _, centers, widths, basis = setup
    yaw = Rotation.from_rotvec([0, 0, rng.uniform(-.65,.65)])
    p0 = np.r_[rng.uniform(-.12,.12,2),rng.uniform(.86,1.03)+lift_height]
    # The planned fixtures are two different closing lines in the same object frame.
    initial_body = yaw*Rotation.from_matrix(basis)
    offsets = centers @ basis.T
    root_offset = offsets + [0.,0.,FINGER_DROP]
    initial_positions = p0+yaw.apply(root_offset)
    opening = widths + .038
    light_sphere = rescue and asset["family"]=="sphere" and asset["mass_kg"] < .040
    pad_size = np.array([.0043,PAD_RADIUS,.009]) if light_sphere else PAD_HALF_SIZE
    squeeze = .008 if light_sphere else .025 if rescue else .020
    closed = np.maximum(.003, widths-squeeze)
    friction = np.array([.68,.83]) + rng.uniform(-.05,.13,2)
    if attempt > 6:
        friction = np.maximum(friction,.91)
    torsion = rng.uniform(.0017,.0047,2)
    model, xml = _scene(asset,opening,closed,friction,initial_positions,torsion,pad_size,environment)
    data = mujoco.MjData(model)
    block = model.body("block").id
    bodies = [model.body(name).id for name in GRIPPERS]
    tips = [[model.site(f"{p}{side}_tip").id for side in ("left","right")] for p in PREFIXES]
    joints = [[model.joint(f"{p}{side}_slide").qposadr.item() for side in ("left","right")] for p in PREFIXES]
    motors = [[model.actuator(f"{p}{side}_motor").id for side in ("left","right")] for p in PREFIXES]
    pad_ids = {model.geom(f"{p}{side}_pad").id:(i,j) for i,p in enumerate(PREFIXES)
               for j,side in enumerate(("left","right"))}
    _set_launch(data,model,block,np.r_[p0,_quat(initial_body)],np.zeros(6))
    for body, position in zip(bodies,initial_positions):
        _set_launch(data,model,body,np.r_[position,_quat(yaw)],np.zeros(6))
    env = model.body("environment").id if environment else None
    env_dynamic = environment is not None and environment["kind"] == "free_block"
    if env_dynamic:
        _set_launch(data,model,env,environment["env_pose"],environment["env_vel"])
        env_vaddr = int(model.jnt_dofadr[model.body_jntadr[env]])
    mass = float(model.body_mass[block])
    holding_force = np.minimum(22.,np.maximum(5.,mass*(16.+3.*rng.random())/(4.*min(friction))+rng.uniform(3.8,6.7,2)))
    if light_sphere:
        holding_force = rng.uniform(1.8,3.4,2)
    strength = float(rng.uniform(.70,1.11)) if attempt < 7 else float(rng.uniform(.55,.79))
    differential = float(rng.uniform(.0017,.0044)) if attempt < 8 else float(rng.uniform(.0011,.0026))
    if rescue:
        strength *= .85
        differential *= .78
    stagger = rng.choice([-1,1])*float(rng.uniform(.0005,.005) if rescue else rng.uniform(.002,.016))
    closing_begin = .018+np.array([max(0.,-stagger),max(0.,stagger)])
    closing_end = closing_begin+.050
    plan = _differential_pulses(rng,differential_case,attempt) if differential_case else None
    commanded_offsets, commanded_kinematics = [], []
    states, sample_steps, commands, applied_wrenches, loads, effort_log, ctrl_log, drag_log = [],[],[],[],[],[],[],[]
    rows, contact_grippers, contact_pads = [],[],[]
    physics_qpos, physics_qvel, environment_drag = [], [], []
    motion_begin= None
    boundaries = np.empty(0,dtype=int)
    clamped = 0
    lost = 0
    current = 0
    wrench = np.empty(6)
    area = asset["area"]
    sphere_area = np.pi*(asset["size_xyz_m"][0]/2)**2 if asset["family"]=="sphere" else None
    drag_coeff = -.5*AIR_DENSITY*asset["drag_coefficient"]
    max_duration = 4.45 if environment or plan else 3.35
    for step in range(round(max_duration/DT)+1):
        mujoco.mj_step1(model,data)
        when = step*DT
        if environment:
            physics_qpos.append(data.qpos.copy())
            physics_qvel.append(data.qvel.copy())
        if step % STRIDE == 0:
            obs=[_observe(model,data,block,body,tip) for body,tip in zip(bodies,tips)]
            states.append({key:np.stack([o[key] for o in obs]) if key in GRIPPER_KEYS else value
                           for key,value in obs[0].items()})
            sample_steps.append(step)
        if motion_begin is not None and step==boundaries[-1]:
            break
        if probe and motion_begin is not None and step == boundaries[1]:
            return {"pose": states[-1]["block_pose"], "settle_time": when}
        if motion_begin is None and step % STRIDE == 0:
            if when >= closing_end.max()+.020 and clamped >= round(.012/DT):
                motion_begin = step
                p = p0+.5*GRAVITY*when**2
                lengths, actions = _actions(p, GRAVITY*when, GRAVITY, rng, strength, trial)
                if plan:
                    coefficients, attitude, turn = actions[-2]
                    end = _reference(coefficients,lengths[-2]*DT,1.)[0]
                    differential_base_rotation = Rotation.from_rotvec(turn)*attitude
                    idle = np.zeros(3)
                    lengths = np.r_[lengths[:-1],280*STRIDE,44*STRIDE]
                    actions = actions[:-1]+[(_coefficients(end,idle,idle,end,d*DT),differential_base_rotation,idle)
                                            for d in lengths[-2:]]
                if environment:
                    planned_stop = _reference(actions[0][0],lengths[0]*DT,1.)[0]
                    approach, retreat = environment["touch_steps"]
                    end = planned_stop + environment["touch_delta"]
                    idle = np.zeros(3)
                    spin = environment["touch_rotation"]
                    outbound = (_coefficients(planned_stop,idle,idle,end,approach*DT),Rotation.identity(),spin)
                    inbound = (_coefficients(end,idle,idle,planned_stop,retreat*DT),Rotation.from_rotvec(spin),-spin)
                    # Once withdrawn, keep the remaining waypoints on the safe
                    # side of the contact excursion while preserving tangential moves.
                    normal = environment["touch_delta"]/np.linalg.norm(environment["touch_delta"])
                    previous = planned_stop.copy()
                    for i in range(1,len(actions)):
                        original,attitude,turn = actions[i]
                        target = _reference(original,lengths[i]*DT,1.)[0]
                        offset = np.dot(target-planned_stop,normal)
                        target -= max(0., offset-.008)*normal
                        actions[i] = (_coefficients(previous,idle,idle,target,lengths[i]*DT),attitude,turn)
                        previous = target
                    actions[1:1] = [outbound,inbound]
                    lengths = np.insert(lengths,1,[approach,retreat])
                boundaries = motion_begin+np.r_[0,np.cumsum(lengths)]
            elif when > .205:
                return "no_joint_hold"
        if motion_begin is None:
            p = p0+.5*GRAVITY*when**2
            velocity,acceleration = when*GRAVITY,GRAVITY
            rotation = yaw
            omega,alpha = np.zeros(3),np.zeros(3)
            profile = [_smooth_transition(when,a,b) for a,b in zip(closing_begin,closing_end)]
            apertura = opening-(opening-closed)*np.asarray(profile)
            diff, diff_v, diff_a = 0.,0.,0.
        else:
            if step == boundaries[current+1]:
                current += 1
            duration = lengths[current]*DT
            u = (step-boundaries[current])*DT/duration
            p,velocity,acceleration,delta_rot,omega,alpha = _command_motion(actions[current],duration,u)
            rotation = delta_rot*yaw
            apertura = closed
            sn, cs = np.sin(np.pi*u),np.cos(np.pi*u)
            legacy_diff = not plan and current == len(actions)-1
            diff = differential*sn**4 if legacy_diff else 0.
            diff_v = differential*4*np.pi*sn**3*cs/duration if legacy_diff else 0.
            diff_a = differential*4*np.pi**2*(3*sn*sn*cs*cs-sn**4)/duration**2 if legacy_diff else 0.
        cs, ws, actuators = [],[],[]
        if plan:
            offset_targets, kinematic_targets = [], []
        active_pulse = bool(plan and motion_begin is not None and current == len(actions)-2)
        for i, body in enumerate(bodies):
            sign = 1 if i else -1
            hand_rotation, hand_omega = rotation, omega
            if active_pulse:
                displacement,angle,starts,signs,_,width = plan
                multiplier,rate,accel = _pulse(step-boundaries[current],starts[:,i],signs[:,i],width)
                linear,angular = rotation.apply(np.stack([displacement,angle]))
                hand_rotation = Rotation.from_rotvec(multiplier*angular)*rotation
                hand_omega = rate*angular
                arm = hand_rotation.apply([0.,0.,FINGER_DROP])
                offset = rotation.apply(offsets[i])+multiplier*linear+arm
                rotational_velocity = _cross3(hand_omega,arm)
                rel_v = rate*linear+rotational_velocity
                rel_a = accel*linear+_cross3(accel*angular,arm)+_cross3(hand_omega,rotational_velocity)
                offset_targets.append(np.r_[multiplier*linear,multiplier*angular])
            else:
                offset = rotation.apply(root_offset[i]+[0.,0.,sign*diff])
                rel_v = rotation.apply([0.,0.,sign*diff_v])
                rel_a = rotation.apply([0.,0.,sign*diff_a])
                if plan:
                    offset_targets.append(np.zeros(6))
            pos = p+offset
            rotational_velocity = _cross3(omega,offset)
            vel = velocity+rotational_velocity+rel_v
            acc = acceleration+_cross3(alpha,offset)+_cross3(omega,rotational_velocity)+2*_cross3(omega,rel_v)+rel_a
            command, applied = _apply_gripper_command(model,data,body,motors[i],pos,vel,acc,apertura[i],
                open_width=opening[i],orientation=hand_rotation,angular_velocity=hand_omega)
            if plan:
                kinematic_targets.append(np.r_[acc,hand_omega])
            servo = data.ctrl[motors[i]].copy()
            if motion_begin is not None:
                blend = _smooth_transition((step-motion_begin)*DT,0,.055)
                # Different normal-force commands expose how the load redistributes in the final action.
                force = holding_force[i]*(1+sign*.16*np.sin(2*np.pi*u)) if legacy_diff else holding_force[i]
                servo = (1.-blend)*servo + blend*(data.qpos[joints[i]]+force/KP)
                data.ctrl[motors[i]]=servo
                command[-1]=opening[i]-servo.sum()
            cs.append(command); ws.append(applied); actuators.append(servo)
        if plan:
            commanded_offsets.append(offset_targets)
            commanded_kinematics.append(kinematic_targets)
        v = data.qvel[:3]
        local = data.xmat[block].reshape(3,3).T @ v
        area_speed = sphere_area*np.linalg.norm(v) if sphere_area is not None else .5*np.abs(area @ local).sum()
        drag = drag_coeff*area_speed*v
        data.xfrc_applied[block,:3] = drag
        if environment:
            force = np.zeros(3)
            if env_dynamic:
                env_velocity = data.qvel[env_vaddr:env_vaddr+3]
                force = _drag_for_asset(environment["asset"],env_velocity,data.xmat[env].reshape(3,3))
                data.xfrc_applied[env,:3] = force
            environment_drag.append(force)
        points = data.site_xpos[tips]
        line = points[:,1]-points[:,0]
        axes = line/np.linalg.norm(line,axis=1,keepdims=True)
        commands.append(cs);applied_wrenches.append(ws);ctrl_log.append(actuators);drag_log.append(drag)
        com = data.xipos[block].copy()
        mujoco.mj_step2(model,data)
        effort_log.append(data.actuator_force[motors].copy())
        lo = len(rows)
        _contacts(model,data,step,block,com,rows,wrench)
        inward = np.zeros((2,2))
        for row in rows[lo:]:
            g1,g2=row[1]
            gripper,pad=pad_ids.get(g1,pad_ids.get(g2,(-1,-1)))
            contact_grippers.append(gripper);contact_pads.append(pad)
            if gripper >= 0:
                inward[gripper,pad]+=(1 if pad==0 else -1)*float(axes[gripper]@row[4])
            elif motion_begin is None or step < boundaries[1]:
                return "environment_contact_before_manipulation"
        loads.append(inward)
        clamped = clamped+1 if np.all(inward>.45) else 0
        if motion_begin is not None:
            lost = 0 if clamped else lost+1
            if lost > round(.017/DT):
                return "joint_hold_lost"
    if motion_begin is None or step != boundaries[-1] or not rows:
        return "incomplete_actions"
    result = {key:np.stack([obs[key] for obs in states]) for key in states[0]}
    loads = np.stack(loads)
    bilateral = np.all(loads>.45,axis=2)
    simultaneous = np.all(bilateral,axis=1)
    fraction = float(simultaneous[motion_begin:].mean())
    if fraction < .965 or not simultaneous[-1]:
        return "incomplete_overlap"
    # Both rails use a narrow x section. Reject runs in which the fingers intrude
    # into each other's contact band, which is outside this dataset's model.
    tip_positions = result["tip_endpoints"][motion_begin//STRIDE:]
    pair_distances = np.linalg.norm(tip_positions[:,0,:,None,:]-tip_positions[:,1,None,:,:],axis=-1)
    if pair_distances.min() < .011:
        return "fingers_too_close"
    contacts = {f"contact_{key}":np.asarray(values) for key,values in zip(CONTACT_FIELDS,zip(*rows))}
    drag_log = np.stack(drag_log)
    residual = np.linalg.norm(mass*(result["block_velocity"][-1,:3]-GRAVITY*step*DT)-
                              DT*(contacts["contact_force"].sum(axis=0)+drag_log.sum(axis=0)))
    if residual > 1e-7 or not np.isfinite(result["qpos"]).all():
        raise RuntimeError(f"Invalid dual-gripper dynamics: residual {residual:g}")
    for key in ("block_velocity","tip_line_velocity"):
        accel=np.diff(result[key],axis=0)/RECORD_DT
        result[key.replace("velocity","acceleration")]=np.concatenate((accel[:1],accel),axis=0)
    rel=np.stack([_local_pose(result["block_pose"],result["gripper_pose"][:,i]) for i in range(2)],axis=1)
    start_i=motion_begin//STRIDE
    d=np.linalg.norm(rel[:,:,:3]-rel[start_i,:,:3],axis=2)
    r=np.stack([(Rotation.from_quat(rel[start_i,i,[4,5,6,3]]).inv()*
                 Rotation.from_quat(rel[:,i][:,[4,5,6,3]])).magnitude() for i in range(2)],axis=1)
    owner=np.asarray(contact_grippers,dtype=np.int8)
    first=np.array([contacts["contact_step"][owner==i][0] for i in range(2)])
    first_bilateral=np.array([np.flatnonzero(bilateral[:,i])[0] for i in range(2)])
    idx=boundaries//STRIDE
    action_names = (*ACTIONS[:-1],differential_case,"recovery") if plan else ENV_ACTIONS if environment else ACTIONS
    result.update(contacts,time=np.asarray(sample_steps)*DT,physics_step_at_frame=np.asarray(sample_steps),
                  gripper_command=np.asarray(commands),gripper_applied_wrench=np.asarray(applied_wrenches),
                  finger_servo_target=np.asarray(ctrl_log),finger_actuator_force=np.asarray(effort_log),
                  pad_inward_force=loads,bilateral_grasp_mask=bilateral,simultaneous_grasp_mask=simultaneous,
                  contact_gripper_id=owner,contact_pad_id=np.asarray(contact_pads,dtype=np.int8),
                  contact_time=contacts["contact_step"]*DT,block_drag_force=drag_log,block_pose_in_gripper=rel,
                  relative_displacement=d,relative_rotation_rad=r,action_names=np.asarray(action_names),
                  action_boundary_step=boundaries,action_boundary_time=boundaries*DT,
                  action_block_pose=result["block_pose"][idx],action_block_velocity=result["block_velocity"][idx],
                  action_gripper_pose=result["gripper_pose"][idx],action_gripper_velocity=result["tip_line_velocity"][idx],
                  first_contact_time=first*DT,first_bilateral_time=first_bilateral*DT,gripper_names=np.asarray(GRIPPERS),
                  planned_grasp_centers_body=centers,pad_half_size=pad_size,pad_radius=PAD_RADIUS,finger_drop=FINGER_DROP,
                  gripper_open_width=opening,requested_closing_start=closing_begin,surface_friction=friction,
                  torsional_friction_m=torsion,finger_load_target=holding_force,differential_amplitude_m=(
                      np.linalg.norm(plan[0]) if plan else differential),
                  mass_kg=mass,gravity=GRAVITY,timestep=DT,record_dt=RECORD_DT,scene_xml=xml)
    summary = dict(duration_s=step*DT,hold_duration_s=(step-motion_begin)*DT,hold_start_s=motion_begin*DT,
                       simultaneous_fraction=fraction,first_contact_s=(first*DT).tolist(),frames=len(sample_steps),
                       contact_rows=len(rows),surface_friction=friction.tolist(),
                       max_relative_displacement_m=d[start_i:].max(axis=0).tolist(),
                       max_relative_rotation_rad=r[start_i:].max(axis=0).tolist(),
                       min_tip_separation_m=float(pair_distances.min()),linear_momentum_residual_N_s=float(residual))
    if environment:
        return _environment_result(result, summary, model, block, bodies, env, env_dynamic, environment,
                                   np.stack(physics_qpos), np.stack(physics_qvel), np.stack(environment_drag))
    if plan:
        result.update(differential_offset_world=np.asarray(commanded_offsets),
                      gripper_command_linear_acceleration_angular_velocity=np.asarray(commanded_kinematics))
        return _differential_result(result,summary,differential_case,plan,differential_base_rotation*yaw)
    return result,summary


def _collect_asset(task):
    source,output,asset,seed,indices,rescue,differential_data,attempts,accepted_examples = task
    vertices,faces=_mesh(source/asset["mesh"])
    candidates=_dual_candidates(vertices,faces)
    rng=np.random.default_rng(seed)
    rows,gaps,rejected=[],[],Counter()
    for trial in indices:
        case = DIFFERENTIAL_CASES[trial % len(DIFFERENTIAL_CASES)] if differential_data else None
        preferred = []
        for path in accepted_examples:
            with np.load(output/path,allow_pickle=False) as previous:
                centers = previous["planned_grasp_centers_body"]
            preferred.extend(i for i,candidate in enumerate(candidates)
                             if np.allclose(centers,candidate[1],rtol=0,atol=1e-8))
        for attempt in range(1,attempts+1):
            if not candidates:
                rejected["no_distinct_grasp_lines"]+=1
                break
            relaxed = rescue or (differential_data and attempt >= 6)
            limit=min(len(candidates),18 if relaxed and asset["family"]=="sphere" else 48 if relaxed else 16)
            if preferred and attempt%2:
                index = preferred[(attempt//2)%len(preferred)]
            else:
                index = int(rng.integers(limit)) if relaxed else (trial+attempt-1)%limit
            motion_variant = trial+int(rng.integers(3)) if rescue and case else trial
            outcome=_episode(asset,candidates[index],rng,motion_variant,attempt,rescue=relaxed,differential_case=case)
            if not isinstance(outcome,str):
                break
            rejected[outcome]+=1
        if not candidates or isinstance(outcome,str):
            gap = dict(asset_id=asset["asset_id"],trial=trial)
            if case:
                gap["differential_case"] = case
            gaps.append(gap)
            continue
        data,summary=outcome
        tag = case or "cooperative"
        sequence = trial//len(DIFFERENTIAL_CASES) if case else trial
        episode_id=f'{asset["asset_id"]}-{tag}-{sequence+1:02d}'
        relative=f"episodes/{episode_id}.npz"
        np.savez_compressed(output/relative,**data,asset_id=asset["asset_id"],schema_version=1)
        rows.append(dict(episode_id=episode_id,asset_id=asset["asset_id"],split=asset["split"],file=relative,attempts=attempt,**summary))
    return asset["asset_id"],rows,gaps,rejected


def collect(source,output,seed,jobs,trials,limit,retry_missing=False,*,differential_data=False,attempts=24):
    prior=json.loads((source/"manifest.json").read_text(encoding="utf-8"))
    assets=_assets(source,prior)
    output.mkdir(parents=True,exist_ok=True)
    previous = None
    pending = {}
    examples = {}
    stage = "two_grippers_differential_no_environment" if differential_data else "two_grippers_sustained_no_environment"
    if retry_missing:
        previous = json.loads((output/"manifest.json").read_text(encoding="utf-8"))
        if previous["stage"] != stage:
            raise ValueError("Cannot retry a different dataset.")
        for item in previous["unfilled_cases"]:
            pending.setdefault(item["asset_id"], []).append(item["trial"])
        if not pending:
            return previous["summary"]
        if differential_data:
            for episode in previous["episodes"]:
                key = (episode["asset_id"],episode["differential_case"])
                examples.setdefault(key,[]).append(episode["file"])
    else:
        if any(output.iterdir()):
            raise ValueError(f"Output directory must be empty: {output}")
        shutil.copytree(source/"models",output/"models")
        (output/"episodes").mkdir()
    tasks,family,skipped=[],Counter(),set()
    for i,asset in enumerate(assets.values()):
        if retry_missing and asset["asset_id"] not in pending:
            continue
        if limit and family[asset["family"]]>=limit:
            skipped.add(asset["asset_id"])
            continue
        family[asset["family"]]+=1
        count = trials*len(DIFFERENTIAL_CASES) if differential_data else trials
        indices=pending[asset["asset_id"]] if retry_missing else range(count)
        if retry_missing and differential_data:
            for trial in indices:
                case = DIFFERENTIAL_CASES[trial % len(DIFFERENTIAL_CASES)]
                saved = examples.get((asset["asset_id"],case),[])
                tasks.append((source,output,asset,[seed,i,trial],[trial],True,True,attempts,saved))
        else:
            tasks.append((source,output,asset,[seed,i],indices,retry_missing,differential_data,attempts,[]))
    accepted=list(previous["episodes"]) if previous else []
    missing=[gap for gap in previous["unfilled_cases"] if gap["asset_id"] in skipped] if previous else []
    rejected=Counter(previous["summary"]["rejected_attempts"]) if previous else Counter()
    with (ProcessPoolExecutor(max_workers=jobs) if jobs>1 else nullcontext()) as pool:
        for asset_id,rows,gaps,misses in (pool.map(_collect_asset,tasks) if pool else map(_collect_asset,tasks)):
            accepted.extend(rows);missing.extend(gaps);rejected.update(misses)
            print(f"{asset_id}: {len(rows)}/{len(rows)+len(gaps)}; total {len(accepted)}",flush=True)
    accepted.sort(key=lambda row:row["episode_id"])
    summary=dict(asset_count=len({r["asset_id"] for r in accepted}),episode_count=len(accepted),
                 frame_count=sum(r["frames"] for r in accepted),contact_rows=sum(r["contact_rows"] for r in accepted),
                 episodes_by_split=dict(Counter(r["split"] for r in accepted)),
                 rejected_attempts=dict(rejected),unfilled_cases=len(missing))
    manifest=dict(schema_version=1,stage=stage,
                  seed=previous["seed"] if previous else seed,
                  retry_seeds=[*previous.get("retry_seeds",[]),seed] if previous else [],
                  source_manifest=(source/"manifest.json").as_posix(),physics_dt_s=DT,record_dt_s=RECORD_DT,
                  mujoco_version=mujoco.__version__,frames=prior["frames"],assets=prior["assets"],
                  action_names=list(ACTIONS),gripper_names=list(GRIPPERS),episodes=accepted,summary=summary,unfilled_cases=missing)
    if differential_data:
        summary["episodes_by_case"] = dict(Counter(r["differential_case"] for r in accepted))
        manifest["action_names"] = [*ACTIONS[:-1],*DIFFERENTIAL_CASES,"recovery"]
        manifest["differential_cases"] = list(DIFFERENTIAL_CASES)
    (output/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--jobs",type=int,default=1)
    parser.add_argument("--trials",type=int,help="Trajectories per asset, or per asset and differential case")
    parser.add_argument("--attempts",type=int,default=24)
    parser.add_argument("--differential",action="store_true",help="Collect isolated asynchronous grasp motions")
    parser.add_argument("--seed",type=int,default=20261221)
    parser.add_argument("--limit-per-family",type=int)
    parser.add_argument("--retry-missing",action="store_true")
    args=parser.parse_args()
    source = args.source or Path("datasets/cooperative_grasp_v1" if args.differential else "datasets/sustained_grasp_v1")
    trials = args.trials if args.trials is not None else 2 if args.differential else 8
    if args.seed<0 or min(args.jobs,trials,args.attempts)<1 or (args.limit_per_family is not None and args.limit_per_family<1):
        parser.error("Use a nonnegative seed and positive counts.")
    print(json.dumps(collect(source,args.out,args.seed,args.jobs,trials,args.limit_per_family,
                             args.retry_missing,differential_data=args.differential,attempts=args.attempts),indent=2))


if __name__=="__main__":
    main()
