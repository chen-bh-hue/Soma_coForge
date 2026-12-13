import json
import socket

import numpy as np
from pathlib import Path
import mujoco
import model as reference_model
import xml.etree.ElementTree as ET

from mujoco_simu import Simulation, SomaSimulation, collect_trajectory, training_windows
from mujoco_simu import grasp
from mujoco_simu.gym_env import make_soma_goal_env
from mujoco_simu.main import ServoPublisher, command_sample, servo_degrees


def test_soma_observation_rollout_and_windows(tmp_path):
    sim = SomaSimulation()
    initial = sim.observe()
    assert initial["object_pose"].shape == (7, 7)
    assert initial["contact_line_pose"].shape == (1, 7)
    assert initial["relative_contact_line_pose"].shape == (7, 1, 7)
    assert np.isclose(np.linalg.norm(initial["contact_line_pose"][0, 3:]), 1)
    assert np.allclose(sim.object_points(0).max(axis=0), [0.03, 0.03, 0.03])

    control = sim.data.ctrl.copy()
    predicted = sim.rollout([control] * 3)
    assert predicted[-1]["time"] > initial["time"]
    assert np.array_equal(sim.observe()["qpos"], initial["qpos"])
    assert sim.data.time == initial["time"]

    trajectory = collect_trajectory(sim, lambda obs: control, 7, contact_labels=True)
    windows = training_windows(trajectory, object_index=0, history=3, horizon=2)
    assert windows["object_history"].shape == (4, 3, 13)
    assert windows["contact_history"].shape == (4, 3, 1, 15)
    assert windows["future_object"].shape == (4, 2, 13)
    trajectory.save_npz(tmp_path / "episode.npz")
    with np.load(tmp_path / "episode.npz", allow_pickle=False) as loaded:
        assert loaded["actions"].shape == (7, 9)
        assert loaded["contact_force"].shape[1] == 6
        assert "obs_contact_force" not in loaded


def test_generic_scene_accepts_two_contact_lines():
    xml = """<mujoco><option gravity="0 0 0"/><worldbody>
      <body name="block" pos="0 0 0.1"><freejoint/><geom type="box" size="0.01 0.01 0.01"/></body>
      <body name="arm1"><site name="l1" pos="0 -0.02 0"/><site name="r1" pos="0 0.02 0"/></body>
      <body name="arm2"><site name="l2" pos="0.1 -0.02 0"/><site name="r2" pos="0.1 0.02 0"/></body>
    </worldbody></mujoco>"""
    sim = Simulation.from_xml_string(xml, object_bodies=("block",),
                                     fingertip_sites=(("l1", "r1"), ("l2", "r2")),
                                     control_dt=0.002)
    obs = sim.observe()
    assert obs["contact_line_pose"].shape == (2, 7)
    assert obs["relative_contact_line_pose"].shape == (1, 2, 7)
    assert np.allclose(obs["contact_line_length"], 0.04)
    sim.set_free_body_pose("block", np.array([0.2, 0, 0.1, 1, 0, 0, 0]))
    assert np.isclose(sim.body_pose("block")[0], 0.2)


def test_gym_adapter_step():
    env = make_soma_goal_env(goal_position=np.array([0.0, 0.3, 0.04]))
    observation, info = env.reset(seed=1)
    assert env.observation_space.contains(observation)
    observation, reward, terminated, truncated, info = env.step(np.zeros(9))
    assert env.observation_space.contains(observation)
    assert np.isfinite(reward)
    assert isinstance(terminated, bool) and isinstance(truncated, bool)
    assert "raw_observation" in info


def test_packaged_kinematics_matches_repository_sources():
    root = Path(__file__).resolve().parents[1]
    package = root / "mujoco_simu"
    assert (package / "_kinematics.py").read_bytes() == (root / "model.py").read_bytes()
    original_ik = (root / "ik.py").read_text(encoding="utf-8")
    packaged_ik = (package / "_inverse_kinematics.py").read_text(encoding="utf-8")
    assert packaged_ik == original_ik.replace("import model\n", "from . import _kinematics as model\n", 1)


def test_batch_kinematics_uses_same_joint_axes():
    joints = reference_model.sample_joints(24, rng=np.random.default_rng(21))
    batch = reference_model.forward_batch(joints)
    for key in ("pL", "pR", "pM", "o5"):
        scalar = np.stack([reference_model.forward(q)[key] for q in joints])
        assert np.allclose(batch[key], scalar, atol=1e-10, rtol=0)
        jacobian = reference_model.position_jacobian_batch(joints, key)
        scalar_jacobian = np.stack([reference_model.position_jacobian(q, key) for q in joints])
        assert np.allclose(jacobian, scalar_jacobian, atol=1e-10, rtol=0)


def test_chassis_mount_and_urdf_arm_geometry():
    sim = SomaSimulation()
    states = np.vstack((np.zeros(9), reference_model.sample_state(20, rng=np.random.default_rng(7))))
    for state in states:
        grasp.write_qpos(sim.data, sim.index, state, grasp.gripper_rad(state[8]))
        mujoco.mj_forward(sim.model, sim.data)
        expected = reference_model.forward9(state)
        wheels = np.array([sim.data.geom_xpos[sim.model.geom(name).id]
                           for name in ("wheel_lf", "wheel_rf", "wheel_lb", "wheel_rb")]) * 1000
        holes = np.array([sim.data.site_xpos[sim.model.site(name).id]
                          for name in ("base_hole_lf", "base_hole_rf", "base_hole_lb", "base_hole_rb")]) * 1000
        arm_holes = np.array([sim.data.site_xpos[sim.model.site(name).id]
                              for name in ("arm_hole_lf", "arm_hole_rf", "arm_hole_lb", "arm_hole_rb")]) * 1000
        assert np.allclose(wheels, expected["wheels"], atol=1e-8, rtol=0)
        assert np.allclose(holes, expected["holes"], atol=1e-8, rtol=0)
        assert np.allclose(arm_holes, holes, atol=1e-8, rtol=0)
    assert np.isclose(sim.model.geom_pos[sim.model.geom("floor").id, 2], grasp.GROUND_Z)
    assert np.allclose(sim.model.body_pos[sim.model.body("arm_mount").id] * 1000,
                       reference_model.ARM_BASE_IN_CHASSIS, atol=1e-10, rtol=0)
    assert np.allclose(sim.model.body_pos[sim.model.body("link1").id],
                       [0, 0, 0.05], atol=1e-10, rtol=0)  # connect.urdf.xacro
    assert np.allclose(sim.model.body_quat[sim.model.body("arm_mount").id],
                       [np.sqrt(0.5), 0, 0, np.sqrt(0.5)], atol=1e-8, rtol=0)
    plate_id = sim.model.geom("chassis_plate").id
    assert np.isclose(sim.model.geom_pos[plate_id, 2] + sim.model.geom_size[plate_id, 2], 0)


def test_original_gripper_linkage_matches_urdf():
    sim = SomaSimulation()
    root = Path(__file__).resolve().parents[1]
    urdf = root / "Arm_model_URDF" / "jetarm_6dof_description" / "urdf"
    source_meshes = root / "Arm_model_URDF" / "jetarm_6dof_description" / "meshes"
    package_meshes = root / "mujoco_simu" / "model" / "meshes"
    for mesh in ("jetarm_6dof/gripper_link.STL", "jetarm_6dof/gripper_link_collision.stl",
                 "gripper/r_link.STL", "gripper/l_link.STL", "gripper/l_in_link.STL",
                 "gripper/l_out_link.STL", "gripper/r_in_link.STL", "gripper/r_out_link.STL"):
        assert (source_meshes / mesh).read_bytes() == (package_meshes / mesh).read_bytes()
    joint_names = ("joint1", "joint2", "joint3", "joint4", "joint5",
                   "servo_joint2", "gripper_servo_joint", "r_joint", "l_joint",
                   "l_in_joint", "l_out_joint", "r_in_joint", "r_out_joint")
    sources = (ET.parse(urdf / filename).getroot()
               for filename in ("arm.urdf.xacro", "connect.urdf.xacro",
                                "gripper.urdf.xacro"))
    joints = {joint.get("name"): joint for source in sources
              for joint in source.findall("joint") if joint.get("name") in joint_names}
    for name in joint_names:
        joint = joints[name]
        child = joint.find("child").get("link")
        parent = joint.find("parent").get("link")
        body_id = sim.model.body(child).id
        assert sim.model.body_parentid[body_id] == sim.model.body(parent).id
        assert np.allclose(sim.model.body_pos[body_id],
                           np.fromstring(joint.find("origin").get("xyz"), sep=" "),
                           atol=1e-6, rtol=0)
        if joint.get("type") != "fixed":
            axis = np.fromstring(joint.find("axis").get("xyz"), sep=" ")
            axis /= np.linalg.norm(axis)
            assert np.allclose(sim.model.jnt_axis[sim.model.joint(name).id], axis)
            assert any(sim.model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and
                       sim.model.geom_group[g] == 1
                       for g in range(sim.model.ngeom)
                       if sim.model.geom_bodyid[g] == body_id)

    assert sim.model.site_bodyid[sim.model.site("left_fingertip").id] == sim.model.body("l_out_link").id
    assert sim.model.site_bodyid[sim.model.site("right_fingertip").id] == sim.model.body("r_out_link").id
    gaps = []
    for q6 in (0.0, 85.0):
        state = np.zeros(9)
        state[8] = q6
        grasp.write_qpos(sim.data, sim.index, state, grasp.gripper_rad(q6))
        mujoco.mj_forward(sim.model, sim.data)
        tips = [sim.data.site_xpos[sim.model.site(name).id]
                for name in ("left_fingertip", "right_fingertip")]
        gaps.append(np.linalg.norm(tips[0] - tips[1]))
        assert np.isclose(grasp.read_state(sim.data, sim.index)[8], q6)
    assert gaps[0] > 0.05
    assert gaps[1] < 0.01
    assert np.isclose(grasp.gripper_rad(10.0), np.deg2rad(80.0))
    assert np.isclose(grasp.gripper_rad(-5.0), np.deg2rad(95.0))
    assert np.isclose(grasp.gripper_rad(90.0), 0.0)
    assert np.isclose(sim.model.jnt_range[sim.model.joint("r_joint").id, 1],
                      np.deg2rad(95.0))

    # At the photographed +10 degree servo pose, each distal finger stays
    # on the same side of the servo as its drive gear; the negative URDF
    # branch incorrectly crosses the fingers through the centre.
    state = np.zeros(9)
    state[8] = 10.0
    grasp.write_qpos(sim.data, sim.index, state, grasp.gripper_rad(10.0))
    mujoco.mj_forward(sim.model, sim.data)
    servo_id = sim.model.body("gripper_servo_link").id
    rotation = sim.data.xmat[servo_id].reshape(3, 3)
    for gear, finger in (("l_link", "l_out_link"), ("r_link", "r_out_link")):
        gear_y = (rotation.T @ (sim.data.xpos[sim.model.body(gear).id]
                                - sim.data.xpos[servo_id]))[1]
        finger_y = (rotation.T @ (sim.data.xpos[sim.model.body(finger).id]
                                  - sim.data.xpos[servo_id]))[1]
        assert gear_y * finger_y > 0


def test_demo_grasp_lifts_piece():
    sim = SomaSimulation(edge=0.015)
    plan = sim.plan_grasp(4)
    assert plan is not None
    motion = grasp.make_motion(grasp.read_state(sim.data, sim.index),
                               float(sim.data.qpos[sim.index.addresses["r_joint"]]), plan)
    for _ in range(600):
        state, grip, _ = motion.step(sim.control_dt, grasp.read_state(sim.data, sim.index),
                                     float(sim.data.qpos[sim.index.addresses["r_joint"]]))
        grasp.write_ctrl(sim.data, sim.index, state, grip)
        sim.step(sim.data.ctrl.copy())
        if motion.done:
            break
    assert motion.done
    assert grasp.piece_height(sim.data, sim.index, 4) > grasp.GROUND_Z + 0.05


def test_servo_port_streams_chassis_and_joints_each_step():
    state = np.zeros(9)
    state[:8] = [1.5, -2.0, 3.0, 10.0, -20.0, 30.0, -40.0, 50.0]
    assert command_sample(state, grasp.gripper_rad(12.5)) == [
        1.5, -2.0, 3.0, 10.0, -20.0, 30.0, -40.0, 50.0, 12.5,
    ]
    assert servo_degrees(state, grasp.gripper_rad(12.5)) == [10.0, -20.0, 30.0, -40.0, 50.0, 12.5]

    publisher = ServoPublisher("127.0.0.1", 0, 500.0)
    try:
        with socket.create_connection(("127.0.0.1", publisher.port), timeout=1.0) as client:
            client.settimeout(1.0)
            publisher.submit(command_sample(state, grasp.gripper_rad(12.5)))
            state[0] = 8.0
            publisher.submit(command_sample(state, grasp.gripper_rad(12.5)))
            chunks = b""
            while chunks.count(b"\n") < 2:
                chunks += client.recv(512)
        first, second = (json.loads(line) for line in chunks.splitlines()[:2])
        assert [first[name] for name in ("x", "y", "yaw", "q1", "q2", "q3", "q4", "q5", "q6")] == [
            1.5, -2.0, 3.0, 10.0, -20.0, 30.0, -40.0, 50.0, 12.5,
        ]
        assert second["x"] == 8.0
        assert second["n"] == first["n"] + 1
        publisher.pause()
    finally:
        publisher.close()
