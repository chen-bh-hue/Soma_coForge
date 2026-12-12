"""在 MuJoCo 里抓取索玛积木。

七块积木排在机械臂前方。方块边长可以换成 1.5、2、3、4 cm。
选中一块后，机械臂用逆解移到它上方，合拢指尖，再把它抬起来。

运行：python mujoco_simu/main.py
  1–4    方块边长 1.5 / 2 / 3 / 4 cm
  左/右   换一块积木
  G       抓起当前这块
  R       机械臂回零，积木放回桌面
"""

from __future__ import annotations

import queue
import sys
import time
from pathlib import Path

import glfw
import mujoco
import mujoco.viewer
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if __package__:
    from . import grasp
else:
    from mujoco_simu import grasp


def _marker(scene: mujoco.MjvScene, point: np.ndarray) -> None:
    if scene.ngeom >= scene.maxgeom:
        return
    mujoco.mjv_initGeom(
        scene.geoms[scene.ngeom],
        mujoco.mjtGeom.mjGEOM_SPHERE,
        np.array([0.008, 0.0, 0.0]),
        np.asarray(point, dtype=float),
        np.eye(3).reshape(-1),
        np.array([0.95, 0.85, 0.2, 0.9], dtype=np.float32),
    )
    scene.ngeom += 1


def _pinch_point(edge: float, piece_index: int) -> np.ndarray:
    origin = grasp.layout(edge)[piece_index]
    axis, voxel = grasp.grasp_sites(list(grasp.PIECES[piece_index]["voxels"]))[0]
    del axis
    return origin + np.array(voxel, dtype=float) * edge


def main() -> None:
    model = mujoco.MjModel.from_xml_path(str(grasp.SCENE))
    data = mujoco.MjData(model)
    grasp.configure_collision(model)
    index = grasp.load_index(model)

    size_index = 0  # 1.5 cm: validated with the imported URDF gripper
    edge = grasp.SIZES_CM[size_index] / 100.0
    selected = 4
    grasp.park(model, data, index, edge)
    grasp.highlight(model, index, selected)
    hold_state = np.zeros(9)
    hold_grip = grasp.gripper_rad(0.0)
    motion: grasp.Motion | None = None
    status = "按 G 抓取"
    keys: queue.Queue[int] = queue.Queue()

    def on_key(keycode: int) -> None:
        keys.put(keycode)

    def reset(message: str) -> None:
        nonlocal motion, hold_state, hold_grip, status, edge
        grasp.park(model, data, index, edge)
        grasp.highlight(model, index, selected)
        hold_state = np.zeros(9)
        hold_grip = grasp.gripper_rad(0.0)
        motion = None
        status = message

    print(__doc__)
    with mujoco.viewer.launch_passive(model, data, key_callback=on_key) as viewer:
        viewer.cam.lookat[:] = [0.0, 0.28, 0.08]
        viewer.cam.distance = 1.55
        viewer.cam.azimuth = 125
        viewer.cam.elevation = -22
        viewer.opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]

        last = time.time()
        while viewer.is_running():
            while True:
                try:
                    keycode = keys.get_nowait()
                except queue.Empty:
                    break
                if keycode in (glfw.KEY_1, glfw.KEY_2, glfw.KEY_3, glfw.KEY_4):
                    size_index = keycode - glfw.KEY_1
                    edge = grasp.SIZES_CM[size_index] / 100.0
                    with viewer.lock():
                        reset(f"边长 {grasp.SIZES_CM[size_index]:g} cm")
                elif keycode == glfw.KEY_LEFT and motion is None:
                    selected = (selected - 1) % len(index.pieces)
                    grasp.highlight(model, index, selected)
                    status = index.pieces[selected]["name"]
                elif keycode == glfw.KEY_RIGHT and motion is None:
                    selected = (selected + 1) % len(index.pieces)
                    grasp.highlight(model, index, selected)
                    status = index.pieces[selected]["name"]
                elif keycode == glfw.KEY_R:
                    with viewer.lock():
                        reset("已放回桌面")
                elif keycode == glfw.KEY_G and motion is None:
                    status = "正在规划…"
                    print(f"规划 {index.pieces[selected]['name']}  边长 {edge * 100:g} cm")
                    with viewer.lock():
                        plan = grasp.plan_grasp(model, data, index, selected, edge)
                        if plan is None:
                            status = "这个姿态夹不到"
                            print(status)
                        else:
                            motion = grasp.make_motion(
                                grasp.read_state(data, index),
                                float(data.qpos[index.addresses["r_joint"]]),
                                plan,
                            )
                            status = "移动底盘"
                            print(f"夹 {plan['voxel']}  轴向 {'x' if plan['axis'] == 0 else 'y'}")

            now = time.time()
            budget = min(now - last, 0.05)
            last = now
            with viewer.lock():
                while budget >= model.opt.timestep:
                    if motion is not None:
                        actual = grasp.read_state(data, index)
                        actual_grip = float(data.qpos[index.addresses["r_joint"]])
                        hold_state, hold_grip, status = motion.step(model.opt.timestep, actual, actual_grip)
                        if motion.done:
                            motion = None
                            status = f"{index.pieces[selected]['name']} 已抬起"
                    grasp.write_ctrl(data, index, hold_state, hold_grip)
                    mujoco.mj_step(model, data)
                    budget -= model.opt.timestep
                    piece_z = grasp.piece_height(data, index, selected)
                    if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all() or piece_z > 1.5 or piece_z < grasp.GROUND_Z - 0.05:
                        reset("接触不稳定，已复位")
                        break
                viewer.opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]
                viewer.user_scn.ngeom = 0
                if motion is None:
                    _marker(viewer.user_scn, _pinch_point(edge, selected))
            size_cm = grasp.SIZES_CM[size_index]
            piece_name = index.pieces[selected]["name"]
            viewer.set_texts([
                (
                    mujoco.mjtFontScale.mjFONTSCALE_150,
                    mujoco.mjtGridPos.mjGRID_TOPLEFT,
                    f"边长 {size_cm:g} cm    {piece_name}",
                    status,
                ),
                (
                    mujoco.mjtFontScale.mjFONTSCALE_150,
                    mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
                    "1–4 边长    左/右 换积木    G 抓取    R 复位",
                    "",
                ),
            ])
            viewer.sync()

            remaining = 1.0 / 60.0 - (time.time() - now)
            if remaining > 0.0:
                time.sleep(remaining)


if __name__ == "__main__":
    main()
