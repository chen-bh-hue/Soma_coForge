"""在 MuJoCo 里抓取索玛积木。

七块积木排在机械臂前方。方块边长可以换成 1.5、2、3、4 cm。
选中一块后，机械臂用逆解移到它上方，合拢指尖，再把它抬起来。

运行：python mujoco_simu/main.py
  1–4    方块边长 1.5 / 2 / 3 / 4 cm
  左/右   换一块积木
  G       抓起当前这块
  R       机械臂回零，积木放回桌面
  P       开关局域网舵机端口。也可把下面的 PUBLISH_SERVOS 改成 True，或加上 --publish

PUBLISH_SERVOS 打开时，程序在 0.0.0.0:8766 监听。只有抓取动作在跑时才发送。
频率等于仿真步长，当前是 2 ms 一条，即 500 Hz。每行一条 JSON：

    {"n": 1, "t": 1730000000.0, "x": 0.0, "y": 120.0, "yaw": 10.0, "q1": 0.0, "q2": -64.2, "q3": -60.1, "q4": -55.6, "q5": 0.0, "q6": 12.5}

x、y 是底盘位置，单位毫米。yaw 和 q1–q6 是角度，单位度。q6 为 0 时夹爪张开，增大则合拢。
"""

from __future__ import annotations

import json
import queue
import select
import socket
import sys
import threading
import time
from collections import deque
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


# 开关。True 时抓取过程把底盘位姿和 q1–q6 发到局域网。P 键和 --publish 也会打开。
# 发送频率不用单独设置，每个仿真步一条。当前步长 2 ms，即 500 Hz。
PUBLISH_SERVOS = True
PUBLISH_HOST = "0.0.0.0"
PUBLISH_PORT = 8766


def _lan_ips() -> list[str]:
    found: list[str] = []
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect(("8.8.8.8", 80))
            found.append(probe.getsockname()[0])
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            if ip not in found and not ip.startswith("127."):
                found.append(ip)
    except OSError:
        pass
    return found or ["127.0.0.1"]


_COMMAND_NAMES = ("x", "y", "yaw", "q1", "q2", "q3", "q4", "q5", "q6")


def command_sample(state: np.ndarray, grip: float) -> list[float]:
    """底盘 x、y（毫米）和 yaw（度），加上 q1–q6（度）。q6 由夹爪开合量换回。"""
    q6 = 90.0 - float(np.rad2deg(grip))
    return [float(state[i]) for i in range(8)] + [q6]


def servo_degrees(state: np.ndarray, grip: float) -> list[float]:
    """q1–q6，单位度。"""
    return command_sample(state, grip)[3:]


class ServoPublisher:
    """按仿真步长把底盘位姿和六路舵机角排成队列，逐条发给已连接的设备。"""

    def __init__(self, host: str, port: int, hz: float) -> None:
        if hz <= 0.0:
            raise ValueError("发送频率必须为正")
        self.hz = float(hz)
        self._period = 1.0 / self.hz
        self._lock = threading.Lock()
        self._queue: deque[tuple[int, float, list[float]]] = deque(maxlen=2000)
        self._seq = 0
        self._unix_base = time.time()
        self._perf_base = time.perf_counter()
        self._stop = threading.Event()
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((host, port))
        self._sock.listen(8)
        self.port = int(self._sock.getsockname()[1])
        self._thread = threading.Thread(target=self._loop, name="servo-publish", daemon=True)
        self._thread.start()

    def describe(self) -> str:
        where = ", ".join(f"{ip}:{self.port}" for ip in _lan_ips())
        return f"状态端口已开  {self.hz:.0f} Hz  连接 {where}  抓取时发送底盘 x y yaw 和舵机 q1–q6"

    def submit(self, sample) -> None:
        values = np.asarray(sample, dtype=float).reshape(9)
        if not np.isfinite(values).all():
            raise ValueError("状态必须是九个有限数值")
        with self._lock:
            self._seq += 1
            stamp = self._unix_base + (time.perf_counter() - self._perf_base)
            rounded = [round(float(v), 3) for v in values]
            self._queue.append((self._seq, stamp, rounded))

    def pause(self) -> None:
        with self._lock:
            self._queue.clear()

    def close(self) -> None:
        self._stop.set()
        try:
            self._sock.close()
        except OSError:
            pass
        self._thread.join(timeout=1.0)

    def _loop(self) -> None:
        clients: list[socket.socket] = []
        next_send = time.perf_counter()
        try:
            while not self._stop.is_set():
                timeout = max(0.0, next_send - time.perf_counter())
                try:
                    readable, _, _ = select.select([self._sock], [], [], timeout)
                except (OSError, ValueError):
                    break
                if readable:
                    try:
                        conn, _ = self._sock.accept()
                    except OSError:
                        conn = None
                    if conn is not None:
                        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                        conn.setblocking(False)
                        clients.append(conn)
                now = time.perf_counter()
                if now + 1e-4 < next_send:
                    continue
                if now - next_send > self._period:
                    next_send = now
                next_send += self._period
                with self._lock:
                    item = self._queue.popleft() if self._queue else None
                if item is None:
                    continue
                seq, stamp, values = item
                body = {"n": seq, "t": round(stamp, 4)}
                body.update(zip(_COMMAND_NAMES, values))
                payload = (json.dumps(body, separators=(",", ":")) + "\n").encode("ascii")
                dead: list[socket.socket] = []
                for client in clients:
                    try:
                        client.sendall(payload)
                    except OSError:
                        dead.append(client)
                for client in dead:
                    clients.remove(client)
                    client.close()
        finally:
            for client in clients:
                client.close()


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


def main(publish: bool | None = None) -> None:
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
    publisher: ServoPublisher | None = None

    def on_key(keycode: int) -> None:
        keys.put(keycode)

    def set_publisher(enabled: bool) -> None:
        nonlocal publisher
        if enabled and publisher is None:
            try:
                step_hz = 1.0 / float(model.opt.timestep)
                publisher = ServoPublisher(PUBLISH_HOST, PUBLISH_PORT, step_hz)
            except OSError as exc:
                print(f"舵机端口 {PUBLISH_PORT} 打不开：{exc}")
                return
            print(publisher.describe())
        elif not enabled and publisher is not None:
            publisher.close()
            publisher = None
            print("舵机端口已关闭")

    def reset(message: str) -> None:
        nonlocal motion, hold_state, hold_grip, status, edge
        grasp.park(model, data, index, edge)
        grasp.highlight(model, index, selected)
        hold_state = np.zeros(9)
        hold_grip = grasp.gripper_rad(0.0)
        motion = None
        status = message
        if publisher is not None:
            publisher.pause()

    print(__doc__)
    set_publisher(PUBLISH_SERVOS if publish is None else publish)
    try:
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
                    elif keycode == glfw.KEY_P:
                        set_publisher(publisher is None)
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
                pending: list[list[float]] = []
                with viewer.lock():
                    while budget >= model.opt.timestep:
                        if motion is not None:
                            actual = grasp.read_state(data, index)
                            actual_grip = float(data.qpos[index.addresses["r_joint"]])
                            hold_state, hold_grip, status = motion.step(model.opt.timestep, actual, actual_grip)
                            pending.append(command_sample(hold_state, hold_grip))
                            if motion.done:
                                motion = None
                                status = f"{index.pieces[selected]['name']} 已抬起"
                        grasp.write_ctrl(data, index, hold_state, hold_grip)
                        mujoco.mj_step(model, data)
                        budget -= model.opt.timestep
                        piece_z = grasp.piece_height(data, index, selected)
                        if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all() or piece_z > 1.5 or piece_z < grasp.GROUND_Z - 0.05:
                            pending.clear()
                            reset("接触不稳定，已复位")
                            break
                    viewer.opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]
                    viewer.user_scn.ngeom = 0
                    if motion is None:
                        _marker(viewer.user_scn, _pinch_point(edge, selected))
                if publisher is not None:
                    for sample in pending:
                        publisher.submit(sample)
                size_cm = grasp.SIZES_CM[size_index]
                piece_name = index.pieces[selected]["name"]
                port_note = f"    舵机 :{publisher.port}" if publisher is not None else ""
                viewer.set_texts([
                    (
                        mujoco.mjtFontScale.mjFONTSCALE_150,
                        mujoco.mjtGridPos.mjGRID_TOPLEFT,
                        f"边长 {size_cm:g} cm    {piece_name}{port_note}",
                        status,
                    ),
                    (
                        mujoco.mjtFontScale.mjFONTSCALE_150,
                        mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
                        "1–4 边长    左/右 换积木    G 抓取    R 复位    P 舵机端口",
                        "",
                    ),
                ])
                viewer.sync()

                remaining = 1.0 / 60.0 - (time.time() - now)
                if remaining > 0.0:
                    time.sleep(remaining)
    finally:
        if publisher is not None:
            publisher.close()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="在 MuJoCo 里抓取索玛积木")
    parser.add_argument("--publish", action="store_true", help="打开局域网舵机端口")
    args = parser.parse_args()
    main(publish=True if args.publish else None)
