"""本地页面和逆运动学接口。

运行：python viewer/ik_server.py
浏览器打开打印出来的地址。页面上的「求解」会 POST /api/ik。
"""

from __future__ import annotations

import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import numpy as np

VIEWER = Path(__file__).resolve().parent
ARM = VIEWER.parent
sys.path.insert(0, str(ARM))

import model  # noqa: E402
import ik  # noqa: E402
import ik_NLP_MPC  # noqa: E402
import ik_NLP_QP  # noqa: E402
import ik_NLP_SQP  # noqa: E402
import ik_ZeroSpace  # noqa: E402
import ik_weightedJac  # noqa: E402

METHODS = ("nls", "weighted", "zerospace", "sqp", "qp", "mpc")
_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
}


# 请求里的 9 维状态：[x_mm, y_mm, yaw_deg, q1…q6_deg]。
def _state(payload: dict) -> np.ndarray:
    values = np.asarray(payload.get("state"), dtype=float).reshape(9)
    if not np.all(np.isfinite(values)):
        raise ValueError("状态必须是有限的 9 个数")
    return values


# 请求里的目标线段：[中点 x, y, z, n_x, n_y, 长度]。z_sign 决定 n_z 的符号。
def _tips(payload: dict) -> tuple[np.ndarray, np.ndarray]:
    coords = np.asarray(payload.get("segment"), dtype=float).reshape(6)
    if not np.all(np.isfinite(coords)):
        raise ValueError("线段必须是有限的 6 个数：中点 xyz、n_x、n_y、长度")
    if coords[5] < 0.0:
        raise ValueError("线段长度不能为负")
    z_sign = float(payload.get("z_sign", 1.0))
    return model.contacts_from_segment(coords, 1.0 if z_sign >= 0.0 else -1.0)


# 把求解结果收成页面用的 JSON。trajectory 有多帧时，页面会逐帧播放。
def _pack(name: str, state, norm_mm: float, success: bool, note: str, trajectory=None) -> dict:
    payload = {
        "ok": True,
        "success": bool(success),
        "state": np.asarray(state, dtype=float).reshape(9).tolist(),
        "norm_mm": float(norm_mm),
        "message": f"{name}  {'到位' if success else '未到位'}  误差 {norm_mm:.2f} mm  {note}".rstrip(),
    }
    if trajectory is not None:
        rows = np.asarray(trajectory, dtype=float).reshape(-1, 9)
        if len(rows) > 1:
            payload["trajectory"] = rows.tolist()
    return payload


# 用解出的触点和目标线段比中点、方向、长度。
def _finish(title: str, state, left: np.ndarray, right: np.ndarray, note: str, trajectory=None) -> dict:
    pose = model.forward9(state)
    got = model.contact_segment(pose["pL"], pose["pR"])
    want = model.contact_segment(left, right)
    midpoint = float(np.linalg.norm(got["midpoint"] - want["midpoint"]))
    cosine = float(np.clip(np.dot(got["direction"], want["direction"]), -1.0, 1.0))
    angle = float(np.degrees(np.arccos(cosine)))
    length = abs(float(got["length"]) - float(want["length"]))
    tip_left = float(np.linalg.norm(pose["pL"] - left))
    tip_right = float(np.linalg.norm(pose["pR"] - right))
    success = tip_left <= 0.5 and tip_right <= 0.5
    payload = _pack(title, state, max(tip_left, tip_right), success, note, trajectory)
    payload["message"] = (
        f"{title}  {'到位' if success else '未到位'}"
        f"  中点 {midpoint:.2f} mm  方向 {angle:.2f}°  长度 {length:.2f} mm  {note}"
    ).rstrip()
    return payload


# 最小二乘、加权伪逆、SQP：直接给出最终状态。
def _solve_direct(method: str, state: np.ndarray, left: np.ndarray, right: np.ndarray) -> dict:
    if method == "nls":
        result = ik.inverse_contacts(left, right, state0=state, state_ref=state)
        note = f"{result['nfev']} 次评估"
        title = "最小二乘"
    elif method == "weighted":
        result = ik_weightedJac.inverse_contacts(left, right, state0=state)
        note = f"{result['iterations']} 轮"
        title = "加权雅可比"
    else:
        result = ik_NLP_SQP.inverse_contacts(left, right, state0=state, state_ref=state)
        note = f"{result['iterations']} 轮"
        title = "SQP"
    return _finish(title, result["state"], left, right, note)


# 零空间跟踪线段两端，并在不带动触点的方向上降低精度代价。
def _solve_zerospace(state: np.ndarray, left: np.ndarray, right: np.ndarray) -> dict:
    result = ik_ZeroSpace.inverse(left, right, state0=state)
    return _finish("零空间", result["state"], left, right, f"{result['iterations']} 轮")


# QP 按控制周期记录每一步，供页面连续播放。
def _solve_qp(state: np.ndarray, left: np.ndarray, right: np.ndarray) -> dict:
    result = ik_NLP_QP.inverse_contacts(left, right, state0=state, state_ref=state)
    return _finish("QP", result["state"], left, right, f"{result['iterations']} 步", result["trajectory"])


# MPC 返回实际执行过的状态序列。
def _solve_mpc(state: np.ndarray, left: np.ndarray, right: np.ndarray) -> dict:
    result = ik_NLP_MPC.inverse_contacts(left, right, state0=state, state_ref=state)
    return _finish("MPC", result["state"], left, right, f"{result['cycles']} 周期", result["trajectory"])


# 按 method 分发到对应逆解。目标一律是线段两端。
def solve(payload: dict) -> dict:
    method = payload.get("method")
    if method not in METHODS:
        raise ValueError("未知求解方法")
    state = _state(payload)
    left, right = _tips(payload)
    if method == "zerospace":
        return _solve_zerospace(state, left, right)
    if method == "qp":
        return _solve_qp(state, left, right)
    if method == "mpc":
        return _solve_mpc(state, left, right)
    return _solve_direct(method, state, left, right)


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args) -> None:
        sys.stderr.write("%s\n" % (fmt % args))

    def _send(self, code: int, body: bytes, content_type: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, payload: dict) -> None:
        self._send(code, json.dumps(payload).encode("utf-8"), "application/json; charset=utf-8")

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/":
            path = "/index.html"
        file = (VIEWER / path.lstrip("/")).resolve()
        try:
            file.relative_to(VIEWER)
        except ValueError:
            self.send_error(404)
            return
        if not file.is_file():
            self.send_error(404)
            return
        self._send(200, file.read_bytes(), _TYPES.get(file.suffix, "application/octet-stream"))

    def do_POST(self) -> None:
        if urlparse(self.path).path != "/api/ik":
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > 1_000_000:
            self._json(400, {"ok": False, "message": "请求体无效"})
            return
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            result = solve(payload)
        except Exception as exc:
            self._json(400, {"ok": False, "message": str(exc)})
            return
        self._json(200, result)


def main() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 8765), _Handler)
    print("打开 http://127.0.0.1:8765/", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
