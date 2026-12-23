from __future__ import annotations

import importlib.util
import time
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

import model
import ik_NLP_MPC
import ik_NLP_QP
import ik_NLP_SQP
import ik_ZeroSpace
import ik_weightedJac

# 位置逆运动学。整车状态与 model.forward9 相同：
# state = [x_mm, y_mm, yaw_deg, q1…q6_deg]。
# 任务只有末端位置，9 个自由度多余，所以再加一项“靠近参考状态”。
#
# 优化问题（带边界的非线性最小二乘）：
#   min_state  1/2 ||p(state) - target||^2 + 1/2 ||model.ACCURACY * (state - state_ref)||^2
#   s.t.       关节角落在舵机限位内，x、y、yaw 不设机械限位
# 无约束时，最优性条件是残差雅可比的转置乘残差等于 0。
# 关节碰到限位时，该分量不再向限位外更新。
TASK_POINTS = ("pL", "pR", "pM", "o5")

# 辅助函数：目标点整理成世界系 [x, y, z]，单位 mm。
def _as_target(target_mm) -> np.ndarray:
    target = np.asarray(target_mm, dtype=float).reshape(3)
    if not np.all(np.isfinite(target)):
        raise ValueError("目标点必须是有限的 [x, y, z]，单位 mm")
    return target


# 辅助函数：姿态权重整理成长度 9。缺省用 model.ACCURACY。
def _as_weights(weights) -> np.ndarray:
    if weights is None:
        return model.ACCURACY.copy()
    values = np.asarray(weights, dtype=float).reshape(9)
    if np.any(values < 0.0):
        raise ValueError("权重不能为负")
    return values


# 关节限位。x、y、yaw 无机械限位，用正负无穷表示。后六项用 model.DEFAULT_LIMITS_DEG。
def joint_bounds() -> tuple[np.ndarray, np.ndarray]:
    """返回 (下限, 上限)，各长度 9。单位与 state 相同。"""
    lower = np.full(9, -np.inf)
    upper = np.full(9, np.inf)
    lower[3:] = model.DEFAULT_LIMITS_DEG[:, 0]
    upper[3:] = model.DEFAULT_LIMITS_DEG[:, 1]
    return lower, upper


# 辅助函数：把状态夹进限位。只影响六个关节角。
def _project(state, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    return np.minimum(np.maximum(np.asarray(state, dtype=float).reshape(9), lower), upper)


# 辅助函数：状态相对参考状态的差。航向按最短角差折回 (-180, 180]。
def _posture_error(state: np.ndarray, state_ref: np.ndarray) -> np.ndarray:
    delta = state - state_ref
    delta[2] = (delta[2] + 180.0) % 360.0 - 180.0
    return delta


# 位置对状态的雅可比，形状 (3, 9)。x、y 列为 mm/mm，角度列为 mm/deg，与 state 的单位一致。
def _position_jacobian_deg(state, target_point: str) -> np.ndarray:
    jac = np.array(model.jacobian9(state, target_point), dtype=float, copy=True)
    jac[:, 2:] *= np.deg2rad(1.0)
    return jac


# 最小二乘残差。前 3 项是位置误差（mm），后 9 项是加权姿态误差（折成 mm）。
def residual(state, target_mm, state_ref, weights, target_point: str) -> np.ndarray:
    position = model.forward9(state)[target_point]
    pose = weights * _posture_error(state, state_ref)
    return np.concatenate([position - target_mm, pose])


# 残差对状态的雅可比，形状 (12, 9)。航向最短角差在 ±180° 处不可导，其余地方导数为 1。
def residual_jacobian(state, target_mm, state_ref, weights, target_point: str) -> np.ndarray:
    del target_mm, state_ref
    rows = np.zeros((12, 9))
    rows[:3] = _position_jacobian_deg(state, target_point)
    rows[3:] = np.diag(weights)
    return rows


# 逆运动学。输入世界系目标点和初值，输出使指定点靠近目标的 9 维状态。
# target_point 取 pL、pR、pM、o5。state0 是迭代初值；state_ref 是姿态项拉住的参考状态，缺省等于初值。
# tol_mm 只判断位置误差，姿态项不要求降到 0。
def inverse(
    target_mm,
    state0=None,
    state_ref=None,
    target_point: str = "pM",
    weights=None,
    tol_mm: float = 0.5,
    max_nfev: int = 200,
) -> dict[str, np.ndarray | float | int | bool | str]:
    """带关节限位的位置逆运动学。

    用信赖域反射法求解上面的最小二乘。状态变量尺度不同，按雅可比列范数缩放。
    """
    if target_point not in TASK_POINTS:
        raise ValueError(f"未知目标点 {target_point}")
    target = _as_target(target_mm)
    weight = _as_weights(weights)
    lower, upper = joint_bounds()
    guess = np.zeros(9) if state0 is None else np.asarray(state0, dtype=float).reshape(9)
    guess = _project(guess, lower, upper)
    reference = guess.copy() if state_ref is None else _project(state_ref, lower, upper)

    def fun(state: np.ndarray) -> np.ndarray:
        return residual(state, target, reference, weight, target_point)

    def jac(state: np.ndarray) -> np.ndarray:
        return residual_jacobian(state, target, reference, weight, target_point)

    fitted = least_squares(
        fun,
        guess,
        jac=jac,
        bounds=(lower, upper),
        method="trf",
        x_scale="jac",
        ftol=1e-10,
        xtol=1e-10,
        gtol=1e-10,
        max_nfev=max_nfev,
    )
    state = _project(fitted.x, lower, upper)
    position = model.forward9(state)[target_point]
    error = position - target
    norm = float(np.linalg.norm(error))
    pose_error = weight * _posture_error(state, reference)
    return {
        "state": state,
        "position": position,
        "error": error,
        "norm_mm": norm,
        "position_cost": float(0.5 * np.dot(error, error)),
        "posture_cost": float(0.5 * np.dot(pose_error, pose_error)),
        "cost": float(0.5 * np.dot(fitted.fun, fitted.fun)),
        "success": bool(norm <= tol_mm),
        "converged": bool(fitted.success),
        "nfev": int(fitted.nfev),
        "message": str(fitted.message),
        "target_point": target_point,
    }


# 逆运动学，目标是左右两个触点。残差前 6 项是两个触点的位置误差，后 9 项仍是加权姿态。
def inverse_contacts(
    target_L,
    target_R,
    state0=None,
    state_ref=None,
    weights=None,
    tol_mm: float = 0.5,
    max_nfev: int = 200,
) -> dict[str, np.ndarray | float | int | bool | str]:
    """把左右触点同时送到目标。成功条件是每个触点的误差都不超过 tol_mm。"""
    goal = np.concatenate([_as_target(target_L), _as_target(target_R)])
    weight = _as_weights(weights)
    lower, upper = joint_bounds()
    guess = np.zeros(9) if state0 is None else np.asarray(state0, dtype=float).reshape(9)
    guess = _project(guess, lower, upper)
    reference = guess.copy() if state_ref is None else _project(state_ref, lower, upper)

    def fun(state: np.ndarray) -> np.ndarray:
        pose = model.forward9(state)
        position = np.concatenate([pose["pL"], pose["pR"]]) - goal
        return np.concatenate([position, weight * _posture_error(state, reference)])

    def jac(state: np.ndarray) -> np.ndarray:
        rows = np.zeros((15, 9))
        rows[:3] = _position_jacobian_deg(state, "pL")
        rows[3:6] = _position_jacobian_deg(state, "pR")
        rows[6:] = np.diag(weight)
        return rows

    fitted = least_squares(
        fun,
        guess,
        jac=jac,
        bounds=(lower, upper),
        method="trf",
        x_scale="jac",
        ftol=1e-10,
        xtol=1e-10,
        gtol=1e-10,
        max_nfev=max_nfev,
    )
    state = _project(fitted.x, lower, upper)
    pose = model.forward9(state)
    error = np.concatenate([pose["pL"], pose["pR"]]) - goal
    left = float(np.linalg.norm(error[:3]))
    right = float(np.linalg.norm(error[3:]))
    return {
        "state": state,
        "pL": pose["pL"],
        "pR": pose["pR"],
        "error": error,
        "norm_mm": max(left, right),
        "success": bool(left <= tol_mm and right <= tol_mm),
        "nfev": int(fitted.nfev),
        "message": str(fitted.message),
    }


# 文件名带空格，不能直接 import。只取其中的单点 inverse。
def _load_legacy_nlp():
    path = Path(__file__).resolve().parent / "ik NLP.py"
    spec = importlib.util.spec_from_file_location("ik_nlp_legacy", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"无法加载 {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# 终端里汉字占两列，按显示宽度对齐表格。
def _display_width(text: str) -> int:
    return sum(2 if ord(char) > 127 else 1 for char in text)


def _pad(text: str, width: int, align: str = "left") -> str:
    gap = max(0, width - _display_width(text))
    if align == "right":
        return " " * gap + text
    if align == "center":
        left = gap // 2
        return " " * left + text + " " * (gap - left)
    return text + " " * gap


def _print_table(headers: list[str], rows: list[list[str]], aligns: list[str] | None = None) -> None:
    aligns = ["left"] + ["right"] * (len(headers) - 1) if aligns is None else aligns
    widths = [_display_width(title) for title in headers]
    for row in rows:
        for index, cell in enumerate(row):
            widths[index] = max(widths[index], _display_width(cell))
    line = "  ".join(_pad(title, widths[index], "center") for index, title in enumerate(headers))
    rule = "  ".join("-" * widths[index] for index in range(len(headers)))
    print(line)
    print(rule)
    for row in rows:
        print("  ".join(_pad(cell, widths[index], aligns[index]) for index, cell in enumerate(row)))


def _step_count(result: dict) -> int:
    for key in ("nfev", "iterations", "cycles"):
        if key in result:
            return int(result[key])
    return -1


def _contact_error(state, target_L, target_R) -> float:
    pose = model.forward9(state)
    left = float(np.linalg.norm(pose["pL"] - target_L))
    right = float(np.linalg.norm(pose["pR"] - target_R))
    return max(left, right)


def _point_error(state, target_mm, target_point: str) -> float:
    position = model.forward9(state)[target_point]
    return float(np.linalg.norm(position - target_mm))


def _posture_dev(state, state_ref) -> float:
    pose = model.ACCURACY * _posture_error(np.asarray(state, dtype=float).reshape(9), state_ref)
    return float(np.linalg.norm(pose))


# 同一组可达目标。一半从零位出发，一半从目标附近的扰动初值出发。
def _benchmark_cases(n_random: int = 6, seed: int = 1) -> list[dict]:
    rng = np.random.default_rng(seed)
    lower, upper = joint_bounds()
    home = np.zeros(9)
    pose = model.forward9(home)
    shift = np.array([40.0, -20.0, -30.0])
    cases = [
        {
            "name": "home-shift",
            "state0": home,
            "state_ref": home,
            "pL": pose["pL"] + shift,
            "pR": pose["pR"] + shift,
            "pM": pose["pM"] + shift,
        }
    ]

    nearby = model.pack_state([40.0, -25.0, 20.0], [15.0, -20.0, 30.0, -25.0, 10.0, 5.0])
    nearby_pose = model.forward9(nearby)
    guess = _project(nearby + rng.normal(0.0, 8.0, size=9), lower, upper)
    cases.append(
        {
            "name": "recover-nearby",
            "state0": guess,
            "state_ref": nearby,
            "pL": nearby_pose["pL"],
            "pR": nearby_pose["pR"],
            "pM": nearby_pose["pM"],
        }
    )

    for index in range(n_random):
        base = rng.uniform([-60.0, -30.0, -20.0], [60.0, 50.0, 20.0])
        joints = rng.uniform([-30.0, -50.0, -10.0, -25.0, -20.0, 0.0], [30.0, -5.0, 45.0, 25.0, 20.0, 25.0])
        goal = _project(model.pack_state(base, joints), lower, upper)
        reached = model.forward9(goal)
        if index % 2 == 0:
            start = home
            reference = home
            tag = f"home-to-{index}"
        else:
            start = _project(goal + rng.normal(0.0, 6.0, size=9), lower, upper)
            reference = goal
            tag = f"recover-{index}"
        cases.append(
            {
                "name": tag,
                "state0": start,
                "state_ref": reference,
                "pL": reached["pL"],
                "pR": reached["pR"],
                "pM": reached["pM"],
            }
        )
    return cases


def _run_solver(solver) -> tuple[dict | None, float, str]:
    started = time.perf_counter()
    try:
        result = solver()
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return result, elapsed_ms, ""
    except Exception as exc:
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return None, elapsed_ms, str(exc)


def _summarize(records: list[dict]) -> dict[str, float | int]:
    errors = np.array([row["error_mm"] for row in records], dtype=float)
    times = np.array([row["time_ms"] for row in records], dtype=float)
    steps = np.array([row["steps"] for row in records if row["steps"] >= 0], dtype=float)
    posture = np.array([row["posture"] for row in records], dtype=float)
    return {
        "success": int(sum(row["success"] for row in records)),
        "total": len(records),
        "mean_error": float(np.mean(errors)),
        "max_error": float(np.max(errors)),
        "mean_time": float(np.mean(times)),
        "mean_steps": float(np.mean(steps)) if steps.size else float("nan"),
        "mean_posture": float(np.mean(posture)),
    }


def _summary_row(name: str, stats: dict[str, float | int]) -> list[str]:
    steps = stats["mean_steps"]
    step_text = "-" if not np.isfinite(steps) else f"{steps:.1f}"
    return [
        name,
        f"{stats['success']}/{stats['total']}",
        f"{stats['mean_error']:.3f}",
        f"{stats['max_error']:.3f}",
        f"{stats['mean_time']:.1f}",
        step_text,
        f"{stats['mean_posture']:.3f}",
    ]


# 双触点：各方法按抓取入口调用。ik NLP.py 没有 inverse_contacts，不进这张表。
def _contact_methods() -> list[tuple[str, object]]:
    return [
        ("NLS / ik.py", lambda case: inverse_contacts(
            case["pL"], case["pR"], state0=case["state0"], state_ref=case["state_ref"]
        )),
        ("加权雅可比", lambda case: ik_weightedJac.inverse_contacts(
            case["pL"], case["pR"], state0=case["state0"]
        )),
        ("零空间", lambda case: ik_ZeroSpace.inverse(
            case["pL"], case["pR"], state0=case["state0"]
        )),
        ("SQP", lambda case: ik_NLP_SQP.inverse_contacts(
            case["pL"], case["pR"], state0=case["state0"], state_ref=case["state_ref"]
        )),
        ("QP", lambda case: ik_NLP_QP.inverse_contacts(
            case["pL"], case["pR"], state0=case["state0"], state_ref=case["state_ref"]
        )),
        ("MPC", lambda case: ik_NLP_MPC.inverse_contacts(
            case["pL"], case["pR"], state0=case["state0"], state_ref=case["state_ref"]
        )),
    ]


# 单点 pM：零空间没有单点入口。ik NLP.py 只参加这张表。
def _point_methods(legacy_nlp) -> list[tuple[str, object]]:
    return [
        ("NLS / ik.py", lambda case: inverse(
            case["pM"], state0=case["state0"], state_ref=case["state_ref"], target_point="pM"
        )),
        ("NLP / ik NLP.py", lambda case: legacy_nlp.inverse(
            case["pM"], state0=case["state0"], state_ref=case["state_ref"], target_point="pM"
        )),
        ("加权雅可比", lambda case: ik_weightedJac.inverse(
            case["pM"], state0=case["state0"], target_point="pM"
        )),
        ("SQP", lambda case: ik_NLP_SQP.inverse(
            case["pM"], state0=case["state0"], state_ref=case["state_ref"], target_point="pM"
        )),
        ("QP", lambda case: ik_NLP_QP.inverse(
            case["pM"], state0=case["state0"], state_ref=case["state_ref"], target_point="pM"
        )),
        ("MPC", lambda case: ik_NLP_MPC.inverse(
            case["pM"], state0=case["state0"], state_ref=case["state_ref"], target_point="pM"
        )),
    ]


def _evaluate_task(cases: list[dict], methods: list[tuple[str, object]], task: str, tol_mm: float) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = {name: [] for name, _ in methods}
    for case in cases:
        for name, solver in methods:
            result, elapsed_ms, message = _run_solver(lambda: solver(case))
            if result is None:
                grouped[name].append(
                    {
                        "case": case["name"],
                        "ok": False,
                        "success": False,
                        "error_mm": float("inf"),
                        "time_ms": elapsed_ms,
                        "steps": -1,
                        "posture": float("nan"),
                        "message": message,
                    }
                )
                continue
            state = np.asarray(result["state"], dtype=float).reshape(9)
            if task == "contacts":
                error = _contact_error(state, case["pL"], case["pR"])
            else:
                error = _point_error(state, case["pM"], "pM")
            grouped[name].append(
                {
                    "case": case["name"],
                    "ok": True,
                    "success": bool(error <= tol_mm),
                    "error_mm": error,
                    "time_ms": elapsed_ms,
                    "steps": _step_count(result),
                    "posture": _posture_dev(state, case["state0"]),
                    "message": "",
                }
            )
    return grouped


def _print_summary(title: str, grouped: dict[str, list[dict]]) -> None:
    print(title)
    headers = ["方法", "成功", "平均误差/mm", "最大误差/mm", "平均耗时/ms", "平均步数", "姿态偏离"]
    rows = [_summary_row(name, _summarize(records)) for name, records in grouped.items()]
    _print_table(headers, rows)
    print()


def _print_case_errors(title: str, cases: list[dict], grouped: dict[str, list[dict]]) -> None:
    print(title)
    headers = ["算例"] + list(grouped.keys())
    rows = []
    for index, case in enumerate(cases):
        row = [case["name"]]
        for records in grouped.values():
            item = records[index]
            mark = "OK" if item["success"] else "NG"
            if not item["ok"]:
                row.append("ERR")
            else:
                row.append(f"{item['error_mm']:.2f}/{mark}")
        rows.append(row)
    _print_table(headers, rows, aligns=["left"] + ["right"] * (len(headers) - 1))
    print()


# 统一调用各 IK 脚本，在同一组可达目标上比较成功率、误差、耗时和相对初值的姿态偏离。
def compare_methods(n_random: int = 6, seed: int = 1, tol_mm: float = 0.5) -> None:
    cases = _benchmark_cases(n_random=n_random, seed=seed)
    legacy_nlp = _load_legacy_nlp()
    print(f"IK 方法对比  算例 {len(cases)} 组  tol = {tol_mm} mm  seed = {seed}")
    print("成功：末端误差不超过 tol。姿态偏离：||ACCURACY * (state - state0)||，相对出发状态。")
    print("带姿态正则的 NLS / SQP / QP / MPC 可能停在 0.5 mm 外侧，这是正则化后的最优点。")
    print()

    contact = _evaluate_task(cases, _contact_methods(), "contacts", tol_mm)
    _print_summary("双触点逆解（左右触点误差的较大值）", contact)
    _print_case_errors("双触点逐例误差 / mm", cases, contact)

    point = _evaluate_task(cases, _point_methods(legacy_nlp), "point", tol_mm)
    _print_summary("单点逆解（目标 pM）", point)
    _print_case_errors("单点逐例误差 / mm", cases, point)


# 主函数
if __name__ == "__main__":
    compare_methods()
