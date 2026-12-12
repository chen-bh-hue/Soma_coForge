from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from . import _kinematics as model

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


# 演示函数
def _demo() -> None:
    home = np.zeros(9)
    pose = model.forward9(home)
    target = pose["pM"] + np.array([180.0, -60.0, -140.0])
    solved = inverse(target, state0=home, target_point="pM")
    print("平移目标误差 / mm:", round(solved["norm_mm"], 4), "success:", solved["success"])
    print("解出的状态:", np.round(solved["state"], 2))

    rng = np.random.default_rng(1)
    sample = model.sample_state(1, rng=rng)[0]
    reached = model.forward9(sample)["pL"]
    guess = _project(sample + rng.normal(0.0, 8.0, size=9), *joint_bounds())
    back = inverse(reached, state0=guess, state_ref=sample, target_point="pL", tol_mm=0.5)
    print("回到采样位形误差 / mm:", round(back["norm_mm"], 4), "success:", back["success"])

    state = model.pack_state([40.0, -25.0, 20.0], [15.0, -20.0, 30.0, -25.0, 10.0, 5.0])
    numerical = np.zeros((12, 9))
    step = np.array([1e-3, 1e-3, 1e-4, 1e-4, 1e-4, 1e-4, 1e-4, 1e-4, 1e-4])
    for index in range(9):
        plus = state.copy()
        minus = state.copy()
        plus[index] += step[index]
        minus[index] -= step[index]
        numerical[:, index] = (
            residual(plus, target, home, model.ACCURACY, "pM")
            - residual(minus, target, home, model.ACCURACY, "pM")
        ) / (2.0 * step[index])
    analytic = residual_jacobian(state, target, home, model.ACCURACY, "pM")
    gap = np.max(np.abs(analytic - numerical))
    print(f"残差雅可比核对: max|差| = {gap:.3e}")


# 主函数
if __name__ == "__main__":
    _demo()
