from __future__ import annotations

import numpy as np

import model

# 静态逆运动学，序列二次规划（SQP）。状态与 model.forward9 相同：
# state = [x_mm, y_mm, yaw_deg, q1…q6_deg]。
# 优化目标与带约束的非线性最小二乘相同：
#   min_state  1/2 ||p(state) - target||^2 + 1/2 ||model.ACCURACY * (state - state_ref)||^2
#   s.t.       关节角落在舵机限位内，x、y、yaw 不设机械限位
# 每一轮把目标在当前状态处做成二次模型，解一个带边界的二次规划得到步长，再沿该方向做线搜索。
# 二次模型的 Hessian 用残差雅可比的高斯–牛顿近似 Jr^T Jr。迭代到步长消失，得到这个非线性问题的静态最优。
# 精度差的自由度权重大，最优解里少动。
TASK_POINTS = ("pL", "pR", "pM", "o5")


# 带边界二次规划：min 1/2 x^T H x + c^T x，lower ≤ x ≤ upper。H 对称正定，边界可以是无穷。
def solve_box_qp(hess, linear, lower, upper, x0=None, max_iter=None) -> np.ndarray:
    """有效集法。返回边界内的解，长度与 linear 相同。"""
    hess = np.array(hess, dtype=float, copy=True)
    hess = 0.5 * (hess + hess.T)
    size = linear.size
    hess.flat[:: size + 1] += 1e-12
    linear = np.asarray(linear, dtype=float).reshape(size)
    lower = np.asarray(lower, dtype=float).reshape(size)
    upper = np.asarray(upper, dtype=float).reshape(size)
    point = np.zeros(size) if x0 is None else np.asarray(x0, dtype=float).reshape(size).copy()
    point = np.minimum(np.maximum(point, lower), upper)
    # 0 自由，-1 钉在下限，+1 钉在上限。
    bound = np.zeros(size, dtype=int)
    cap = 4 * size if max_iter is None else max_iter
    seen: set[tuple[int, ...]] = set()
    for _ in range(cap):
        free = np.flatnonzero(bound == 0)
        key = tuple(bound.tolist())
        if key in seen:
            break
        seen.add(key)
        if free.size:
            fixed = np.flatnonzero(bound != 0)
            rhs = -linear[free]
            if fixed.size:
                rhs = rhs - hess[np.ix_(free, fixed)] @ point[fixed]
            target = point.copy()
            target[free] = np.linalg.solve(hess[np.ix_(free, free)], rhs)
            inside = np.all(target[free] >= lower[free] - 1e-10) and np.all(target[free] <= upper[free] + 1e-10)
            if inside:
                point = np.minimum(np.maximum(target, lower), upper)
            else:
                direction = target - point
                alpha = 1.0
                hit: tuple[int, int] | None = None
                for index in free:
                    if direction[index] < -1e-14 and np.isfinite(lower[index]):
                        ratio = (lower[index] - point[index]) / direction[index]
                        if 0.0 <= ratio < alpha:
                            alpha, hit = ratio, (int(index), -1)
                    elif direction[index] > 1e-14 and np.isfinite(upper[index]):
                        ratio = (upper[index] - point[index]) / direction[index]
                        if 0.0 <= ratio < alpha:
                            alpha, hit = ratio, (int(index), 1)
                point = np.minimum(np.maximum(point + alpha * direction, lower), upper)
                if hit is not None:
                    index, side = hit
                    bound[index] = side
                    point[index] = lower[index] if side < 0 else upper[index]
                    continue
        grad = hess @ point + linear
        worst = 0.0
        release = None
        for index in range(size):
            if bound[index] == -1 and np.isfinite(lower[index]) and -grad[index] > worst:
                worst, release = -grad[index], index
            elif bound[index] == 1 and np.isfinite(upper[index]) and grad[index] > worst:
                worst, release = grad[index], index
        if release is None or worst < 1e-8:
            return point
        bound[release] = 0
    return point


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


# 目标函数值。前一项是位置，后一项是加权姿态，都乘了 1/2。
def objective(state, target_mm, state_ref, weights, target_point: str) -> float:
    """f = 1/2 ||p - target||^2 + 1/2 ||W (state - state_ref)||^2。"""
    position = model.forward9(state)[target_point] - target_mm
    pose = weights * _posture_error(np.asarray(state, dtype=float).reshape(9), state_ref)
    return float(0.5 * np.dot(position, position) + 0.5 * np.dot(pose, pose))


# 目标函数对状态的梯度，长度 9。航向最短角差在 ±180° 处不可导，其余地方导数为 1。
def gradient(state, target_mm, state_ref, weights, target_point: str) -> np.ndarray:
    """∇f = J^T (p - target) + W^2 (state - state_ref)。"""
    current = np.asarray(state, dtype=float).reshape(9)
    position = model.forward9(current)[target_point] - target_mm
    pose = _posture_error(current, state_ref)
    jac = _position_jacobian_deg(current, target_point)
    return jac.T @ position + (weights ** 2) * pose


# 最小二乘残差。前 3 项是位置误差（mm），后 9 项是加权姿态误差（折成 mm）。
def residual(state, target_mm, state_ref, weights, target_point: str) -> np.ndarray:
    position = model.forward9(state)[target_point]
    pose = weights * _posture_error(np.asarray(state, dtype=float).reshape(9), state_ref)
    return np.concatenate([position - target_mm, pose])


# 残差对状态的雅可比，形状 (12, 9)。高斯–牛顿 Hessian 是它的转置乘自身。
def residual_jacobian(state, target_mm, state_ref, weights, target_point: str) -> np.ndarray:
    del target_mm, state_ref
    rows = np.zeros((12, 9))
    rows[:3] = _position_jacobian_deg(state, target_point)
    rows[3:] = np.diag(weights)
    return rows


# 逆运动学。输入世界系目标点和初值，用 SQP 解到上面这个非线性问题的静态最优。
# target_point 取 pL、pR、pM、o5。state0 是迭代初值；state_ref 是姿态项拉住的参考状态，缺省等于初值。
# tol_mm 只判断位置误差，姿态项不要求降到 0。
def inverse(
    target_mm,
    state0=None,
    state_ref=None,
    target_point: str = "pM",
    weights=None,
    tol_mm: float = 0.5,
    max_iter: int = 40,
) -> dict[str, np.ndarray | float | int | bool | str]:
    """序列二次规划。每轮的子问题是当前线性化下的带边界二次规划。"""
    if target_point not in TASK_POINTS:
        raise ValueError(f"未知目标点 {target_point}")
    target = _as_target(target_mm)
    weight = _as_weights(weights)
    lower, upper = joint_bounds()
    state = np.zeros(9) if state0 is None else np.asarray(state0, dtype=float).reshape(9)
    state = _project(state, lower, upper)
    reference = state.copy() if state_ref is None else _project(state_ref, lower, upper)

    iterations = 0
    converged = False
    for iterations in range(1, max_iter + 1):
        remain = residual(state, target, reference, weight, target_point)
        jac = residual_jacobian(state, target, reference, weight, target_point)
        step = solve_box_qp(jac.T @ jac, jac.T @ remain, lower - state, upper - state)
        if float(np.linalg.norm(step)) < 1e-4:
            converged = True
            break
        cost = objective(state, target, reference, weight, target_point)
        alpha = 1.0
        accepted = False
        for _ in range(16):
            trial = _project(state + alpha * step, lower, upper)
            if objective(trial, target, reference, weight, target_point) < cost:
                state = trial
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            break

    position = model.forward9(state)[target_point]
    error = position - target
    norm = float(np.linalg.norm(error))
    pose_error = weight * _posture_error(state, reference)
    cost = float(0.5 * np.dot(error, error) + 0.5 * np.dot(pose_error, pose_error))
    return {
        "state": state,
        "position": position,
        "error": error,
        "norm_mm": norm,
        "position_cost": float(0.5 * np.dot(error, error)),
        "posture_cost": float(0.5 * np.dot(pose_error, pose_error)),
        "cost": cost,
        "success": bool(norm <= tol_mm),
        "converged": bool(converged),
        "iterations": int(iterations),
        "target_point": target_point,
        "method": "SQP",
    }


# 逆运动学，目标是左右两个触点。二次规划的残差前 6 项是两个触点，后 9 项仍是加权姿态。
def inverse_contacts(
    target_L,
    target_R,
    state0=None,
    state_ref=None,
    weights=None,
    tol_mm: float = 0.5,
    max_iter: int = 40,
) -> dict[str, np.ndarray | float | int | bool]:
    """序列二次规划跟踪线段两端。成功条件是每个触点的误差都不超过 tol_mm。"""
    goal = np.concatenate([_as_target(target_L), _as_target(target_R)])
    weight = _as_weights(weights)
    lower, upper = joint_bounds()
    state = np.zeros(9) if state0 is None else np.asarray(state0, dtype=float).reshape(9)
    state = _project(state, lower, upper)
    reference = state.copy() if state_ref is None else _project(state_ref, lower, upper)

    iterations = 0
    for iterations in range(1, max_iter + 1):
        pose = model.forward9(state)
        position = np.concatenate([pose["pL"], pose["pR"]]) - goal
        remain = np.concatenate([position, weight * _posture_error(state, reference)])
        jac = np.zeros((15, 9))
        jac[:3] = _position_jacobian_deg(state, "pL")
        jac[3:6] = _position_jacobian_deg(state, "pR")
        jac[6:] = np.diag(weight)
        step = solve_box_qp(jac.T @ jac, jac.T @ remain, lower - state, upper - state)
        if float(np.linalg.norm(step)) < 1e-4:
            break
        cost = float(0.5 * np.dot(remain, remain))
        alpha = 1.0
        accepted = False
        for _ in range(16):
            trial = _project(state + alpha * step, lower, upper)
            trial_pose = model.forward9(trial)
            trial_position = np.concatenate([trial_pose["pL"], trial_pose["pR"]]) - goal
            trial_remain = np.concatenate([trial_position, weight * _posture_error(trial, reference)])
            if float(0.5 * np.dot(trial_remain, trial_remain)) < cost:
                state = trial
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            break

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
        "iterations": int(iterations),
    }


# 演示函数
def _demo() -> None:
    home = np.zeros(9)
    pose = model.forward9(home)
    target = pose["pM"] + np.array([180.0, -60.0, -140.0])
    solved = inverse(target, state0=home, target_point="pM")
    print("平移目标误差 / mm:", round(solved["norm_mm"], 4), "success:", solved["success"], "iter:", solved["iterations"])
    print("解出的状态:", np.round(solved["state"], 2))

    rng = np.random.default_rng(1)
    sample = model.sample_state(1, rng=rng)[0]
    reached = model.forward9(sample)["pL"]
    guess = _project(sample + rng.normal(0.0, 8.0, size=9), *joint_bounds())
    back = inverse(reached, state0=guess, state_ref=sample, target_point="pL")
    print("回到采样位形误差 / mm:", round(back["norm_mm"], 4), "success:", back["success"])

    state = model.pack_state([40.0, -25.0, 20.0], [15.0, -20.0, 30.0, -25.0, 10.0, 5.0])
    analytic = gradient(state, target, home, model.ACCURACY, "pM")
    numerical = np.zeros(9)
    step = np.array([1e-3, 1e-3, 1e-4, 1e-4, 1e-4, 1e-4, 1e-4, 1e-4, 1e-4])
    for index in range(9):
        plus = state.copy()
        minus = state.copy()
        plus[index] += step[index]
        minus[index] -= step[index]
        numerical[index] = (
            objective(plus, target, home, model.ACCURACY, "pM")
            - objective(minus, target, home, model.ACCURACY, "pM")
        ) / (2.0 * step[index])
    print(f"梯度核对: max|差| = {np.max(np.abs(analytic - numerical)):.3e}")


# 主函数
if __name__ == "__main__":
    _demo()
