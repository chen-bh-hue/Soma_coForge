from __future__ import annotations

import numpy as np

import model

# 实时逆运动学，每周期一次二次规划（QP）。状态与 model.forward9 相同：
# state = [x_mm, y_mm, yaw_deg, q1…q6_deg]。
# 完整目标仍是
#   f(state) = 1/2 ||p(state) - target||^2 + 1/2 ||model.ACCURACY * (state - state_ref)||^2
# 一个控制周期里不把这个非线性问题解到底，只在当前状态把 p(state + δ) 换成 p + J δ，解一次凸二次规划：
#   min_δ  1/2 ||p + J δ - target||^2 + 1/2 ||W (posture + δ)||^2
#   s.t.   关节限位，以及 |δ| 不超过本周期步长上限
# 步长上限让这一步能在一个周期里执行。目标或测量状态变了，下个周期重新线性化再解。
# inverse 只是把 step 连起来，用来把同一个静止目标跟到底。精度差的自由度权重大，分到的步长小。
TASK_POINTS = ("pL", "pR", "pM", "o5")

# 单周期步长上限。前两项 mm，后七项度。
_MAX_STEP = np.array([30.0, 30.0, 15.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0])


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


# 目标函数值。用来确认这一步没有把真实代价抬高。
def objective(state, target_mm, state_ref, weights, target_point: str) -> float:
    """f = 1/2 ||p - target||^2 + 1/2 ||W (state - state_ref)||^2。"""
    position = model.forward9(state)[target_point] - target_mm
    pose = weights * _posture_error(np.asarray(state, dtype=float).reshape(9), state_ref)
    return float(0.5 * np.dot(position, position) + 0.5 * np.dot(pose, pose))


# 当前状态处的二次模型。决策变量是步长 δ，不是绝对状态。
# 返回 (H, c, 下界, 上界)，对应 min 1/2 δ^T H δ + c^T δ。
def quadratic_model(state, target_mm, state_ref, weights, target_point: str, max_step=None):
    """线性化后的凸二次规划数据。步长还要落在本周期上限里。"""
    current = np.asarray(state, dtype=float).reshape(9)
    jac = _position_jacobian_deg(current, target_point)
    position = model.forward9(current)[target_point] - target_mm
    pose = _posture_error(current, state_ref)
    hess = jac.T @ jac
    hess.flat[:: 10] += weights ** 2
    linear = jac.T @ position + (weights ** 2) * pose
    lower, upper = joint_bounds()
    step_cap = _MAX_STEP if max_step is None else np.asarray(max_step, dtype=float).reshape(9)
    step_lower = np.maximum(lower - current, -step_cap)
    step_upper = np.minimum(upper - current, step_cap)
    return hess, linear, step_lower, step_upper


# 一个控制周期。解一次二次规划，线搜索后走出可执行的一步。
def step(
    target_mm,
    state,
    state_ref=None,
    target_point: str = "pM",
    weights=None,
    max_step=None,
) -> dict[str, np.ndarray | float | str]:
    """实时规划的一步。目标变了就用新的测量状态再调用一次。"""
    if target_point not in TASK_POINTS:
        raise ValueError(f"未知目标点 {target_point}")
    target = _as_target(target_mm)
    weight = _as_weights(weights)
    lower, upper = joint_bounds()
    current = _project(state, lower, upper)
    reference = current.copy() if state_ref is None else _project(state_ref, lower, upper)
    hess, linear, step_lower, step_upper = quadratic_model(
        current, target, reference, weight, target_point, max_step
    )
    proposal = solve_box_qp(hess, linear, step_lower, step_upper)
    cost = objective(current, target, reference, weight, target_point)
    alpha = 1.0
    accepted = current
    delta = np.zeros(9)
    for _ in range(12):
        trial = _project(current + alpha * proposal, lower, upper)
        if objective(trial, target, reference, weight, target_point) < cost:
            accepted = trial
            delta = accepted - current
            break
        alpha *= 0.5
    position = model.forward9(accepted)[target_point]
    error = position - target
    return {
        "state": accepted,
        "delta": delta,
        "position": position,
        "error": error,
        "norm_mm": float(np.linalg.norm(error)),
        "cost": objective(accepted, target, reference, weight, target_point),
        "target_point": target_point,
        "method": "QP",
    }


# 逆运动学。把单周期 QP 连起来，直到步长消失。tol_mm 只用来判断位置是否到位。
# 静止目标可以这样跟完；目标在动时，每个周期只调用 step。
def inverse(
    target_mm,
    state0=None,
    state_ref=None,
    target_point: str = "pM",
    weights=None,
    tol_mm: float = 0.5,
    max_iter: int = 60,
) -> dict[str, np.ndarray | float | int | bool | str]:
    """重复单周期二次规划，直到这一步不再下降。"""
    if target_point not in TASK_POINTS:
        raise ValueError(f"未知目标点 {target_point}")
    target = _as_target(target_mm)
    weight = _as_weights(weights)
    lower, upper = joint_bounds()
    state = np.zeros(9) if state0 is None else np.asarray(state0, dtype=float).reshape(9)
    state = _project(state, lower, upper)
    reference = state.copy() if state_ref is None else _project(state_ref, lower, upper)

    iterations = 0
    for iterations in range(1, max_iter + 1):
        moved = step(target, state, state_ref=reference, target_point=target_point, weights=weight)
        state = moved["state"]
        if float(np.linalg.norm(moved["delta"])) < 1e-4:
            break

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
        "cost": float(0.5 * np.dot(error, error) + 0.5 * np.dot(pose_error, pose_error)),
        "success": bool(norm <= tol_mm),
        "iterations": int(iterations),
        "target_point": target_point,
        "method": "QP",
    }


# 一个控制周期，目标是左右两个触点。二次模型同时修正两端的位置。
def step_contacts(target_L, target_R, state, state_ref=None, weights=None, max_step=None):
    """实时规划的一步，跟踪线段两端。"""
    goal = np.concatenate([_as_target(target_L), _as_target(target_R)])
    weight = _as_weights(weights)
    lower, upper = joint_bounds()
    current = _project(state, lower, upper)
    reference = current.copy() if state_ref is None else _project(state_ref, lower, upper)
    pose = model.forward9(current)
    position = np.concatenate([pose["pL"], pose["pR"]]) - goal
    jac = np.vstack([_position_jacobian_deg(current, "pL"), _position_jacobian_deg(current, "pR")])
    hess = jac.T @ jac
    hess.flat[:: 10] += weight ** 2
    linear = jac.T @ position + (weight ** 2) * _posture_error(current, reference)
    step_cap = _MAX_STEP if max_step is None else np.asarray(max_step, dtype=float).reshape(9)
    proposal = solve_box_qp(
        hess,
        linear,
        np.maximum(lower - current, -step_cap),
        np.minimum(upper - current, step_cap),
    )
    cost = float(0.5 * np.dot(position, position) + 0.5 * np.dot(weight * _posture_error(current, reference), weight * _posture_error(current, reference)))
    alpha = 1.0
    accepted = current
    delta = np.zeros(9)
    for _ in range(12):
        trial = _project(current + alpha * proposal, lower, upper)
        trial_pose = model.forward9(trial)
        trial_position = np.concatenate([trial_pose["pL"], trial_pose["pR"]]) - goal
        trial_pose_err = weight * _posture_error(trial, reference)
        trial_cost = float(0.5 * np.dot(trial_position, trial_position) + 0.5 * np.dot(trial_pose_err, trial_pose_err))
        if trial_cost < cost:
            accepted = trial
            delta = accepted - current
            break
        alpha *= 0.5
    arrived = model.forward9(accepted)
    error = np.concatenate([arrived["pL"], arrived["pR"]]) - goal
    return {"state": accepted, "delta": delta, "error": error, "norm_mm": float(np.linalg.norm(error))}


# 把单周期 QP 连起来，直到两个触点都不再明显下降。
def inverse_contacts(
    target_L,
    target_R,
    state0=None,
    state_ref=None,
    weights=None,
    tol_mm: float = 0.5,
    max_iter: int = 60,
) -> dict[str, np.ndarray | float | int | bool]:
    """重复单周期二次规划，跟踪线段两端。"""
    lower, upper = joint_bounds()
    state = np.zeros(9) if state0 is None else np.asarray(state0, dtype=float).reshape(9)
    state = _project(state, lower, upper)
    reference = state.copy() if state_ref is None else _project(state_ref, lower, upper)
    path = [state.copy()]
    iterations = 0
    for iterations in range(1, max_iter + 1):
        moved = step_contacts(target_L, target_R, state, state_ref=reference, weights=weights)
        state = np.asarray(moved["state"], dtype=float).reshape(9)
        path.append(state.copy())
        if float(np.linalg.norm(moved["delta"])) < 1e-4:
            break
    pose = model.forward9(state)
    goal = np.concatenate([_as_target(target_L), _as_target(target_R)])
    error = np.concatenate([pose["pL"], pose["pR"]]) - goal
    left = float(np.linalg.norm(error[:3]))
    right = float(np.linalg.norm(error[3:]))
    return {
        "state": state,
        "trajectory": np.vstack(path),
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
    one = step(target, home, state_ref=home, target_point="pM")
    print(
        "单周期 QP 误差 / mm:",
        round(one["norm_mm"], 4),
        "步长:",
        np.round(one["delta"], 2),
    )
    solved = inverse(target, state0=home, target_point="pM")
    print("跟完目标误差 / mm:", round(solved["norm_mm"], 4), "success:", solved["success"], "iter:", solved["iterations"])
    print("解出的状态:", np.round(solved["state"], 2))

    rng = np.random.default_rng(1)
    sample = model.sample_state(1, rng=rng)[0]
    reached = model.forward9(sample)["pL"]
    guess = _project(sample + rng.normal(0.0, 8.0, size=9), *joint_bounds())
    back = inverse(reached, state0=guess, state_ref=sample, target_point="pL")
    print("回到采样位形误差 / mm:", round(back["norm_mm"], 4), "success:", back["success"])

    state = model.pack_state([40.0, -25.0, 20.0], [15.0, -20.0, 30.0, -25.0, 10.0, 5.0])
    near = model.forward9(state)["pM"] + np.array([3.0, -2.0, 1.0])
    hess, linear, _, _ = quadratic_model(state, near, state, model.ACCURACY, "pM", max_step=np.full(9, 1e6))
    solved_step = solve_box_qp(hess, linear, np.full(9, -1e6), np.full(9, 1e6))
    free = np.linalg.solve(hess, -linear)
    print(f"无约束 QP 核对: max|差| = {np.max(np.abs(solved_step - free)):.3e}")


# 主函数
if __name__ == "__main__":
    _demo()
