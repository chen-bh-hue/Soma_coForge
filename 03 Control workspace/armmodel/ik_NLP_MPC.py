from __future__ import annotations

import numpy as np

import model

# 连续运动的逆运动学，模型预测控制（MPC）。状态与 model.forward9 相同：
# state = [x_mm, y_mm, yaw_deg, q1…q6_deg]。
# 一次规划同时决定未来 horizon 个状态 q_1…q_N，而不是只给一个终点。每个结点的代价仍是
#   1/2 ||p(q_k) - target_k||^2 + 1/2 ||model.ACCURACY * (q_k - state_ref)||^2
# 结点越靠后权重越大，末端结点的权重为 1，和静态问题一致。再加相邻状态的平滑项
#   1/2 ||rate * (q_k - q_{k-1})||^2
# 把动作摊开。约束是每个结点的关节限位，以及相对当前线性化点的信赖域。
# 求解时沿名义轨迹线性化，做成一个大的带边界二次规划，解完再重新线性化。
# plan 给出整段预测；inverse 只执行第一结点，然后重新规划，适合目标连续变化。
TASK_POINTS = ("pL", "pR", "pM", "o5")

# 相邻状态的平滑权重。前两项每毫米，后七项每度。
_RATE = np.array([0.8, 0.8, 1.2, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5])
# 一次线性化允许名义轨迹移动的距离。前两项 mm，后七项度。
_TRUST = np.array([80.0, 80.0, 30.0, 20.0, 20.0, 20.0, 20.0, 20.0, 20.0])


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


# 辅助函数：一个目标广播成时域上的点列，或直接收下 (horizon, 3) 的路径。单位 mm。
def _as_targets(targets, horizon: int) -> np.ndarray:
    values = np.asarray(targets, dtype=float)
    if values.shape == (3,):
        return np.repeat(_as_target(values).reshape(1, 3), horizon, axis=0)
    if values.ndim == 2 and values.shape == (horizon, 3):
        if not np.all(np.isfinite(values)):
            raise ValueError("路径上的目标点必须是有限的，单位 mm")
        return values.copy()
    raise ValueError(f"目标应是 [x, y, z]，或长度等于时域 {horizon} 的点列")


# 辅助函数：姿态权重整理成长度 9。缺省用 model.ACCURACY。
def _as_weights(weights) -> np.ndarray:
    if weights is None:
        return model.ACCURACY.copy()
    values = np.asarray(weights, dtype=float).reshape(9)
    if np.any(values < 0.0):
        raise ValueError("权重不能为负")
    return values


# 辅助函数：平滑权重整理成长度 9。缺省用 _RATE。
def _as_rate(rate) -> np.ndarray:
    values = _RATE if rate is None else np.asarray(rate, dtype=float).reshape(9)
    if np.any(values < 0.0):
        raise ValueError("平滑权重不能为负")
    return values.astype(float)


# 结点权重。最后一个结点为 1，和静态目标一致；前面的结点更轻，用来留出过渡。
def _stage_weight(index: int, horizon: int) -> float:
    return (index + 1) / float(horizon)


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
    delta = np.asarray(state, dtype=float).reshape(9) - state_ref
    delta[2] = (delta[2] + 180.0) % 360.0 - 180.0
    return delta


# 位置对状态的雅可比，形状 (3, 9)。x、y 列为 mm/mm，角度列为 mm/deg，与 state 的单位一致。
def _position_jacobian_deg(state, target_point: str) -> np.ndarray:
    jac = np.array(model.jacobian9(state, target_point), dtype=float, copy=True)
    jac[:, 2:] *= np.deg2rad(1.0)
    return jac


# 左右触点叠成的 6 维目标。contacts 是 (pL, pR)。
def _contact_goal(contacts) -> np.ndarray:
    return np.concatenate([
        np.asarray(contacts[0], dtype=float).reshape(3),
        np.asarray(contacts[1], dtype=float).reshape(3),
    ])


# 当前任务位置和雅可比。contacts 为空时仍是单个点；否则是 [pL; pR]，雅可比 6×9。
def _task_position(state, target_point: str, contacts=None) -> tuple[np.ndarray, np.ndarray]:
    pose = model.forward9(state)
    if contacts is None:
        return pose[target_point], _position_jacobian_deg(state, target_point)
    position = np.concatenate([pose["pL"], pose["pR"]])
    jac = np.vstack([
        _position_jacobian_deg(state, "pL"),
        _position_jacobian_deg(state, "pR"),
    ])
    return position, jac


# 单点看向量范数；双触点要求每一端都不超过容差。
def _task_reached(position: np.ndarray, goal: np.ndarray, tol_mm: float, contacts) -> bool:
    error = position - goal
    if contacts is None:
        return float(np.linalg.norm(error)) <= tol_mm
    return bool(np.linalg.norm(error[:3]) <= tol_mm and np.linalg.norm(error[3:]) <= tol_mm)


# 整段预测的真实代价。结点权重和平滑项与二次模型一致，位置用正运动学而不是线性化。
def horizon_cost(q0, trajectory, goals, state_ref, weights, rate, target_point: str, contacts=None) -> float:
    """时域代价。q0 是已经发生的状态，trajectory 是 q_1…q_N。"""
    previous = np.asarray(q0, dtype=float).reshape(9)
    total = 0.0
    horizon = trajectory.shape[0]
    for index in range(horizon):
        scale = _stage_weight(index, horizon)
        position, _ = _task_position(trajectory[index], target_point, contacts)
        error = position - goals[index]
        pose = weights * _posture_error(trajectory[index], state_ref)
        move = rate * (trajectory[index] - previous)
        total += scale * (0.5 * np.dot(error, error) + 0.5 * np.dot(pose, pose))
        total += 0.5 * np.dot(move, move)
        previous = trajectory[index]
    return float(total)


# 沿名义轨迹线性化后的时域二次规划。决策变量按 [q_1; …; q_N] 排成长度 9N 的向量。
def horizon_quadratic(q0, nominal, goals, state_ref, weights, rate, target_point: str, contacts=None):
    """返回 (H, c)。在 nominal 处，H q + c 与真实代价的梯度一致。"""
    horizon = nominal.shape[0]
    size = horizon * 9
    hess = np.zeros((size, size))
    linear = np.zeros(size)
    weight2 = weights ** 2
    rate2 = rate ** 2
    previous = np.asarray(q0, dtype=float).reshape(9)
    for index in range(horizon):
        scale = _stage_weight(index, horizon)
        current = nominal[index]
        slot = slice(index * 9, (index + 1) * 9)
        position, jac = _task_position(current, target_point, contacts)
        # p + J (q - q_nom) - goal = J q - b。
        bias = goals[index] - position + jac @ current
        hess[slot, slot] += scale * (jac.T @ jac)
        linear[slot] += scale * (-(jac.T @ bias))
        pose = _posture_error(current, state_ref)
        hess[slot, slot] += scale * np.diag(weight2)
        linear[slot] += scale * weight2 * (pose - current)
        if index == 0:
            hess[slot, slot] += np.diag(rate2)
            linear[slot] += -rate2 * previous
        else:
            ahead = slot
            behind = slice((index - 1) * 9, index * 9)
            hess[ahead, ahead] += np.diag(rate2)
            hess[behind, behind] += np.diag(rate2)
            hess[ahead, behind] -= np.diag(rate2)
            hess[behind, ahead] -= np.diag(rate2)
        previous = current
    return hess, linear


# 名义轨迹上每个结点的边界：关节限位，再和信赖域取交。
def _trust_bounds(nominal: np.ndarray, trust: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lower, upper = joint_bounds()
    stacked_lower = np.maximum(lower, nominal - trust).reshape(-1)
    stacked_upper = np.minimum(upper, nominal + trust).reshape(-1)
    return stacked_lower, stacked_upper


# 一次开环预测。targets 是一个点，或与 horizon 等长的路径，单位 mm。
# 只线性化 passes 轮。返回的 trajectory 形状 (horizon, 9)，第一行是下一步要执行的状态。
def plan(
    state,
    targets,
    state_ref=None,
    target_point: str = "pM",
    weights=None,
    rate=None,
    horizon: int = 8,
    passes: int = 6,
    trust=None,
    contacts=None,
) -> dict[str, np.ndarray | float | int | str]:
    """滚动时域里的一次规划。连续运动时执行第一行，再以新的状态调用。"""
    if contacts is None and target_point not in TASK_POINTS:
        raise ValueError(f"未知目标点 {target_point}")
    if horizon < 1:
        raise ValueError("时域至少为 1")
    weight = _as_weights(weights)
    smooth = _as_rate(rate)
    trust_box = _TRUST if trust is None else np.asarray(trust, dtype=float).reshape(9)
    lower, upper = joint_bounds()
    q0 = _project(state, lower, upper)
    reference = q0.copy() if state_ref is None else _project(state_ref, lower, upper)
    if contacts is None:
        goals = _as_targets(targets, horizon)
    else:
        goals = np.repeat(_contact_goal(contacts).reshape(1, 6), horizon, axis=0)
    nominal = np.repeat(q0.reshape(1, 9), horizon, axis=0)

    for _ in range(passes):
        hess, linear = horizon_quadratic(q0, nominal, goals, reference, weight, smooth, target_point, contacts)
        box_lower, box_upper = _trust_bounds(nominal, trust_box)
        proposal = solve_box_qp(hess, linear, box_lower, box_upper, x0=nominal.reshape(-1))
        proposal = proposal.reshape(horizon, 9)
        if float(np.max(np.abs(proposal - nominal))) < 1e-3:
            nominal = proposal
            break
        cost = horizon_cost(q0, nominal, goals, reference, weight, smooth, target_point, contacts)
        alpha = 1.0
        accepted = False
        for _line in range(12):
            blended = (1.0 - alpha) * nominal + alpha * proposal
            trial = np.minimum(np.maximum(blended, lower), upper)
            if horizon_cost(q0, trial, goals, reference, weight, smooth, target_point, contacts) < cost:
                nominal = trial
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            break

    positions = np.vstack([_task_position(nominal[index], target_point, contacts)[0] for index in range(horizon)])
    errors = np.linalg.norm(positions - goals, axis=1)
    return {
        "trajectory": nominal,
        "positions": positions,
        "errors_mm": errors,
        "terminal_state": nominal[-1].copy(),
        "terminal_norm_mm": float(errors[-1]),
        "cost": horizon_cost(q0, nominal, goals, reference, weight, smooth, target_point, contacts),
        "horizon": int(horizon),
        "target_point": target_point,
        "method": "MPC",
    }


# 逆运动学。每个周期只执行预测的第一结点，然后按新状态重规划。
# targets 在各周期都是同一个点或同一条路径。state_ref 固定为初值，除非另外给定。
def inverse(
    target_mm,
    state0=None,
    state_ref=None,
    target_point: str = "pM",
    weights=None,
    rate=None,
    horizon: int = 8,
    tol_mm: float = 0.5,
    max_cycles: int = 25,
    contacts=None,
) -> dict[str, np.ndarray | float | int | bool | str]:
    """滚动时域跟踪。返回最后执行到的状态，以及实际走过的状态序列。"""
    if contacts is None and target_point not in TASK_POINTS:
        raise ValueError(f"未知目标点 {target_point}")
    goal = _as_target(target_mm) if contacts is None else _contact_goal(contacts)
    lower, upper = joint_bounds()
    state = np.zeros(9) if state0 is None else np.asarray(state0, dtype=float).reshape(9)
    state = _project(state, lower, upper)
    reference = state.copy() if state_ref is None else _project(state_ref, lower, upper)
    weight = _as_weights(weights)
    path = [state.copy()]
    cycles = 0
    for cycles in range(1, max_cycles + 1):
        position, _ = _task_position(state, target_point, contacts)
        if _task_reached(position, goal, tol_mm, contacts):
            break
        planned = plan(
            state,
            target_mm,
            state_ref=reference,
            target_point=target_point,
            weights=weight,
            rate=rate,
            horizon=horizon,
            contacts=contacts,
        )
        nxt = planned["trajectory"][0]
        if float(np.max(np.abs(nxt - state))) < 1e-4:
            state = nxt
            break
        state = nxt
        path.append(state.copy())

    position, _ = _task_position(state, target_point, contacts)
    error = position - goal
    if contacts is None:
        norm = float(np.linalg.norm(error))
        success = bool(norm <= tol_mm)
    else:
        left = float(np.linalg.norm(error[:3]))
        right = float(np.linalg.norm(error[3:]))
        norm = max(left, right)
        success = bool(left <= tol_mm and right <= tol_mm)
    pose_error = weight * _posture_error(state, reference)
    return {
        "state": state,
        "trajectory": np.vstack(path),
        "position": position,
        "error": error,
        "norm_mm": norm,
        "position_cost": float(0.5 * np.dot(error, error)),
        "posture_cost": float(0.5 * np.dot(pose_error, pose_error)),
        "cost": float(0.5 * np.dot(error, error) + 0.5 * np.dot(pose_error, pose_error)),
        "success": success,
        "cycles": int(cycles),
        "target_point": target_point,
        "method": "MPC",
    }


# 逆运动学，目标是左右两个触点。滚动时域跟踪这条线段的两端。
def inverse_contacts(
    target_L,
    target_R,
    state0=None,
    state_ref=None,
    weights=None,
    rate=None,
    horizon: int = 8,
    tol_mm: float = 0.5,
    max_cycles: int = 25,
):
    """滚动时域跟踪线段两端。"""
    return inverse(
        None,
        state0=state0,
        state_ref=state_ref,
        weights=weights,
        rate=rate,
        horizon=horizon,
        tol_mm=tol_mm,
        max_cycles=max_cycles,
        contacts=(target_L, target_R),
    )


# 演示函数
def _demo() -> None:
    home = np.zeros(9)
    pose = model.forward9(home)
    target = pose["pM"] + np.array([180.0, -60.0, -140.0])
    predicted = plan(home, target, state_ref=home, target_point="pM")
    gaps = np.diff(predicted["trajectory"], axis=0)
    print(
        "开环末端误差 / mm:",
        round(predicted["terminal_norm_mm"], 4),
        "结点误差:",
        np.round(predicted["errors_mm"], 1),
    )
    print("相邻结点最大变化:", np.round(np.max(np.abs(gaps), axis=0), 2))

    nominal = np.repeat(home.reshape(1, 9), predicted["horizon"], axis=0)
    goals = np.repeat(target.reshape(1, 3), predicted["horizon"], axis=0)
    hess, linear = horizon_quadratic(home, nominal, goals, home, model.ACCURACY, _RATE, "pM")
    flat = nominal.reshape(-1)
    analytic = hess @ flat + linear
    numerical = np.zeros_like(flat)
    step = np.tile(np.array([1e-3, 1e-3, 1e-4, 1e-4, 1e-4, 1e-4, 1e-4, 1e-4, 1e-4]), predicted["horizon"])
    for index in range(flat.size):
        plus = nominal.copy()
        minus = nominal.copy()
        plus.reshape(-1)[index] += step[index]
        minus.reshape(-1)[index] -= step[index]
        numerical[index] = (
            horizon_cost(home, plus, goals, home, model.ACCURACY, _RATE, "pM")
            - horizon_cost(home, minus, goals, home, model.ACCURACY, _RATE, "pM")
        ) / (2.0 * step[index])
    print(f"时域梯度核对: max|差| = {np.max(np.abs(analytic - numerical)):.3e}")

    solved = inverse(target, state0=home, target_point="pM")
    motion = np.diff(solved["trajectory"], axis=0)
    print(
        "滚动执行误差 / mm:",
        round(solved["norm_mm"], 4),
        "success:",
        solved["success"],
        "cycles:",
        solved["cycles"],
    )
    print("实际步间最大变化:", np.round(np.max(np.abs(motion), axis=0), 2))


# 主函数
if __name__ == "__main__":
    _demo()
