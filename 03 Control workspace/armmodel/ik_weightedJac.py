from __future__ import annotations

import numpy as np

import model

# 位置逆运动学，加权雅可比伪逆。状态与 model.forward9 相同：
# state = [x_mm, y_mm, yaw_deg, q1…q6_deg]。
# 每一步在 J δstate = 位置误差 的解里，取运动精度加权范数最小的那个：
#   min  1/2 ||diag(ACCURACY) δstate||^2
#   s.t. J δstate = target - p(state)
# 解是 δstate = W^{-1} J_w^T (J_w J_w^T + λ I)^{-1} (target - p)，其中 J_w = J W^{-1}，W = diag(ACCURACY)。
# 精度差的自由度权重大，分到的步长小。λ 是阻尼，避免雅可比降秩时步长失控。
# 关节碰到限位时，该分量不再向限位外更新。
TASK_POINTS = ("pL", "pR", "pM", "o5")

# 单步上限。前两项 mm，后七项度。防止一次牛顿步跨得太远。
_MAX_STEP = np.array([40.0, 40.0, 20.0, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0])


# 辅助函数：目标点整理成世界系 [x, y, z]，单位 mm。
def _as_target(target_mm) -> np.ndarray:
    target = np.asarray(target_mm, dtype=float).reshape(3)
    if not np.all(np.isfinite(target)):
        raise ValueError("目标点必须是有限的 [x, y, z]，单位 mm")
    return target


# 辅助函数：运动精度整理成长度 9，作为加权伪逆的权重。缺省用 model.ACCURACY。
def _as_accuracy(accuracy) -> np.ndarray:
    values = model.ACCURACY if accuracy is None else np.asarray(accuracy, dtype=float).reshape(9)
    if np.any(values <= 0.0):
        raise ValueError("运动精度必须为正")
    return values.astype(float)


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


# 位置对状态的雅可比，形状 (3, 9)。x、y 列为 mm/mm，角度列为 mm/deg，与 state 的单位一致。
def _position_jacobian_deg(state, target_point: str) -> np.ndarray:
    jac = np.array(model.jacobian9(state, target_point), dtype=float, copy=True)
    jac[:, 2:] *= np.deg2rad(1.0)
    return jac


# 加权阻尼伪逆步长。输入位置雅可比 (3, 9)、位置误差 (3,) 和精度 (9,)。输出 δstate，单位与 state 相同。
def weighted_step(jac: np.ndarray, error: np.ndarray, accuracy: np.ndarray, damping: float) -> np.ndarray:
    """δstate = W^{-1} J_w^T (J_w J_w^T + λ I)^{-1} error，W = diag(accuracy)，J_w = J W^{-1}。"""
    scale = 1.0 / accuracy
    jac_w = jac * scale
    gram = jac_w @ jac_w.T
    lam = damping * np.trace(gram) / gram.shape[0]
    gram.flat[:: gram.shape[0] + 1] += lam
    solved = np.linalg.solve(gram, error)
    return scale * (jac_w.T @ solved)


# 辅助函数：限位边界上，丢掉朝限位外的分量。
def _block_limits(state: np.ndarray, step: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    blocked = step.copy()
    blocked[(state <= lower) & (blocked < 0.0)] = 0.0
    blocked[(state >= upper) & (blocked > 0.0)] = 0.0
    return blocked


# 逆运动学。输入世界系目标点和初值，用加权伪逆迭代到指定点。
# target_point 取 pL、pR、pM、o5。accuracy 缺省为 model.ACCURACY。damping 是相对阻尼。
# tol_mm 只判断位置误差。
def inverse(
    target_mm,
    state0=None,
    target_point: str = "pM",
    accuracy=None,
    damping: float = 1e-3,
    tol_mm: float = 0.5,
    max_iter: int = 80,
) -> dict[str, np.ndarray | float | int | bool | str]:
    """加权雅可比伪逆迭代。每步在满足位置修正的解中，让精度差的自由度少动。"""
    if target_point not in TASK_POINTS:
        raise ValueError(f"未知目标点 {target_point}")
    target = _as_target(target_mm)
    weight = _as_accuracy(accuracy)
    lower, upper = joint_bounds()
    state = np.zeros(9) if state0 is None else np.asarray(state0, dtype=float).reshape(9)
    state = _project(state, lower, upper)

    iterations = 0
    for iterations in range(1, max_iter + 1):
        position = model.forward9(state)[target_point]
        error = target - position
        norm = float(np.linalg.norm(error))
        if norm <= tol_mm:
            break
        jac = _position_jacobian_deg(state, target_point)
        step = weighted_step(jac, error, weight, damping)
        step = _block_limits(state, step, lower, upper)
        step = np.clip(step, -_MAX_STEP, _MAX_STEP)
        alpha = 1.0
        accepted = False
        for _ in range(12):
            trial = _project(state + alpha * step, lower, upper)
            trial_norm = float(np.linalg.norm(target - model.forward9(trial)[target_point]))
            if trial_norm < norm:
                state = trial
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            break
    else:
        position = model.forward9(state)[target_point]
        error = target - position
        norm = float(np.linalg.norm(error))

    position = model.forward9(state)[target_point]
    error = position - target
    norm = float(np.linalg.norm(error))
    return {
        "state": state,
        "position": position,
        "error": error,
        "norm_mm": norm,
        "success": bool(norm <= tol_mm),
        "iterations": int(iterations),
        "target_point": target_point,
    }


# 逆运动学，目标是左右两个触点。每步仍最小化精度加权步长，约束改成两个触点的位置修正。
def inverse_contacts(
    target_L,
    target_R,
    state0=None,
    accuracy=None,
    damping: float = 1e-3,
    tol_mm: float = 0.5,
    max_iter: int = 80,
) -> dict[str, np.ndarray | float | int | bool]:
    """加权伪逆跟踪线段两端。成功条件是每个触点的误差都不超过 tol_mm。"""
    goal = np.concatenate([_as_target(target_L), _as_target(target_R)])
    weight = _as_accuracy(accuracy)
    lower, upper = joint_bounds()
    state = np.zeros(9) if state0 is None else np.asarray(state0, dtype=float).reshape(9)
    state = _project(state, lower, upper)

    iterations = 0
    for iterations in range(1, max_iter + 1):
        pose = model.forward9(state)
        error = goal - np.concatenate([pose["pL"], pose["pR"]])
        if float(np.linalg.norm(error[:3])) <= tol_mm and float(np.linalg.norm(error[3:])) <= tol_mm:
            break
        jac = np.vstack([_position_jacobian_deg(state, "pL"), _position_jacobian_deg(state, "pR")])
        step = weighted_step(jac, error, weight, damping)
        step = _block_limits(state, step, lower, upper)
        scale = float(np.max(np.abs(step) / _MAX_STEP))
        if scale > 1.0:
            step = step / scale
        current = float(np.linalg.norm(error))
        alpha = 1.0
        accepted = False
        for _ in range(12):
            trial = _project(state + alpha * step, lower, upper)
            trial_pose = model.forward9(trial)
            trial_error = goal - np.concatenate([trial_pose["pL"], trial_pose["pR"]])
            if float(np.linalg.norm(trial_error)) < current:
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
    print("平移目标误差 / mm:", round(solved["norm_mm"], 4), "success:", solved["success"])
    print("解出的状态:", np.round(solved["state"], 2))

    rng = np.random.default_rng(1)
    sample = model.sample_state(1, rng=rng)[0]
    reached = model.forward9(sample)["pL"]
    guess = _project(sample + rng.normal(0.0, 8.0, size=9), *joint_bounds())
    back = inverse(reached, state0=guess, target_point="pL")
    print("回到采样位形误差 / mm:", round(back["norm_mm"], 4), "success:", back["success"])

    state = model.pack_state([40.0, -25.0, 20.0], [15.0, -20.0, 30.0, -25.0, 10.0, 5.0])
    jac = _position_jacobian_deg(state, "pM")
    error = np.array([3.0, -2.0, 1.0])
    step = weighted_step(jac, error, model.ACCURACY, damping=0.0)
    predicted = jac @ step
    print(f"伪逆核对: max|J δ - e| = {np.max(np.abs(predicted - error)):.3e}")


# 主函数
if __name__ == "__main__":
    _demo()
