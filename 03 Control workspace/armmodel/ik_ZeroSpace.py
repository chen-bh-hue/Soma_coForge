from __future__ import annotations

import numpy as np

import model

# 零空间逆运动学。状态与 model.forward9 相同：
# state = [x_mm, y_mm, yaw_deg, q1…q6_deg]。
# 实际状态看成 q + ε，E[ε]=0，各自由度独立，Σ_q = diag(σ²)，σ 用 model.ACCURACY。
# 双触点 x = [pL; pR] 的一阶传播是 Σ_x = J Σ_q J^T，J 为 6×9。
# 精度代价 H = tr(Σ_x) = Σ_i σ_i² ||j_i||²，等于 E[||ΔpL||² + ||ΔpR||²]。
# 迭代步长：
#   δstate = J† (x_d - x) - k (I - J† J) ∇H
# 第一项把两个触点送向目标，第二项在不扰动该任务的方向上降低 H。
# 精度差的自由度 σ 大，H 更惩罚末端对它的敏感度。关节碰到限位时不再向外走。
TASK_POINTS = ("pL", "pR")

# 中心差分步长。前两项 mm，后七项度。
_FD_STEP = np.array([1e-3, 1e-3, 1e-4, 1e-4, 1e-4, 1e-4, 1e-4, 1e-4, 1e-4])
# 单步上限，单位与 state 相同。
_MAX_STEP = np.array([40.0, 40.0, 20.0, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0])


# 辅助函数：一个触点整理成世界系 [x, y, z]，单位 mm。
def _as_target(target_mm) -> np.ndarray:
    target = np.asarray(target_mm, dtype=float).reshape(3)
    if not np.all(np.isfinite(target)):
        raise ValueError("目标点必须是有限的 [x, y, z]，单位 mm")
    return target


# 辅助函数：运动精度 σ 整理成长度 9。缺省用 model.ACCURACY。单位：前两项 mm，后七项度。
def _as_sigma(accuracy) -> np.ndarray:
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


# 双触点位置，长度 6：[pL; pR]，单位 mm。
def contact_position(state) -> np.ndarray:
    pose = model.forward9(state)
    return np.concatenate([pose["pL"], pose["pR"]])


# 双触点雅可比，形状 (6, 9)。x、y 列为 mm/mm，角度列为 mm/deg。
def contact_jacobian(state) -> np.ndarray:
    """J = ∂[pL; pR] / ∂state。角度列已从 mm/rad 换成 mm/deg。"""
    left = np.array(model.jacobian9(state, "pL"), dtype=float, copy=True)
    right = np.array(model.jacobian9(state, "pR"), dtype=float, copy=True)
    left[:, 2:] *= np.deg2rad(1.0)
    right[:, 2:] *= np.deg2rad(1.0)
    return np.vstack([left, right])


# 末端精度代价 H = tr(J Σ_q J^T) = Σ_i σ_i² ||j_i||²，单位 mm²。
def precision_cost(state, accuracy=None) -> float:
    """双触点期望平方定位误差的一阶近似。"""
    sigma = _as_sigma(accuracy)
    jac = contact_jacobian(state)
    column = np.sum(jac * jac, axis=0)
    return float(np.dot(sigma ** 2, column))


# H 对状态的梯度，长度 9。用中心差分，因为模型没有给出 ∂J/∂q。
def precision_gradient(state, accuracy=None) -> np.ndarray:
    sigma = _as_sigma(accuracy)
    current = np.asarray(state, dtype=float).reshape(9)
    gradient = np.zeros(9)
    for index in range(9):
        plus = current.copy()
        minus = current.copy()
        plus[index] += _FD_STEP[index]
        minus[index] -= _FD_STEP[index]
        gradient[index] = (precision_cost(plus, sigma) - precision_cost(minus, sigma)) / (2.0 * _FD_STEP[index])
    return gradient


# 阻尼伪逆 J† = J^T (J J^T + λ I)^{-1}。λ 取 gram 对角线均值的 damping 倍。
def _damped_pinv(jac: np.ndarray, damping: float) -> np.ndarray:
    gram = jac @ jac.T
    lam = damping * np.trace(gram) / gram.shape[0]
    gram.flat[:: gram.shape[0] + 1] += lam
    return jac.T @ np.linalg.solve(gram, np.eye(gram.shape[0]))


# 辅助函数：限位边界上，丢掉朝限位外的分量。
def _block_limits(state: np.ndarray, step: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    blocked = step.copy()
    blocked[(state <= lower) & (blocked < 0.0)] = 0.0
    blocked[(state >= upper) & (blocked > 0.0)] = 0.0
    return blocked


# 逆运动学。target_L、target_R 是左右触点的世界系目标，单位 mm。
# k 是零空间下降步长的增益。damping 是伪逆的相对阻尼。
def inverse(
    target_L,
    target_R,
    state0=None,
    accuracy=None,
    k: float = 5.0,
    damping: float = 1e-4,
    tol_mm: float = 0.5,
    max_iter: int = 60,
) -> dict[str, np.ndarray | float | int | bool]:
    """主任务跟踪双触点，零空间最小化精度代价 H。"""
    target = np.concatenate([_as_target(target_L), _as_target(target_R)])
    sigma = _as_sigma(accuracy)
    lower, upper = joint_bounds()
    state = np.zeros(9) if state0 is None else np.asarray(state0, dtype=float).reshape(9)
    state = _project(state, lower, upper)

    iterations = 0
    for iterations in range(1, max_iter + 1):
        current = contact_position(state)
        error = target - current
        task_norm = float(np.linalg.norm(error))
        jac = contact_jacobian(state)
        pinv = _damped_pinv(jac, damping)
        task_step = pinv @ error
        if k != 0.0:
            gradient = precision_gradient(state, sigma)
            projector = np.eye(9) - pinv @ jac
            null_step = projector @ gradient
            step = task_step - k * null_step
        else:
            step = task_step
        step = _block_limits(state, step, lower, upper)
        step = np.clip(step, -_MAX_STEP, _MAX_STEP)
        if task_norm <= tol_mm and float(np.linalg.norm(step)) < 1e-4:
            break
        alpha = 1.0
        accepted = False
        cost_now = precision_cost(state, sigma) if task_norm <= tol_mm else None
        for _ in range(12):
            trial = _project(state + alpha * step, lower, upper)
            trial_norm = float(np.linalg.norm(target - contact_position(trial)))
            if task_norm > tol_mm and trial_norm < task_norm:
                state = trial
                accepted = True
                break
            if task_norm <= tol_mm and trial_norm <= tol_mm:
                if precision_cost(trial, sigma) < cost_now:
                    state = trial
                    accepted = True
                    break
            alpha *= 0.5
        if not accepted:
            break

    position = contact_position(state)
    error = position - target
    norm = float(np.linalg.norm(error))
    return {
        "state": state,
        "pL": position[:3],
        "pR": position[3:],
        "error": error,
        "norm_mm": norm,
        "precision_cost": precision_cost(state, sigma),
        "success": bool(np.linalg.norm(error[:3]) <= tol_mm and np.linalg.norm(error[3:]) <= tol_mm),
        "iterations": int(iterations),
    }


# 演示函数
def _demo() -> None:
    rng = np.random.default_rng(2)
    sample = model.sample_state(1, rng=rng)[0]
    pose = model.forward9(sample)
    jac = contact_jacobian(sample)
    sigma = model.ACCURACY
    by_trace = float(np.trace(jac @ np.diag(sigma ** 2) @ jac.T))
    by_columns = precision_cost(sample, sigma)
    print(f"H 核对: |tr(J Σ J^T) - Σ σ²||j||²| = {abs(by_trace - by_columns):.3e}")

    pinv = _damped_pinv(jac, damping=0.0)
    projector = np.eye(9) - pinv @ jac
    leaked = jac @ (projector @ np.ones(9))
    print(f"零空间核对: max|J (I-J†J) v| = {np.max(np.abs(leaked)):.3e}")

    guess = _project(sample + rng.normal(0.0, 6.0, size=9), *joint_bounds())
    solved = inverse(pose["pL"], pose["pR"], state0=guess, k=0.0)
    print(
        "跟踪双触点误差 / mm:",
        round(solved["norm_mm"], 4),
        "success:",
        solved["success"],
        "H:",
        round(solved["precision_cost"], 4),
    )
    refined = inverse(pose["pL"], pose["pR"], state0=solved["state"], max_iter=40)
    print(
        "零空间优化后 H:",
        round(refined["precision_cost"], 4),
        "误差 / mm:",
        round(refined["norm_mm"], 4),
        "success:",
        refined["success"],
    )


# 主函数
if __name__ == "__main__":
    _demo()
