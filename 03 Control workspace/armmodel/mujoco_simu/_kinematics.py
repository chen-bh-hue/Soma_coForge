from __future__ import annotations
import numpy as np
#世界坐标系是右手系，零点在车子底盘四处螺丝孔中心。从车顶端向下看，x向车右，y向车前，z向车顶。

'---------------------------------六轴机械臂相关---------------------------------------'
# 机械臂基座坐标系下 q1 关节原点 / mm。
Q1_POSITION = np.array([0.0, 0.0, 48.5])
# 机械臂基座坐标系下与底盘固定的四个螺丝孔位置
LF_hole_arm = np.array([-60.0, 47.5, 5.0])
RF_hole_arm = np.array([60.0, 47.5, 5.0])
LB_hole_arm = np.array([-60.0, -217.5, 5.0])#115+102.5=217.5
RB_hole_arm = np.array([60.0, -217.5, 5.0])#115+102.5=217.5 140+125
# 连杆长度 / mm。
D1 = 54.048012164686  # joint2：link1 → link2
A2 = 134.416446394797  # joint3：link2 → link3
A3 = 134.444631186569  # joint4：link3 → link4
A4 = 54.4833339503674  # servo_joint2：link4 → joint5；joint5 原点的 z 为 0
FINGER_Z0 = 62.4968  # 32.4968（joint5到舵机6） + 30.0（夹爪头长度）
FINGER_R = 30.0  # 指尖半径（细连杆长度）

# 舵机行程 / °。joint1–joint5 的 URDF 限位是 ±2.09 rad，夹爪 r_joint 是 ±1.57 rad。
_ARM_LIMIT_DEG = float(np.rad2deg(2.09))
_GRIP_LIMIT_DEG = float(np.rad2deg(1.57))
DEFAULT_LIMITS_DEG = np.array(
    [
        [-_ARM_LIMIT_DEG, _ARM_LIMIT_DEG],  # q1，joint1，绕基座 z
        [-_ARM_LIMIT_DEG, _ARM_LIMIT_DEG],  # q2，joint2
        [-_ARM_LIMIT_DEG, _ARM_LIMIT_DEG],  # q3，joint3
        [-_ARM_LIMIT_DEG, _ARM_LIMIT_DEG],  # q4，joint4
        [-_ARM_LIMIT_DEG, _ARM_LIMIT_DEG],  # q5，joint5
        [-5, _GRIP_LIMIT_DEG],  # q6，r_joint；l_joint 按 -1 倍跟随
    ],
    dtype=float,
)

JOINT_NAMES = ("q1", "q2", "q3", "q4", "q5", "q6")

# 辅助函数：q1-q6关节角q_deg批量转换成弧度制
def _as_q(q_deg) -> np.ndarray:
    q = np.asarray(q_deg, dtype=float).reshape(6)
    return q

# 正向运动学齐次变换矩阵获取函数
# 输入q1-q6关节角q_deg，输出分步变换矩阵T01/T12/T23/T34/T45、坐标系5下的左右触点齐次坐标p5L/p5R
def transforms(q_deg) -> dict[str, np.ndarray]:
    """返回与原脚本相同的 T01…T45，以及坐标系 5 下的左右触点齐次坐标。

    输入为角度（度）。三角函数使用弧度，否则度制舵机角会把连杆算到错误方向。
    """
    q1, q2, q3, q4, q5, q6 = np.deg2rad(_as_q(q_deg))
    c1, s1 = np.cos(q1), np.sin(q1)
    c2, s2 = np.cos(q2), np.sin(q2)
    c3, s3 = np.cos(q3), np.sin(q3)
    c4, s4 = np.cos(q4), np.sin(q4)
    c5, s5 = np.cos(q5), np.sin(q5)
    c6, s6 = np.cos(q6), np.sin(q6)

    T01 = np.array(
        [
            [c1, -s1, 0.0, 0.0],
            [s1, c1, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    # 机械臂安装时绕 z 转了 +90°，URDF 的局部轴 0 -1 0 落到车体 +X。
    # q2、q3、q4 绕这条轴。正角与舵机同号，把下一连杆从 +Z 转向 −Y（车尾）。
    T12 = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, c2, -s2, 0.0],
            [0.0, s2, c2, D1],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    T23 = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, c3, -s3, 0.0],
            [0.0, s3, c3, A2],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    T34 = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, c4, -s4, 0.0],
            [0.0, s4, c4, A3],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    T45 = np.array(
        [
            [c5, -s5, 0.0, 0.0],
            [s5, c5, 0.0, 0.0],
            [0.0, 0.0, 1.0, A4],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    p5L = np.array([0.0, -FINGER_R * c6, FINGER_Z0 + FINGER_R * s6, 1.0])
    p5R = np.array([0.0, FINGER_R * c6, FINGER_Z0 + FINGER_R * s6, 1.0])
    return {"T01": T01, "T12": T12, "T23": T23, "T34": T34, "T45": T45, "p5L": p5L, "p5R": p5R}

# 正向运动学函数
# 输入 q1–q6（度）。位置在 q1 坐标系：原点在 q1，轴向与机械臂基座平行。世界系位置见 forward_world。
def forward(q_deg) -> dict[str, np.ndarray]:
    """q1 坐标系下的正运动学。

    返回腕部原点 o5、左右触点 pL / pR、抓取中心 pM（左右触点中点），单位 mm。
    pM 落在关节 5 的轴线上，因此不受 q5 影响。
    """
    pack = transforms(q_deg)
    T = np.eye(4)
    origins = [np.zeros(3)]
    for key in ("T01", "T12", "T23", "T34", "T45"):
        T = T @ pack[key]
        origins.append(T[:3, 3].copy())
    pL = (T @ pack["p5L"])[:3]
    pR = (T @ pack["p5R"])[:3]
    pM = 0.5 * (pL + pR)
    return {
        "T05": T,
        "origins": origins,  # 0, 帧1, 帧2, 帧3, 帧4, 帧5。帧1 原点与基座重合。
        "o5": T[:3, 3].copy(),
        "pL": pL,
        "pR": pR,
        "pM": pM,
        "R5": T[:3, :3].copy(),
    }

# 详细分关节信息。位置和轴线都在 q1 坐标系。世界系位置见 forward_world。
def fk_detail(q_deg) -> dict:
    """几何量：各关节轴线、连杆节点、触点。用于雅可比和骨架图。"""
    q1, q2, q3, q4, q5, q6 = np.deg2rad(_as_q(q_deg))

    def rz(a: float) -> np.ndarray:
        c, s = np.cos(a), np.sin(a)
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])

    def r_x(a: float) -> np.ndarray:
        c, s = np.cos(a), np.sin(a)
        return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])

    R1 = rz(q1)  # 帧 1 相对 q1 系的 3×3 姿态：q1 绕基座 z 转动
    o0 = np.zeros(3)  # 基座原点，也是 q1 转轴上的一点
    o2 = R1 @ np.array([0.0, 0.0, D1])  # 帧 2 原点，即 q2 的位置：沿帧 1 的 z 平移 D1
    R2 = R1 @ r_x(q2)  # 帧 2 姿态：在 R1 之后再绕 +X 转 q2
    o3 = o2 + R2 @ np.array([0.0, 0.0, A2])  # 帧 3 原点，即 q3 的位置：从 o2 沿帧 2 的 z 走 A2
    R3 = R2 @ r_x(q3)  # 帧 3 姿态：在 R2 之后再绕 +X 转 q3
    o4 = o3 + R3 @ np.array([0.0, 0.0, A3])  # 帧 4 原点，即 q4 的位置：从 o3 沿帧 3 的 z 走 A3
    R4 = R3 @ r_x(q4)  # 帧 4 姿态：在 R3 之后再绕 +X 转 q4
    o5 = o4 + R4 @ np.array([0.0, 0.0, A4])  # 帧 5 原点，即腕点和 q5 的位置：从 o4 沿帧 4 的 z 走 A4
    R5 = R4 @ rz(q5)  # 帧 5 姿态：在 R4 之后再绕 z 转 q5

    local_z = FINGER_Z0 + FINGER_R * np.sin(q6)
    local_y = FINGER_R * np.cos(q6)
    c = o5 + R5 @ np.array([0.0, 0.0, FINGER_Z0]) #抓取手指等效转轴中心位置
    pL = o5 + R5 @ np.array([0.0, -local_y, local_z])
    pR = o5 + R5 @ np.array([0.0, local_y, local_z])
    pM = o5 + R5 @ np.array([0.0, 0.0, local_z]) #抓取线段中点位置/抓取中心位置

    # 轴线方向（q1 系）和轴上一点。T12 = Trans(z,D1) @ Rx(q2)，所以 q2 的轴过帧 2 原点。
    pos_x = np.array([1.0, 0.0, 0.0])
    axes = {
        "q1": (np.array([0.0, 0.0, 1.0]), o0),
        "q2": (R1 @ pos_x, o2),
        "q3": (R2 @ pos_x, o3),
        "q4": (R3 @ pos_x, o4),
        "q5": (R4 @ np.array([0.0, 0.0, 1.0]), o5),
    }
    return {
        "o0": o0, #基座、q1位置
        "o2": o2, #q2位置
        "o3": o3, #q3位置
        "o4": o4, #q4位置
        "o5": o5, #q5位置
        "c": c, #抓取转轴中心位置
        "pL": pL, #左触点位置
        "pR": pR, #右触点位置
        "pM": pM, #抓取线段中心位置
        "R5": R5, #q5位置的旋转矩阵
        "x5": R5 @ np.array([1.0, 0.0, 0.0]), #q5位置的x轴方向
        "z5": R5 @ np.array([0.0, 0.0, 1.0]), #q5位置的z轴方向
        "axes": axes, #关节轴线方向和轴上一点
        "q6": q6, #q6关节角
        "chain": np.vstack([o0, o2, o3, o4, o5, c]), #连杆折线
    }

# 辅助函数：绕z轴旋转a角度，输出旋转矩阵
def _rot_z(a: np.ndarray) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    r = np.zeros(np.shape(a) + (3, 3))
    r[..., 0, 0] = c
    r[..., 0, 1] = -s
    r[..., 1, 0] = s
    r[..., 1, 1] = c
    r[..., 2, 2] = 1.0
    return r

# 辅助函数：绕 +X 旋转 a 角度，输出旋转矩阵。q2、q3、q4 用这条轴。
def _rot_x(a: np.ndarray) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    r = np.zeros(np.shape(a) + (3, 3))
    r[..., 0, 0] = 1.0
    r[..., 1, 1] = c
    r[..., 1, 2] = -s
    r[..., 2, 1] = s
    r[..., 2, 2] = c
    return r

# 辅助函数：批量几何链，用于批量计算正向运动学
# 输入q1-q6关节角q_deg，输出R1/R2/R3/R4/R5、o2/o3/o4/o5、c/pL/pR/pM、q6、ez
def _chain_batch(q_deg: np.ndarray) -> dict[str, np.ndarray]:
    """批量几何链。各数组第一维是样本。"""
    q = np.deg2rad(np.atleast_2d(np.asarray(q_deg, dtype=float)))
    q1, q2, q3, q4, q5, q6 = (q[:, i] for i in range(6))
    ez = np.array([0.0, 0.0, 1.0])

    def shift(origin: np.ndarray | float, rot: np.ndarray, length: float) -> np.ndarray:
        # 批量计算平移
        return origin + np.einsum("nij,j->ni", rot, np.array([0.0, 0.0, length]))

    R1 = _rot_z(q1)
    o2 = shift(0.0, R1, D1)
    R2 = R1 @ _rot_x(q2)
    o3 = shift(o2, R2, A2)
    R3 = R2 @ _rot_x(q3)
    o4 = shift(o3, R3, A3)
    R4 = R3 @ _rot_x(q4)
    o5 = shift(o4, R4, A4)
    R5 = R4 @ _rot_z(q5)

    local_z = FINGER_Z0 + FINGER_R * np.sin(q6)
    local_y = FINGER_R * np.cos(q6)
    zeros = np.zeros_like(q6)

    def place(y: np.ndarray, z: np.ndarray) -> np.ndarray:
        local = np.stack([zeros, y, z], axis=1)
        return o5 + np.einsum("nij,nj->ni", R5, local)

    return {
        "R1": R1,
        "R2": R2,
        "R3": R3,
        "R4": R4,
        "R5": R5,
        "o2": o2,
        "o3": o3,
        "o4": o4,
        "o5": o5,
        "c": place(zeros, np.full_like(q6, FINGER_Z0)),
        "pL": place(-local_y, local_z),
        "pR": place(local_y, local_z),
        "pM": place(zeros, local_z),
        "q6": q6,
        "ez": ez,
    }

# 批量正运动学。q_deg 形状 (N, 6)，返回 o5/pL/pR/pM，形状 (N, 3)
def forward_batch(q_deg: np.ndarray) -> dict[str, np.ndarray]:
    """批量正运动学。q_deg 形状 (N, 6)，返回 o5/pL/pR/pM，形状 (N, 3)。"""
    chain = _chain_batch(q_deg)
    return {key: chain[key] for key in ("o5", "pL", "pR", "pM")}

# 批量位置雅可比，形状 (N(第几个样本), 3(xyz), 6(q1-q6))，表示第i个样本的第j个关节角对第k个目标点的雅可比，单位 mm/rad。
def position_jacobian_batch(q_deg, target: str = "pL") -> np.ndarray:
    """批量位置雅可比，形状 (N, 3, 6)，单位 mm/rad。"""
    if target not in ("pL", "pR", "pM", "o5"):
        raise ValueError(f"未知目标点 {target}")
    chain = _chain_batch(q_deg)
    point = chain[target]
    jac = np.zeros((point.shape[0], 3, 6))
    axis_z = np.tile(chain["ez"], (point.shape[0], 1))
    jac[:, :, 0] = np.cross(axis_z, point)
    pos_x = np.array([1.0, 0.0, 0.0])
    jac[:, :, 1] = np.cross(chain["R1"] @ pos_x, point - chain["o2"])
    jac[:, :, 2] = np.cross(chain["R2"] @ pos_x, point - chain["o3"])
    jac[:, :, 3] = np.cross(chain["R3"] @ pos_x, point - chain["o4"])
    jac[:, :, 4] = np.cross(chain["R4"][:, :, 2], point - chain["o5"])
    if target == "pL":
        jac[:, :, 5] = np.cross(-chain["R5"][:, :, 0], point - chain["c"])
    elif target == "pR":
        jac[:, :, 5] = np.cross(chain["R5"][:, :, 0], point - chain["c"])
    elif target == "pM":
        jac[:, :, 5] = chain["R5"][:, :, 2] * (FINGER_R * np.cos(chain["q6"]))[:, None]
    return jac

# 位置雅可比，形状 (3, 6)，单位 mm/rad。
def position_jacobian(q_deg, target: str = "pL") -> np.ndarray:
    """触点或腕部位置对关节角的雅可比，形状 (3, 6)，单位 mm/rad。

    target 取 "pL"、"pR"、"pM"、"o5"。
    转动关节列是 ω × (p − o)。q6 只让两个触点绕过指心、平行于 x5 的轴相向转动。
    """
    if target not in ("pL", "pR", "pM", "o5"):
        raise ValueError(f"未知目标点 {target}")
    detail = fk_detail(q_deg)
    point = detail[target]
    jac = np.zeros((3, 6))
    for col, name in enumerate(("q1", "q2", "q3", "q4", "q5")):
        axis, origin = detail["axes"][name]
        jac[:, col] = np.cross(axis, point - origin)
    if target == "pL":
        jac[:, 5] = np.cross(-detail["x5"], point - detail["c"])
    elif target == "pR":
        jac[:, 5] = np.cross(detail["x5"], point - detail["c"])
    elif target == "pM":
        jac[:, 5] = detail["z5"] * (FINGER_R * np.cos(detail["q6"]))
    return jac

# 中心差分雅可比，用来核对解析式。单位同样是 mm/rad。
def jacobian_numeric(q_deg, target: str = "pL", h_deg: float = 1e-4) -> np.ndarray:
    """中心差分雅可比，用来核对解析式。单位同样是 mm/rad。"""
    q = _as_q(q_deg)
    jac = np.zeros((3, 6))
    h_rad = np.deg2rad(h_deg)
    for i in range(6):
        qp = q.copy()
        qm = q.copy()
        qp[i] += h_deg
        qm[i] -= h_deg
        jac[:, i] = (fk_detail(qp)[target] - fk_detail(qm)[target]) / (2.0 * h_rad)
    return jac

# 根据雅可比矩阵计算从大到小的奇异值，单位 mm/rad。
def singular_values(jac: np.ndarray) -> np.ndarray:
    """从大到小的奇异值，单位 mm/rad。"""
    return np.linalg.svd(jac, compute_uv=False)

# 根据雅可比矩阵和关节角误差标准差计算独立关节角误差传到末端位置的一阶统计。
def error_metrics(jac: np.ndarray, sigma_deg: float | np.ndarray) -> dict[str, np.ndarray | float]:
    """独立关节角误差传到末端位置的一阶统计。

    sigma_deg 是每个关节的标准差（度），标量表示六个关节相同。
    位置协方差 Σ = J diag(σ_rad^2) J^T。
    """
    sigma = np.broadcast_to(np.asarray(sigma_deg, dtype=float), (6,)).astype(float)
    sigma_rad = np.deg2rad(sigma)
    weighted = jac * sigma_rad  # 列缩放
    cov = weighted @ weighted.T
    eigval, eigvec = np.linalg.eigh(cov)
    order = np.argsort(eigval)[::-1]
    eigval = np.clip(eigval[order], 0.0, None)
    eigvec = eigvec[:, order]
    sv = singular_values(jac)
    column_mm = np.linalg.norm(jac, axis=0) * np.deg2rad(1.0)  # 每度
    contribution = (np.linalg.norm(jac, axis=0) * sigma_rad) ** 2
    share = contribution / contribution.sum() if contribution.sum() > 0 else contribution
    return {
        "sigma_deg": sigma,
        "cov": cov,
        "std_axes": np.sqrt(eigval),  # 1σ 主轴半径，mm
        "axes": eigvec,
        "rms_mm": float(np.sqrt(np.trace(cov))),
        "singular_values": sv,
        "sigma_min": float(sv[-1]),
        "sigma_max": float(sv[0]),
        "condition": float(sv[0] / sv[-1]) if sv[-1] > 1e-9 else np.inf,
        "manipulability": float(np.prod(sv)),
        "mm_per_deg": column_mm,
        "variance_share": share,
    }

# 随机生成n个关节角，范围在limits_deg之间。
def sample_joints(n: int, limits_deg: np.ndarray | None = None, rng: np.random.Generator | None = None) -> np.ndarray:
    limits = DEFAULT_LIMITS_DEG if limits_deg is None else np.asarray(limits_deg, dtype=float)
    rng = np.random.default_rng() if rng is None else rng
    u = rng.random((n, 6))
    return limits[:, 0] + u * (limits[:, 1] - limits[:, 0])

# 绘制连杆折线、左指、右指，用于绘图。
def skeleton(q_deg) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """返回连杆折线、左指、右指，用于绘图。"""
    detail = fk_detail(q_deg)
    left = np.vstack([detail["c"], detail["pL"]])
    right = np.vstack([detail["c"], detail["pR"]])
    return detail["chain"], left, right

'---------------------------------麦轮底盘相关---------------------------------------'
# 底盘是平面刚体，自由度 3：x、y（mm）和航向 yaw（度，绕世界 z，右手，0 为车头朝世界 +y）。
WHEEL_RADIUS = 96.0  # 轮子直径 / 上下接地点间距离，mm。数值是直径。
ROLLER_NUM = 9  # 轮上辊子数量
# 辊子与轮轴成 45°，X 型布置。俯视轮顶：左前、右后为 \，右前、左后为 /。顺序 LF、RF、LB、RB。
ROLLER_SIGN = np.array([-1.0, 1.0, 1.0, -1.0])

# 底盘四个螺丝孔。位姿为 0 时也就是世界坐标。
LF_hole_base = np.array([-60.0, 132.5, 0.0])  # 孔距 x = 120
RF_hole_base = np.array([60.0, 132.5, 0.0])
LB_hole_base = np.array([-60.0, -132.5, 0.0])  # 孔距 y = 265
RB_hole_base = np.array([60.0, -132.5, 0.0])
_BASE_HOLES = np.vstack([LF_hole_base, RF_hole_base, LB_hole_base, RB_hole_base])

# 四轮接地点。轮距、轴距由这四个点得到。
F_Y = 110.5  # 132.5 - 22.0
B_Y = -87.5  # -132.5 + 45.0
L_X = -107.5  # -60 - (25 + 70) / 2
R_X = 107.5  # 60 + (25 + 70) / 2
LF = np.array([L_X, F_Y, 0.0])
RF = np.array([R_X, F_Y, 0.0])
LB = np.array([L_X, B_Y, 0.0])
RB = np.array([R_X, B_Y, 0.0])
_WHEEL_CONTACTS = np.vstack([LF, RF, LB, RB])

# 四轮轴线在世界坐标系中的Z轴位置， mm。底盘不俯仰，所以位姿变化后世界系的 z 仍是这个值。
WHEEL_AXIS_Z = -37.0
_WHEEL_AXES = _WHEEL_CONTACTS.copy()
_WHEEL_AXES[:, 2] = WHEEL_AXIS_Z

#轮宽度，mm
WHEEL_WIDTH = 45.0

# 四个孔一一对应，坐标轴平行，只差同一个平移：底盘孔 = 基座孔 + ARM_BASE_IN_CHASSIS。
_ARM_HOLES = np.vstack([LF_hole_arm, RF_hole_arm, LB_hole_arm, RB_hole_arm])
_HOLE_SHIFT = _BASE_HOLES - _ARM_HOLES
ARM_BASE_IN_CHASSIS = _HOLE_SHIFT[0].copy()
if not np.allclose(_HOLE_SHIFT, ARM_BASE_IN_CHASSIS):
    raise ValueError("机械臂基座孔与底盘孔不能用同一个平移对齐")
Q1_IN_CHASSIS = ARM_BASE_IN_CHASSIS + Q1_POSITION

BASE_NAMES = ("x", "y", "yaw")

# 辅助函数：底盘位姿 base 整理成 (x_mm, y_mm, yaw_deg)。缺省为 (0, 0, 0)。
def _as_base(base) -> np.ndarray:
    if base is None:
        return np.zeros(3)
    return np.asarray(base, dtype=float).reshape(3)

# 底盘航向旋转矩阵。输入航向 yaw_deg（度），输出绕 z 轴的 3×3 矩阵。
def chassis_rotation(yaw_deg: float) -> np.ndarray:
    """底盘航向：绕 z 的 3×3 矩阵。yaw 为度。"""
    return _rot_z(np.deg2rad(float(yaw_deg)))

# 辅助函数：把底盘系中、或与底盘同姿态的点变到世界系。
# 输入点 points（形状 (3,) 或 (N, 3)）、底盘位姿 base、可选原点 origin（该坐标系原点在底盘系中的位置）。输出世界系坐标，单位 mm。
def _to_world(points: np.ndarray, base, origin: np.ndarray | None = None) -> np.ndarray:
    """把与底盘同姿态的点变到世界系。origin 是该坐标系原点在底盘系中的位置。"""
    b = _as_base(base)
    rot = chassis_rotation(b[2])
    pts = np.asarray(points, dtype=float)
    single = pts.ndim == 1
    pts = np.atleast_2d(pts)
    if origin is not None:
        pts = pts + origin
    out = pts @ rot.T
    out[:, 0] += b[0]
    out[:, 1] += b[1]
    return out[0] if single else out

# 世界系正运动学。
# 输入关节角 q_deg（度）和底盘位姿 base=(x_mm, y_mm, yaw_deg)。输出世界系下的连杆原点、o5、左右触点 pL/pR、抓取中心 pM、腕部姿态 R5、四个螺丝孔和四个轮心，单位 mm。
def forward_world(q_deg, base=None) -> dict[str, np.ndarray]:
    """世界系正运动学。base 缺省为 (0, 0, 0)，即底盘坐标系与世界重合。"""
    local = forward(q_deg)
    b = _as_base(base)
    rot = chassis_rotation(b[2])

    def arm(p: np.ndarray) -> np.ndarray:
        return _to_world(p, b, Q1_IN_CHASSIS)

    return {
        "base": b.copy(),
        "origins": arm(np.vstack(local["origins"])),
        "o5": arm(local["o5"]),
        "pL": arm(local["pL"]),
        "pR": arm(local["pR"]),
        "pM": arm(local["pM"]),
        "R5": rot @ local["R5"],
        "holes": _to_world(_BASE_HOLES, b),
        "wheels": _to_world(_WHEEL_AXES, b),
    }

# 世界系位置雅可比，形状 (3, 9)，列顺序为 x、y、yaw、q1…q6。
# 输入关节角 q_deg（度）、底盘位姿 base、目标点 target（pL、pR、pM、o5）。x、y 列单位 mm/mm，yaw 和六个关节列单位 mm/rad。
def position_jacobian_world(q_deg, base=None, target: str = "pL") -> np.ndarray:
    """世界系位置雅可比，形状 (3, 9)，列顺序为 x、y、yaw、q1…q6。

    x、y 列的单位是 mm/mm，yaw 和六个关节列是 mm/rad。
    底盘平移列是世界系的 x、y 单位向量；航向列是 ez × (p − 底盘原点)。
    关节列是 q1 系雅可比左乘底盘航向。
    """
    if target not in ("pL", "pR", "pM", "o5"):
        raise ValueError(f"未知目标点 {target}")
    b = _as_base(base)
    rot = chassis_rotation(b[2])
    jac = np.zeros((3, 9))
    jac[:, 0] = (1.0, 0.0, 0.0)
    jac[:, 1] = (0.0, 1.0, 0.0)
    point = forward_world(q_deg, b)[target]
    lever = point - np.array([b[0], b[1], 0.0])
    jac[:, 2] = np.cross(np.array([0.0, 0.0, 1.0]), lever)
    jac[:, 3:] = rot @ position_jacobian(q_deg, target)
    return jac

# 中心差分世界系雅可比，用来核对 position_jacobian_world。
# 输入与 position_jacobian_world 相同。x、y 按毫米差分，yaw 和关节角按度差分后再换成弧度。
def jacobian_world_numeric(q_deg, base=None, target: str = "pL", h_mm: float = 1e-3, h_deg: float = 1e-4) -> np.ndarray:
    """中心差分核对 position_jacobian_world。x、y 用 mm，角度用度再换成 rad。"""
    b = _as_base(base)
    q = _as_q(q_deg)
    jac = np.zeros((3, 9))

    def at(bb, qq) -> np.ndarray:
        return forward_world(qq, bb)[target]

    for i in (0, 1):
        bp, bm = b.copy(), b.copy()
        bp[i] += h_mm
        bm[i] -= h_mm
        jac[:, i] = (at(bp, q) - at(bm, q)) / (2.0 * h_mm)
    bp, bm = b.copy(), b.copy()
    bp[2] += h_deg
    bm[2] -= h_deg
    jac[:, 2] = (at(bp, q) - at(bm, q)) / (2.0 * np.deg2rad(h_deg))
    h_rad = np.deg2rad(h_deg)
    for i in range(6):
        qp, qm = q.copy(), q.copy()
        qp[i] += h_deg
        qm[i] -= h_deg
        jac[:, 3 + i] = (at(b, qp) - at(b, qm)) / (2.0 * h_rad)
    return jac


'---------------------------------底盘-机械臂联合相关---------------------------------------'
# 整车看成 9 个自由度：state = [x_mm, y_mm, yaw_deg, q1…q6_deg]。
DOF_NAMES = BASE_NAMES + JOINT_NAMES
# 底盘没有机械限位。下面的范围只用于随机采样。
DEFAULT_BASE_RANGE = np.array(
    [
        [-600.0, 600.0],  # x / mm
        [-600.0, 600.0],  # y / mm
        [-180.0, 180.0],  # yaw / °
    ],
    dtype=float,
)

# 分自由度运动精度，也是姿态项权重。前两项每毫米，后七项每度。精度差的自由度权重大，求解时少动。
ACCURACY = np.array([0.3, 0.3, 0.7, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05], dtype=float)

# 辅助函数：9 维状态拆成底盘位姿 (x_mm, y_mm, yaw_deg) 和六个关节角（度）。
def split_state(state) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(state, dtype=float).reshape(9)
    return values[:3].copy(), values[3:].copy()


# 辅助函数：底盘位姿和六个关节角合成 9 维状态。
def pack_state(base, q_deg) -> np.ndarray:
    return np.concatenate([_as_base(base), _as_q(q_deg)])


# 9 自由度正运动学。
# 输入 state（长度 9）。输出与 forward_world 相同，位置在世界系，单位 mm。
def forward9(state) -> dict[str, np.ndarray]:
    """整车正运动学。state = [x_mm, y_mm, yaw_deg, q1…q6_deg]。"""
    base, q_deg = split_state(state)
    pose = forward_world(q_deg, base)
    pose["state"] = pack_state(base, q_deg)
    return pose


# 9 自由度位置雅可比，形状 (3, 9)，列顺序与 DOF_NAMES 相同。
# 输入 state 和目标点 target（pL、pR、pM、o5）。x、y 列单位 mm/mm，yaw 和 q1…q6 列单位 mm/rad。
def jacobian9(state, target: str = "pL") -> np.ndarray:
    """整车位置雅可比，与 position_jacobian_world 相同。"""
    base, q_deg = split_state(state)
    return position_jacobian_world(q_deg, base, target)


# 中心差分 9 自由度雅可比，用来核对 jacobian9。单位与 jacobian9 相同。
def jacobian9_numeric(state, target: str = "pL", h_mm: float = 1e-3, h_deg: float = 1e-4) -> np.ndarray:
    """中心差分核对 jacobian9。"""
    base, q_deg = split_state(state)
    return jacobian_world_numeric(q_deg, base, target, h_mm=h_mm, h_deg=h_deg)


# 辅助函数：把雅可比的角度列从 mm/rad 换成 mm/deg，平移列仍是 mm/mm。
def _per_unit_jacobian(jac: np.ndarray) -> np.ndarray:
    out = np.array(jac, dtype=float, copy=True)
    out[..., 2:] *= np.deg2rad(1.0)
    return out

# 辅助函数：误差标准差整理成长度 9。前两项是 x、y（mm），后七项是 yaw 和 q1…q6（度）。
def _as_sigma9(sigma) -> np.ndarray:
    values = np.asarray(sigma, dtype=float)
    if values.ndim == 0:
        number = float(values)
        return np.full(9, number)
    flat = values.reshape(-1)
    if flat.size == 2:
        return np.concatenate([np.full(2, flat[0]), np.full(7, flat[1])])
    if flat.size != 9:
        raise ValueError("sigma 应为标量、[平移mm, 角度deg]，或长度 9 的数组")
    return flat.astype(float)

# 9 自由度误差传播。由雅可比和各自由度标准差得到末端位置的一阶统计。
# sigma 前两项是 x、y 的标准差（mm），后七项是 yaw 和 q1…q6 的标准差（度）。
# 标量表示九项都用这个数字；长度为 2 时，第一项给 x 和 y（mm），第二项给七个角度（度）。
def error_metrics9(jac: np.ndarray, sigma: float | np.ndarray) -> dict[str, np.ndarray | float]:
    """独立自由度误差传到末端位置的一阶统计。

    协方差用每单位雅可比：x、y 的一单位是 1 mm，角度的一单位是 1°。
    奇异值也按这个统一后的雅可比计算，单位是 mm/单位。
    """
    if np.shape(jac) != (3, 9):
        raise ValueError("jac 应为形状 (3, 9)")
    sigma9 = _as_sigma9(sigma)
    per_unit = _per_unit_jacobian(jac)
    weighted = per_unit * sigma9
    cov = weighted @ weighted.T
    eigval, eigvec = np.linalg.eigh(cov)
    order = np.argsort(eigval)[::-1]
    eigval = np.clip(eigval[order], 0.0, None)
    eigvec = eigvec[:, order]
    sv = singular_values(per_unit)
    column_mm = np.linalg.norm(per_unit, axis=0)
    contribution = (column_mm * sigma9) ** 2
    share = contribution / contribution.sum() if contribution.sum() > 0 else contribution
    return {
        "sigma": sigma9,
        "cov": cov,
        "std_axes": np.sqrt(eigval),  # 1σ 主轴半径，mm
        "axes": eigvec,
        "rms_mm": float(np.sqrt(np.trace(cov))),
        "singular_values": sv,
        "sigma_min": float(sv[-1]),
        "sigma_max": float(sv[0]),
        "condition": float(sv[0] / sv[-1]) if sv[-1] > 1e-9 else np.inf,
        "manipulability": float(np.prod(sv)),
        "mm_per_unit": column_mm,  # 前两项：每毫米；后七项：每度
        "variance_share": share,
    }

# 随机生成 n 个 9 维状态。底盘用 DEFAULT_BASE_RANGE，关节用机械臂限位。
def sample_state(
    n: int,
    base_range: np.ndarray | None = None,
    arm_limits_deg: np.ndarray | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    limits = DEFAULT_BASE_RANGE if base_range is None else np.asarray(base_range, dtype=float)
    rng = np.random.default_rng() if rng is None else rng
    u = rng.random((n, 3))
    base = limits[:, 0] + u * (limits[:, 1] - limits[:, 0])
    arm = sample_joints(n, arm_limits_deg, rng)
    return np.hstack([base, arm])

# 左右触点连成的有向线段。方向始终从左触点指向右触点。
# 6 维坐标是 [中点 x, y, z（mm）, n_x, n_y, 长度 l（mm）]。
# n_x、n_y 是单位方向的两个独立分量，n_z = σ sqrt(1 - n_x² - n_y²)。
# σ 是 n_z 的符号，不计入这 6 维；n_z = 0 时 σ 取 +1。
def _unit_direction(nx: float, ny: float, z_sign: float) -> np.ndarray:
    horizontal = float(nx) ** 2 + float(ny) ** 2
    if horizontal > 1.0:
        scale = np.sqrt(horizontal)
        nx = float(nx) / scale
        ny = float(ny) / scale
        nz = 0.0
    else:
        sign = -1.0 if z_sign < 0.0 else 1.0
        nz = sign * float(np.sqrt(1.0 - horizontal))
    return np.array([nx, ny, nz], dtype=float)


# 由左右触点得到线段。输入两个世界系点，单位 mm。输出 coords 长度 6，以及完整方向和 σ。
def contact_segment(p_left, p_right) -> dict[str, np.ndarray | float]:
    """触点线段。方向从左触点指向右触点。"""
    left = np.asarray(p_left, dtype=float).reshape(3)
    right = np.asarray(p_right, dtype=float).reshape(3)
    delta = right - left
    length = float(np.linalg.norm(delta))
    if length < 1e-9:
        raise ValueError("左右触点重合，线段方向没有定义")
    direction = delta / length
    midpoint = 0.5 * (left + right)
    z_sign = -1.0 if direction[2] < 0.0 else 1.0
    coords = np.array(
        [midpoint[0], midpoint[1], midpoint[2], direction[0], direction[1], length],
        dtype=float,
    )
    return {
        "coords": coords,
        "midpoint": midpoint,
        "direction": direction,
        "length": length,
        "z_sign": z_sign,
    }


# 由 6 维线段还原左右触点。z_sign 只决定 n_z 的符号。输出 (pL, pR)，单位 mm。
def contacts_from_segment(coords, z_sign: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """线段两端。左触点在中点沿 -n 的半长处，右触点在 +n 的半长处。"""
    values = np.asarray(coords, dtype=float).reshape(6)
    if not np.all(np.isfinite(values)):
        raise ValueError("线段坐标必须是有限数")
    if values[5] < 0.0:
        raise ValueError("线段长度不能为负")
    direction = _unit_direction(values[3], values[4], z_sign)
    half = 0.5 * float(values[5]) * direction
    midpoint = values[:3].copy()
    return midpoint - half, midpoint + half


# 世界系下的连杆折线、左指、右指，用于绘图。
def skeleton9(state) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """整车骨架。三条折线都在世界系，单位 mm。"""
    base, q_deg = split_state(state)
    chain, left, right = skeleton(q_deg)
    return (
        _to_world(chain, base, Q1_IN_CHASSIS),
        _to_world(left, base, Q1_IN_CHASSIS),
        _to_world(right, base, Q1_IN_CHASSIS),
    )


# 演示函数
def _demo() -> None:
    q0 = np.zeros(6)
    fk = forward(q0)
    print("零位 左触点 xyz / mm:", np.round(fk["pL"], 4))
    print("零位 右触点 xyz / mm:", np.round(fk["pR"], 4))
    print("零位 抓取中心 / mm:", np.round(fk["pM"], 4))
    q = np.array([20.0, -30.0, 45.0, -20.0, 15.0, 25.0])
    for name in ("pL", "pR", "pM", "o5"):
        err = np.max(np.abs(position_jacobian(q, name) - jacobian_numeric(q, name)))
        print(f"雅可比核对 {name}: max|J_ana - J_num| = {err:.3e} mm/rad")
    rng = np.random.default_rng(0)
    batch_q = sample_joints(32, rng=rng)
    for name in ("pL", "pM", "o5"):
        jb = position_jacobian_batch(batch_q, name)
        js = np.stack([position_jacobian(qi, name) for qi in batch_q])
        fb = forward_batch(batch_q)[name]
        fs = np.stack([forward(qi)[name] for qi in batch_q])
        print(
            f"批量核对 {name}: |J|={np.max(np.abs(jb - js)):.3e}, |p|={np.max(np.abs(fb - fs)):.3e}"
        )
    print("基座原点在底盘系 / mm:", np.round(ARM_BASE_IN_CHASSIS, 4))
    print("q1 在底盘系 / mm:", np.round(Q1_IN_CHASSIS, 4))
    world0 = forward_world(q0)
    print("底盘零位 世界系左触点 / mm:", np.round(world0["pL"], 4))
    base = np.array([120.0, -40.0, 90.0])
    turned = forward_world(q, base)
    parked = forward_world(q)
    expect = chassis_rotation(90.0) @ (parked["pM"] - np.array([0.0, 0.0, 0.0]))
    expect = expect + np.array([120.0, -40.0, 0.0])
    # 零位姿的世界点就是底盘系点。航向 90° 后再平移，应等于 Rz(90) @ p + (x, y, 0)。
    yaw_err = np.max(np.abs(turned["pM"] - expect))
    print(f"底盘位姿核对 pM: max|差| = {yaw_err:.3e} mm")
    for name in ("pL", "pM", "o5"):
        err = np.max(np.abs(position_jacobian_world(q, base, name) - jacobian_world_numeric(q, base, name)))
        print(f"世界雅可比核对 {name}: max|J_ana - J_num| = {err:.3e}")
    state = pack_state(base, q)
    same_pose = np.max(np.abs(forward9(state)["pM"] - turned["pM"]))
    same_jac = np.max(np.abs(jacobian9(state, "pM") - position_jacobian_world(q, base, "pM")))
    num_err = np.max(np.abs(jacobian9(state, "pM") - jacobian9_numeric(state, "pM")))
    metrics = error_metrics9(jacobian9(state, "pM"), [1.0, 0.5])
    print(f"9 自由度核对: |p|={same_pose:.3e}, |J|={same_jac:.3e}, |Jnum|={num_err:.3e}")
    print(f"误差传播 rms / mm: {metrics['rms_mm']:.4f}")
    segment = contact_segment(turned["pL"], turned["pR"])
    back_left, back_right = contacts_from_segment(segment["coords"], segment["z_sign"])
    segment_gap = max(np.max(np.abs(back_left - turned["pL"])), np.max(np.abs(back_right - turned["pR"])))
    print(f"触点线段核对: max|差| = {segment_gap:.3e} mm  n = {np.round(segment['direction'], 4)}")

# 主函数
if __name__ == "__main__":
    _demo()
