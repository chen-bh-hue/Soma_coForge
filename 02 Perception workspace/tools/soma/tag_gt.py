# -*- coding: utf-8 -*-
"""C13/C14 · tag 位姿真值 + 掩膜（纯计算，无 ROS 依赖，可离线测）。

用途：采集时把「块顶 AprilTag」解成 **块位姿真值**，并给出**抹除掩膜**；不依赖尚未实现的
      手眼标定（C4），因为位姿直接落在**相机系**。
读者：`scripts/veh/vision/capture_v2.py`（在线采集）、`tests/soma/test_tag_gt.py`（离线判据）、
      将来 C14/C16 的标注与训练管线。
更新时机：gt.json 口径、tag 安装方式、或帧约定变化时——**改了要重标已有数据**。

## 帧约定（写死；改了就重标所有数据）

| 系 | 定义 |
|---|---|
| 相机系 `cam` | OpenCV：x 右、y 下、z 沿视线向前（图像坐标同向） |
| tag 系 `tag` | aruco 口径：原点 = tag 黑框中心；x 沿打印图向右；y 沿打印图向上；z 出纸面（朝观察者） |
| 件系 `piece` | 原点 = 块**底面**的几何中心（接触平面）；x/y 沿块轴；z 向上（与桌面法向相反） |

`gt.json` 里的位姿一律是 **4×4 行主序**（16 个数），`T_cam_X` = 把 X 系坐标变到相机系。
视角编号 `view` 取 `v0`（俯视）/ `v1` `v2`（斜视）；**每份 gt.json 只描述一个视角**，
跨视角的件位姿不能直接比大小（相机随臂移动），见 `C13-采集与真值口径.md` §2。

tag → 件：`T_cam_piece = T_cam_tag @ inv(T_piece_tag)`，
其中 `T_piece_tag = Trans(offset_m) @ Rz(yaw_deg)`；`offset_m` = tag 原点在件系中的位置（米），
`yaw_deg` = tag 的 x 轴绕件 z 轴相对件 x 轴的转角。**安装参数未知时用占位值并标 `verified: false`**
（C14 用人工尺量把安装参数校准到 ≤2 mm）。

## 已知的物理约束（实测得出，别当理论洁癖）

1. **quiet zone 要 ≥2 个模块**：1 个模块（tag 边长 20 mm 时 2.5 mm）时，只要周围桌面色比白贴纸
   暗一档，`cv2.aruco` 的检测率就掉到 0（本次实测：bg ≥220 灰时 1 模块全灭、2 模块全中）。
2. **位姿精度 ≈ tag 像素尺寸的函数**：265 mm 距离、475 px 焦距下，20 mm tag ≈ 36 px ⇒ 合成
   实测位置误差 **0.06–0.64 mm**、偏航 <0.3°、倾角 <1.6°（单帧）；16 mm 会掉到 1–3 mm；
   24 mm 与 20 mm 同量级。要更好只能加 tag 尺寸、缩短距离，或用深度图精修（C14）。
3. **必须用 AprilTag 专用角点细化**（`CORNER_REFINE_APRILTAG`）：同一批帧上位置误差
   SUBPIX 2.4 mm / NONE 4.3 mm / APRILTAG **0.3 mm**。换回 SUBPIX 会让 z 轴误差翻 4–10 倍。
4. **倾角天生弱约束**：平面方形有翻转歧义，20 mm tag 在 265 mm 处偏 10° 也能把四角重投影压在
   0.1 px 内（SUBPIX 实测）。4-DoF 契约要的「位置 + 偏航」不受影响；倾角交给深度平面（C14）。

## 用法

    from tag_gt import build_gt, write_placement
    doc, masks = build_gt(frames, K_rgb=(fx,cx,fy,cy), tag_size_m=0.016,
                          class_map={17: 'K4'}, light='on')
    write_placement(out_dir, doc, frames, masks)

    python3 tools/soma/tag_gt.py tags.png   # 单张图快速测：打印检测到的 tag 与位姿
"""

from __future__ import annotations

import json
import math
import re
import time

import cv2
import numpy as np

import cloud
import pieces as P

SCHEMA = 'srt-gt/1'
DEFAULT_FAMILY = 'DICT_APRILTAG_36H11'
# 实测（2026-12-13，卡尺/复算两路一致）：贴纸 30 mm、黑框外沿 24 mm、白边 1 模块。
# 2026-12-12 前的 0.020 是按「2 模块白边」推的占位值，会让 tag 距离偏近 17 %
# （0.5 m 处 z 差 ~75 mm，模型点云随 tag 一起错位）。证据 → docs/analysis/truth-probe-2026-12-13/
DEFAULT_TAG_SIZE_M = 0.024     # 黑框边长（不是贴纸边长）
DEFAULT_QUIET_MODULES = 1      # 贴纸白边模块数：24 mm × (8+2)/8 = 30 mm 贴纸
MODULES_PER_SIDE = 8           # 36h11：6×6 数据 + 1 模块黑边 ⇒ 8 模块
CLASSES = ('K1', 'K2', 'K3', 'K4', 'K5', 'K6', 'K7')
DEFAULT_VIEW = 'v0'
VIEW_RE = re.compile(r'^v\d+$')
DEFAULT_EDGE_MM = 30.0         # 边长先验（2026-11-20 用户确认 7 类同尺寸 30 mm）
EDGE_SOURCES = ('cli', 'prior', 'estimated')


def normalize_view(view=None):
    """None / 'v1' / 1 → 'v1'；非法值抛 ValueError（目录层与 gt.json 共用这一个写法）。"""
    if view is None or view == '':
        return DEFAULT_VIEW
    s = str(view).strip()
    if s.isdigit():
        s = 'v' + s
    if not VIEW_RE.match(s):
        raise ValueError('视角编号应为 v<数字>（如 v0 / v1），收到 %r' % (view,))
    return s


# ------------------------------------------------------------------ 检测器

def dictionary(family=DEFAULT_FAMILY):
    """按名字取预定义字典（不存在时抛 KeyError，报错里列出可用值）。"""
    if not hasattr(cv2, 'aruco'):
        raise RuntimeError('OpenCV 没有 aruco 模块（需要 contrib 构建）')
    if not hasattr(cv2.aruco, family):
        raise KeyError('未知 tag 家族 %r；可用：%s' % (
            family, [n for n in dir(cv2.aruco) if n.startswith('DICT_')]))
    return cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, family))


def _params(refine=True):
    """检测参数：默认开子像素角点细化（关掉精度差 3 倍以上，见模块说明 §2/§3）。"""
    try:
        p = cv2.aruco.DetectorParameters()          # OpenCV ≥4.7
    except AttributeError:
        p = cv2.aruco.DetectorParameters_create()   # OpenCV 4.5.x
    if refine:
        # AprilTag 专用细化（用 tag 自己的边做直线拟合）。实测：同一批合成帧上，位置误差
        # 从 2.4 mm（SUBPIX）/ 4.3 mm（NONE）降到 0.3 mm，所以默认就用它。
        p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_APRILTAG
        p.cornerRefinementWinSize = 5
        p.cornerRefinementMaxIterations = 50
        p.cornerRefinementMinAccuracy = 0.001
    p.adaptiveThreshWinSizeMin = 5
    p.adaptiveThreshWinSizeMax = 41
    p.adaptiveThreshWinSizeStep = 6
    return p


def _has_module_detect():
    """OpenCV 5 把 `detectMarkers` 收进 `ArucoDetector`，4.5.x 只有模块级函数。"""
    return hasattr(cv2.aruco, 'detectMarkers')


def _detect_once(gray, dic, p):
    if _has_module_detect():
        corners, ids, _ = cv2.aruco.detectMarkers(gray, dic, parameters=p)
    else:
        det = cv2.aruco.ArucoDetector(dic, p)
        corners, ids, _ = det.detectMarkers(gray)
    if ids is None or len(ids) == 0:
        return [], []
    return [np.asarray(c, np.float64).reshape(4, 2) for c in corners], [int(i) for i in np.ravel(ids)]


def detect_markers(gray, family=DEFAULT_FAMILY, refine=True, params=None, upscale=2.5):
    """在灰度图上检测 tag；返回 (corners, ids)。

    corners: list[np.ndarray(4,2)] 顺序 TL,TR,BR,BL（图像坐标）；
    ids:     list[int]。

    真机 0.4–0.5 m 处 tag 只有 20–30 px，斜视时原图会漏检 ⇒ 再用 `upscale` 倍放大图
    检测一遍，把原图没有的 id 补进来（原图检出优先，角点精度更高）。
    """
    dic = dictionary(family)
    p = params if params is not None else _params(refine)
    corners, ids = _detect_once(gray, dic, p)
    if upscale and upscale > 1.0:
        big = cv2.resize(gray, None, fx=float(upscale), fy=float(upscale),
                         interpolation=cv2.INTER_CUBIC)
        c2, i2 = _detect_once(big, dic, p)
        seen = set(ids)
        for c, i in zip(c2, i2):
            if i not in seen:
                seen.add(i)
                corners.append(c / float(upscale))
                ids.append(i)
    return corners, ids


# ------------------------------------------------------------------ 位姿

def _square_object_points(size_m):
    """`SOLVEPNP_IPPE_SQUARE` 要求的对象点顺序（与 aruco 角点 TL,TR,BR,BL 配对）。

    ⚠️ 这条顺序是 OpenCV 的**隐式约定**：写成 (x, y) 平面里 y 向上。改顺序 ⇒ 位姿整体转 90°，
    而且不报错（本次踩过：顺时针顺序能"解出来"，但 t 偏 260 mm）。
    """
    h = float(size_m) / 2.0
    return np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], np.float64)


def _depth_at(depth_mm, uv, win=2):
    """取角点附近 (2*win+1)² 窗口内有效深度的中位（米）；无效返回 None。"""
    if depth_mm is None:
        return None
    h, w = depth_mm.shape[:2]
    u, v = int(round(float(uv[0]))), int(round(float(uv[1])))
    if not (0 <= u < w and 0 <= v < h):
        return None
    patch = depth_mm[max(0, v - win):v + win + 1, max(0, u - win):u + win + 1]
    ok = patch.astype(np.float32) > 0
    if not ok.any():
        return None
    return float(np.median(patch.astype(np.float32)[ok])) / 1000.0


def solve_tag_pose(corners, K, tag_size_m, dist=None, depth_mm=None):
    """四点 → 相机系下的 tag 位姿（平面 square 的 IPPE 两解 + 歧义处理）。

    返回 dict 或 None：
        {'T_cam_tag': 4×4, 'reproj_px': float, 'depth_res_mm': float|None,
         'ambiguity_mm': float, 'ambiguity_deg': float, 'n_solutions': int}
    选解规则：有深度图（且已对齐）⇒ 取「角点预测 z 与实测深度」残差最小；否则取重投影最小。
    """
    K = _as_k(K)
    object_points = _square_object_points(tag_size_m)
    image_points = np.asarray(corners, np.float64).reshape(4, 2)
    ok, rvecs, tvecs, errs = cv2.solvePnPGeneric(
        object_points, image_points, K, np.asarray(dist, np.float64) if dist is not None else None,
        flags=cv2.SOLVEPNP_IPPE_SQUARE)
    if not ok or len(rvecs) == 0:
        return None

    cands = []
    for rv, tv, err in zip(rvecs, tvecs, np.ravel(errs)):
        R, _ = cv2.Rodrigues(rv)
        t = np.asarray(tv, np.float64).ravel()
        if t[2] <= 0.02 or t[2] > 5.0:      # 相机前方、合理距离
            continue
        res = None
        if depth_mm is not None:
            errs_d = []
            for i, uv in enumerate(image_points):
                z = _depth_at(depth_mm, uv)
                if z is not None:
                    pred = t[2] + float(R[2, :] @ object_points[i])
                    errs_d.append(abs(pred - z))
            if errs_d:
                res = float(np.mean(errs_d)) * 1000.0
        cands.append({'R': R, 't': t, 'reproj': float(err), 'depth_res_mm': res})
    if not cands:
        return None

    if cands[0]['depth_res_mm'] is not None and all(c['depth_res_mm'] is not None for c in cands):
        best = min(cands, key=lambda c: (c['depth_res_mm'], c['reproj']))
    else:
        best = min(cands, key=lambda c: c['reproj'])

    amb_mm, amb_deg = 0.0, 0.0
    if len(cands) > 1:
        amb_mm = float(np.linalg.norm(cands[0]['t'] - cands[1]['t']) * 1000.0)
        amb_deg = _rot_angle_deg(cands[0]['R'], cands[1]['R'])

    T = np.eye(4)
    T[:3, :3] = best['R']
    T[:3, 3] = best['t']
    return {'T_cam_tag': T, 'reproj_px': round(best['reproj'], 4),
            'depth_res_mm': None if best['depth_res_mm'] is None else round(best['depth_res_mm'], 3),
            'ambiguity_mm': round(amb_mm, 3), 'ambiguity_deg': round(amb_deg, 3),
            'n_solutions': len(cands)}


def _rot_angle_deg(R1, R2):
    c = (np.trace(np.asarray(R1) @ np.asarray(R2).T) - 1.0) / 2.0
    return float(math.degrees(math.acos(max(-1.0, min(1.0, c)))))


def pose_error(T_est, T_true):
    """位姿误差 → (位置 mm, 偏航 °, 倾角 °)。

    · **偏航** = 绕件/tag z 轴的转角（6.1 契约要的 4-DoF 里那一维）；
    · **倾角** = 两 z 轴夹角。小 tag 上倾角天生弱约束：平面方形有翻转歧义，20 mm tag 在
      265 mm 处**偏 10° 也能把四角重投影压在 0.1 px 内**（合成实测）。平放件的倾角应由
      深度平面定（C14），不要拿 tag 的倾角当判据。
    """
    Te = np.asarray(T_est, np.float64)
    Tt = np.asarray(T_true, np.float64)
    pos = float(np.linalg.norm(Te[:3, 3] - Tt[:3, 3]) * 1000.0)
    R_rel = Tt[:3, :3].T @ Te[:3, :3]
    yaw = float(math.degrees(math.atan2(R_rel[1, 0], R_rel[0, 0])))
    tilt = float(math.degrees(math.acos(max(-1.0, min(1.0, R_rel[2, 2])))))
    return pos, yaw, tilt


def _rotz(deg):
    t = math.radians(float(deg))
    c, s = math.cos(t), math.sin(t)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], np.float64)


def piece_pose(T_cam_tag, offset_m=(0.0, 0.0, 0.0), yaw_deg=0.0, T_piece_tag=None):
    """tag 位姿 → 件位姿：`T_cam_piece = T_cam_tag @ inv(T_piece_tag)`。

    `T_piece_tag = Trans(offset_m) @ Rz(yaw_deg)`，即：tag 原点在件系中的位置 = offset_m，
    tag 的 x/y 轴相对件轴转 yaw_deg。
    `T_piece_tag` 直接给 4×4（16 个数）时优先用它 —— 底面 tag 的 z 轴朝下，不再是纯偏航关系。
    """
    if T_piece_tag is not None:
        T_pt = np.asarray(T_piece_tag, np.float64).reshape(4, 4)
    else:
        T_pt = np.eye(4)
        T_pt[:3, :3] = _rotz(yaw_deg)
        T_pt[:3, 3] = np.asarray(offset_m, np.float64)
    T = np.asarray(T_cam_tag, np.float64) @ np.linalg.inv(T_pt)
    T[:3, :3] = _orthonormalize(T[:3, :3])
    return T


def _orthonormalize(R):
    """SVD 投影到 SO(3)，防止多次矩阵乘后数值漂移。"""
    u, _, vt = np.linalg.svd(np.asarray(R, np.float64))
    R2 = u @ vt
    if np.linalg.det(R2) < 0:
        u[:, -1] *= -1
        R2 = u @ vt
    return R2


def sticker_quad_px(T_cam_tag, K, tag_size_m, quiet_zone_modules=DEFAULT_QUIET_MODULES,
                    modules_per_side=MODULES_PER_SIDE, dist=None):
    """贴纸四角在图像上的位置（含白边）。掩膜按它铺，才能把 tag 与白边一起抹掉。"""
    f = (modules_per_side + 2.0 * quiet_zone_modules) / modules_per_side
    h = float(tag_size_m) * f / 2.0
    obj = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], np.float64)
    T = np.asarray(T_cam_tag, np.float64)
    rvec, _ = cv2.Rodrigues(T[:3, :3])
    uv, _ = cv2.projectPoints(obj, rvec, T[:3, 3],
                              _as_k(K),
                              np.asarray(dist, np.float64) if dist is not None else None)
    return uv.reshape(4, 2)


def tag_mask(shape, quad_px, margin_px=3):
    """由贴纸四角生成 0/255 掩膜；外扩 margin_px 保证盖住边缘抗锯齿。"""
    mask = np.zeros(shape, np.uint8)
    pts = np.round(np.asarray(quad_px, np.float64)).astype(np.int32)
    cv2.fillConvexPoly(mask, pts, 255)
    if margin_px > 0:
        k = np.ones((2 * int(margin_px) + 1,) * 2, np.uint8)
        mask = cv2.dilate(mask, k)
    return mask


# ------------------------------------------------------------------ 多帧聚合

def _rot_to_quat(R):
    """旋转矩阵 → 四元数 (w,x,y,z)。"""
    R = np.asarray(R, np.float64)
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        q = [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s]
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s]
    q = np.asarray(q, np.float64)
    return q / np.linalg.norm(q)


def _quat_to_rot(q):
    w, x, y, z = np.asarray(q, np.float64) / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]], np.float64)


def aggregate_poses(poses):
    """多帧位姿聚合：平移逐分量中位 + 四元数中位（符号对齐后逐分量中位再归一）。

    返回 (T_med, trans_scatter_mm, rot_scatter_deg, n)：
      · trans_scatter = RMS(||t_i − t_med||)，看重复性；
      · rot_scatter   = RMS(角(R_i, R_med))。
    重复性 ≠ 准确度：系统偏置不会因为多帧变小。
    """
    Ts = [np.asarray(T, np.float64) for T in poses]
    n = len(Ts)
    if n == 0:
        raise ValueError('aggregate_poses: 空列表')
    ts = np.stack([T[:3, 3] for T in Ts])
    t_med = np.median(ts, axis=0)
    qs = [_rot_to_quat(T[:3, :3]) for T in Ts]
    for i in range(1, len(qs)):
        if float(np.dot(qs[i], qs[0])) < 0:      # 同一姿态的两种符号不能混着平均
            qs[i] = -qs[i]
    q_med = np.median(np.stack(qs), axis=0)
    q_med /= np.linalg.norm(q_med)
    T_med = np.eye(4)
    T_med[:3, :3] = _quat_to_rot(q_med)
    T_med[:3, 3] = t_med
    trans_scatter = float(np.sqrt(np.mean(np.sum((ts - t_med) ** 2, axis=1))) * 1000.0)
    rot_scatter = float(np.sqrt(np.mean([_rot_angle_deg(T[:3, :3], T_med[:3, :3]) ** 2 for T in Ts])))
    return T_med, trans_scatter, rot_scatter, n


# ------------------------------------------------------------------ gt.json

def _pose_list(T):
    return [round(float(v), 6) for v in np.asarray(T, np.float64).reshape(-1)]


def _ts(x):
    """时间戳（秒）→ 6 位小数；None 原样返回。"""
    return None if x is None else round(float(x), 6)


def _as_k(K):
    """(fx,cx,fy,cy) 或 3×3 → 3×3 内参。"""
    K = np.asarray(K, np.float64)
    if K.shape == (3, 3):
        return K
    fx, cx, fy, cy = [float(x) for x in np.ravel(K)]
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], np.float64)


def default_install(offset_m=None, yaw_deg=0.0, verified=False, T_piece_tag=None, face='top'):
    """一件（或一 tag）的安装参数。`T_piece_tag` 给了就优先用它（底面/侧面 tag 必需）。

    `face` = `top` / `bottom` / `side`，只作记录；真正的几何全在 `T_piece_tag` 里。
    """
    off = [round(float(x), 6) for x in (offset_m or (0.0, 0.0, 0.03))]
    T_pt = np.eye(4)
    T_pt[:3, :3] = _rotz(yaw_deg)
    T_pt[:3, 3] = off
    T16 = [round(float(v), 9) for v in T_pt.reshape(-1)] if T_piece_tag is None else \
        [round(float(v), 9) for v in np.asarray(T_piece_tag, np.float64).reshape(-1)]
    return {'offset_m': off, 'yaw_deg': round(float(yaw_deg), 3),
            'verified': bool(verified), 'face': str(face), 'T_piece_tag': T16}

def build_gt(frames, K_rgb, tag_size_m=DEFAULT_TAG_SIZE_M, family=DEFAULT_FAMILY,
             quiet_zone_modules=DEFAULT_QUIET_MODULES, modules_per_side=MODULES_PER_SIDE,
             class_map=None, installs=None, light='on', session=None, placement=None,
             note='', dist=None, K_depth=None, depth_aligned=None, view=DEFAULT_VIEW,
             camera=None, edge_mm=None, edge_source=None, view_pose=None, T_base_tcp=None,
             model_meta=None, T_depth_color=None, min_height_mm=0.0, allowed_ids=None,
             excluded_ids=None):
    """对一组帧跑 tag 检测/位姿/掩膜，产出 gt 文档 + 每帧掩膜。

    参数
      frames   : list[dict]，每个含 `rgb`（H×W×3 BGR 或 H×W 灰度）、可选 `depth_mm`（uint16 mm）、
                 `joints`（dict）、`stamp`（float，秒）、`rgb_stamp` / `depth_stamp`（header 时间）。
      class_map: {tag_id(int): 'K4'} 或 {'*': 'K4'}（单类别模式）。
      installs : {类名: default_install(...)}；缺省 = 顶面中心、z=30 mm、未标定。
      K_depth  : 深度内参（与 K_rgb 相同且尺寸一致才用于选解，否则忽略并记 `depth_aligned: false`）。
      view     : 视角编号（`v0` 俯视 / `v1` `v2` 斜视）；文档级字段，不参与位姿计算。
      camera   : 采集侧读到的完整相机口径（`K_rgb_3x3` / `D_rgb` / `K_depth_3x3` / `D_depth` /
                 `width` / `height` / `depth_scale_mm` / `pairing`）；缺省从 K 与图像推。
      edge_mm  : 积木边长（毫米）；缺省 30（先验）。`edge_source` = cli / prior / estimated。
      view_pose: {`pulses`, `label`} 示教视角（指令量，不是实测）。
      T_base_tcp: 该视角的臂位姿（4×4 行主序 16 个数，基座←末端）；由采集侧用 FK 算。
      T_depth_color: 深度系 → 彩色系的外参（4×4 行主序 16 个数，`p_depth→p_color`）。
                 两路未配准（尺寸/内参不同）时必须给；此时点云基准 = 深度系，
                 实例额外输出 `T_depth_tag` / `T_depth_piece`。为 None 且未配准时这两个字段为 null。
      min_height_mm: 只收「离桌面 ≥ 该高度」的 tag（滤掉地贴 tag）；0 = 不过滤。
      allowed_ids: 只收这些 tag_id（None = 全收）。
      excluded_ids: 不收这些 tag_id（地贴 tag 的编号集合；优先级高于 allowed）。
    返回 (doc, masks)：masks[i] = 第 i 帧的 0/255 合并掩膜（同 rgb 尺寸）。
    """
    class_map = dict(class_map or {})
    installs = dict(installs or {})
    K_rgb3 = _as_k(K_rgb)
    if dist is None and camera:
        dist = camera.get('D_rgb')
    k4_rgb = cloud.k4_from_k(K_rgb)
    k4_depth = None if K_depth is None else cloud.k4_from_k(K_depth)
    K_depth3 = _as_k(k4_depth) if k4_depth is not None else None
    D_rgb = None if dist is None or np.ravel(dist).size == 0 else \
        [round(float(x), 8) for x in np.ravel(dist)]
    D_depth = None if not camera or camera.get('D_depth') is None or \
        np.ravel(camera['D_depth']).size == 0 else \
        [round(float(x), 8) for x in np.ravel(camera['D_depth'])]
    depth_scale = float((camera or {}).get('depth_scale_mm', 1.0))
    edge_given = edge_mm is not None
    edge_mm = float(DEFAULT_EDGE_MM if edge_mm is None else edge_mm)
    edge_source = edge_source or ('cli' if edge_given else 'prior')
    if edge_source not in EDGE_SOURCES:
        raise ValueError('edge_source 应为 %s，收到 %r' % (EDGE_SOURCES, edge_source))
    allowed = None if allowed_ids is None else {int(x) for x in allowed_ids}
    excluded = None if excluded_ids is None else {int(x) for x in excluded_ids}
    min_height_mm = float(min_height_mm or 0.0)
    T_dc = None
    if T_depth_color is not None:
        T_dc = np.asarray(T_depth_color, np.float64).reshape(4, 4)

    rgb0 = frames[0]['rgb']
    h0, w0 = rgb0.shape[:2]
    if depth_aligned is None:
        d0 = frames[0].get('depth_mm')
        depth_aligned = bool(
            d0 is not None and K_depth3 is not None
            and d0.shape[:2] == (h0, w0)
            and np.allclose(K_depth3, K_rgb3, atol=0.5))
    if not depth_aligned:
        K_depth3 = None

    # 桌面平面：用**深度自己的内参**（两路未配准时不能用 K_rgb）
    k4_for_depth = k4_depth if k4_depth is not None else k4_rgb
    D_for_depth = D_depth if k4_depth is not None else D_rgb
    plane = None
    d0 = frames[0].get('depth_mm')
    if d0 is not None:
        xyz0, valid0 = cloud.depth_to_xyz(d0, k4_for_depth, D=D_for_depth,
                                          scale_mm=depth_scale)
        plane = cloud.table_plane(xyz0, valid0)

    def _depth_pose(T_cam, what='tag'):
        """彩色系位姿 → 深度系位姿；两路已配准且无外参时两者相同。"""
        if T_dc is not None:
            return T_dc @ T_cam
        return T_cam if depth_aligned else None

    def _accept(tid, T_cam_tag):
        if excluded is not None and tid in excluded:
            return None
        if allowed is not None and tid not in allowed:
            return None
        T_depth_tag = _depth_pose(T_cam_tag)
        if min_height_mm > 0 and plane is not None and T_depth_tag is not None:
            h = float(np.dot(plane['normal'], T_depth_tag[:3, 3]) + plane['offset_m'])
            if h < min_height_mm / 1000.0:
                return None
        return T_depth_tag

    k3_rgb = (camera or {}).get('K_rgb_3x3')
    if k3_rgb is None:
        k3_rgb = cloud.k3_from_k4(k4_rgb).reshape(-1)
    k3_depth = None
    if k4_depth is not None:
        k3_depth = (camera or {}).get('K_depth_3x3')
        if k3_depth is None:
            k3_depth = cloud.k3_from_k4(k4_depth).reshape(-1)
    cam_doc = {
        'K_rgb': [round(float(x), 3) for x in k4_rgb],
        'K_rgb_3x3': [round(float(x), 6) for x in k3_rgb],
        'D_rgb': D_rgb,
        'K_depth': None if k4_depth is None else [round(float(x), 3) for x in k4_depth],
        'K_depth_3x3': None if k3_depth is None else
        [round(float(x), 6) for x in k3_depth],
        'D_depth': D_depth,
        'width': int((camera or {}).get('width') or w0),
        'height': int((camera or {}).get('height') or h0),
        'depth_scale_mm': depth_scale,
        'depth_aligned': bool(depth_aligned),
        'pairing': str((camera or {}).get('pairing', 'index')),
        'extrinsics': {
            'T_depth_color': None if T_dc is None else _pose_list(T_dc),
            'source': (camera or {}).get('extrinsics_source') if T_dc is not None else None,
        },
    }
    model_doc = {'library': 'soma7', 'version': P.MODEL_VERSION,
                 'unit_m': round(edge_mm / 1000.0, 6),
                 'symmetry_yaw_deg': dict(P.SYMMETRY_YAW_DEG),
                 'symmetry_rots': {k: [list(map(float, r)) for r in v]
                                   for k, v in P.SYMMETRY_ROTS.items()}}
    if model_meta:
        model_doc.update(model_meta)
    vp = None
    if view_pose:
        pulses = view_pose.get('pulses')
        vp = {'pulses': None if pulses is None else [round(float(p), 3) for p in pulses],
              'label': str(view_pose.get('label') or '')}

    per_frame = []
    masks = []
    for i, fr in enumerate(frames):
        rgb = fr['rgb']
        gray = rgb if rgb.ndim == 2 else cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)
        depth = fr.get('depth_mm')
        corners, ids = detect_markers(gray, family=family)
        insts = []
        mask = np.zeros(gray.shape[:2], np.uint8)
        for c, tid in zip(corners, ids):
            sol = solve_tag_pose(c, K_rgb3, tag_size_m,
                                 dist=dist, depth_mm=depth if depth_aligned else None)
            if sol is None:
                continue
            T_depth_tag = _accept(tid, sol['T_cam_tag'])
            if T_depth_tag is None and (allowed is not None or excluded is not None
                                        or min_height_mm > 0):
                continue                      # 被过滤（地贴 / 非目标 id）
            cls = class_map.get(tid, class_map.get('*'))
            inst = installs.get(tid) or installs.get(cls) or default_install()
            T_piece = piece_pose(sol['T_cam_tag'], inst.get('offset_m', (0, 0, 0)),
                                 inst.get('yaw_deg', 0.0),
                                 T_piece_tag=inst.get('T_piece_tag'))
            T_depth_piece = None if T_depth_tag is None else \
                piece_pose(T_depth_tag, inst.get('offset_m', (0, 0, 0)),
                           inst.get('yaw_deg', 0.0), T_piece_tag=inst.get('T_piece_tag'))
            quad = sticker_quad_px(sol['T_cam_tag'], K_rgb3, tag_size_m,
                                   quiet_zone_modules, modules_per_side, dist=dist)
            mask = np.maximum(mask, tag_mask(gray.shape[:2], quad))
            insts.append({
                'tag_id': tid, 'class': cls,
                'T_cam_tag': _pose_list(sol['T_cam_tag']),
                'T_cam_piece': _pose_list(T_piece),
                'T_depth_tag': None if T_depth_tag is None else _pose_list(T_depth_tag),
                'T_depth_piece': None if T_depth_piece is None else _pose_list(T_depth_piece),
                'install': dict(inst),
                'corners_px': [[round(float(u), 2), round(float(v), 2)] for u, v in c],
                'sticker_quad_px': [[round(float(u), 2), round(float(v), 2)] for u, v in quad],
                'reproj_px': sol['reproj_px'],
                'depth_res_mm': sol['depth_res_mm'],
                'ambiguity_mm': sol['ambiguity_mm'],
                'ambiguity_deg': sol['ambiguity_deg'],
                'edge_mm': round(edge_mm, 3), 'edge_source': edge_source,
                'symmetry_yaw_deg': P.SYMMETRY_YAW_DEG.get(cls) if cls else None,
            })
        vr = cloud.valid_ratio(depth) if depth is not None else None
        per_frame.append({'index': i, 'rgb': 'c%d.png' % i,
                          'depth': ('d%d.png' % i) if fr.get('depth_mm') is not None else None,
                          'mask': 'tagmask_f%d.png' % i,
                          'stamp': None if fr.get('stamp') is None else round(float(fr['stamp']), 3),
                          'rgb_stamp': _ts(fr.get('rgb_stamp')),
                          'depth_stamp': _ts(fr.get('depth_stamp')),
                          'valid_ratio': None if vr is None else round(vr, 4),
                          'joints': fr.get('joints'), 'instances': insts})
        masks.append(mask)

    # 按 tag_id 跨帧聚合
    by_id = {}
    for fr in per_frame:
        for inst in fr['instances']:
            by_id.setdefault(inst['tag_id'], []).append(inst)
    aggregated = []
    for tid in sorted(by_id):
        items = by_id[tid]
        T_med, trans_s, rot_s, n = aggregate_poses([np.asarray(x['T_cam_tag'], np.float64).reshape(4, 4)
                                                    for x in items])
        cls = items[0]['class']
        inst = installs.get(tid) or installs.get(cls) or default_install()
        T_piece = piece_pose(T_med, inst.get('offset_m', (0, 0, 0)), inst.get('yaw_deg', 0.0),
                             T_piece_tag=inst.get('T_piece_tag'))
        T_depth_tag = _depth_pose(T_med)
        T_depth_piece = None if T_depth_tag is None else \
            piece_pose(T_depth_tag, inst.get('offset_m', (0, 0, 0)),
                       inst.get('yaw_deg', 0.0), T_piece_tag=inst.get('T_piece_tag'))
        aggregated.append({
            'tag_id': tid, 'class': cls, 'n_frames': n,
            'T_cam_tag': _pose_list(T_med), 'T_cam_piece': _pose_list(T_piece),
            'T_depth_tag': None if T_depth_tag is None else _pose_list(T_depth_tag),
            'T_depth_piece': None if T_depth_piece is None else _pose_list(T_depth_piece),
            'install': dict(inst),
            'trans_scatter_mm': round(trans_s, 3), 'rot_scatter_deg': round(rot_s, 3),
            'reproj_px': round(float(np.mean([x['reproj_px'] for x in items])), 4),
            'edge_mm': round(edge_mm, 3), 'edge_source': edge_source,
            'symmetry_yaw_deg': P.SYMMETRY_YAW_DEG.get(cls) if cls else None,
        })

    # 视角质量（P0）
    vrs = [f['valid_ratio'] for f in per_frame if f.get('valid_ratio') is not None]
    reprojs = [i['reproj_px'] for i in aggregated]
    quality = {
        'valid_ratio': round(float(np.mean(vrs)), 4) if vrs else None,
        'tags_detected': len(aggregated),
        'reproj_px_mean': round(float(np.mean(reprojs)), 4) if reprojs else None,
        'n_frames': len(frames),
    }
    view_meta = {
        'T_base_tcp': None if T_base_tcp is None else
        _pose_list(np.asarray(T_base_tcp, np.float64).reshape(4, 4)),
        'table_plane': plane,
        'quality': quality,
    }

    doc = {
        'schema': SCHEMA,
        'session': session, 'placement': placement,
        'view': normalize_view(view),
        'light': light, 'created': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        'note': note,
        'tag': {'family': family, 'size_m': round(float(tag_size_m), 6),
                'quiet_zone_modules': int(quiet_zone_modules),
                'modules_per_side': int(modules_per_side)},
        'camera': cam_doc,
        'model': model_doc,
        'edge_mm': round(edge_mm, 3), 'edge_source': edge_source,
        'view_pose': vp,
        'view_meta': view_meta,
        'filters': {'allowed_tag_ids': None if allowed is None else sorted(allowed),
                    'excluded_tag_ids': None if excluded is None else sorted(excluded),
                    'min_height_mm': min_height_mm},
        'instances': aggregated,
        'frames': per_frame,
        'counts': {'frames': len(frames), 'detections': sum(len(f['instances']) for f in per_frame),
                   'unique_tags': len(aggregated)},
    }
    return doc, masks


def validate_gt(doc):
    """结构 + 数值自检；有问题抛 ValueError（不返回"看起来对"的文档）。"""
    errs = []
    if doc.get('schema') != SCHEMA:
        errs.append('schema 不是 %r' % SCHEMA)
    for k in ('camera', 'tag', 'frames', 'instances'):
        if k not in doc:
            errs.append('缺字段 %r' % k)
    if 'view' in doc:                       # 旧档（2026-11-25 之前）没有这个字段，允许缺省
        try:
            normalize_view(doc['view'])
        except ValueError as e:
            errs.append(str(e))
    if errs:
        raise ValueError('gt 文档不合法：' + '；'.join(errs))

    K = doc['camera']['K_rgb']
    if len(K) != 4 or not all(np.isfinite(K)):
        errs.append('camera.K_rgb 不是 4 个有限数')
    cam = doc['camera']
    k3 = cam.get('K_rgb_3x3')
    if k3 is not None and (len(k3) != 9 or not all(np.isfinite(k3))):
        errs.append('camera.K_rgb_3x3 不是 9 个有限数')
    for key in ('D_rgb', 'D_depth'):
        D = cam.get(key)
        if D is not None and (len(D) == 0 or not all(np.isfinite(D))):
            errs.append('camera.%s 不是非空有限数数组' % key)
    if cam.get('depth_scale_mm') is not None and not (float(cam['depth_scale_mm']) > 0):
        errs.append('camera.depth_scale_mm 必须 > 0')
    ex = cam.get('extrinsics') or {}
    if ex.get('T_depth_color') is not None:
        _check_rigid(ex['T_depth_color'], 'camera.extrinsics.T_depth_color', errs)

    model = doc.get('model')
    if model is not None:
        if not model.get('library') or not model.get('version'):
            errs.append('model 缺 library / version')
        if not (float(model.get('unit_m', 0)) > 0):
            errs.append('model.unit_m 必须 > 0')
        rots = model.get('symmetry_rots')
        if rots is not None:
            for k, rs in rots.items():
                if not rs or any(len(r) != 9 for r in rs):
                    errs.append('model.symmetry_rots[%s] 不是 9 个数列表' % k)
    edge = doc.get('edge_mm')
    if edge is not None and not (float(edge) > 0):
        errs.append('edge_mm 必须 > 0')
    if doc.get('edge_source') is not None and doc['edge_source'] not in EDGE_SOURCES:
        errs.append('edge_source=%r 不在 %s' % (doc['edge_source'], EDGE_SOURCES))
    flt = doc.get('filters')
    if flt is not None:
        ids = flt.get('allowed_tag_ids')
        if ids is not None and not all(isinstance(i, int) for i in ids):
            errs.append('filters.allowed_tag_ids 不是整数数组')
        ex_ids = flt.get('excluded_tag_ids')
        if ex_ids is not None and not all(isinstance(i, int) for i in ex_ids):
            errs.append('filters.excluded_tag_ids 不是整数数组')
        mh = flt.get('min_height_mm', 0)
        if mh is not None and not (float(mh) >= 0):
            errs.append('filters.min_height_mm 必须 ≥ 0')

    vm = doc.get('view_meta')
    if vm is not None:
        if vm.get('T_base_tcp') is not None:
            _check_rigid(vm['T_base_tcp'], 'view_meta.T_base_tcp', errs)
        tp = vm.get('table_plane')
        if tp is not None:
            nv = tp.get('normal')
            if not isinstance(nv, list) or len(nv) != 3 or \
                    abs(float(np.linalg.norm(nv)) - 1.0) > 1e-3:
                errs.append('view_meta.table_plane.normal 不是单位向量')
            elif tp.get('offset_m') is not None and not np.isfinite(tp['offset_m']):
                errs.append('view_meta.table_plane.offset_m 非有限')
        q = vm.get('quality') or {}
        vr = q.get('valid_ratio')
        if vr is not None and not (0.0 <= float(vr) <= 1.0):
            errs.append('view_meta.quality.valid_ratio 越界')
    for i, fr in enumerate(doc['frames']):
        if fr.get('index') != i:
            errs.append('frames[%d].index=%r，应为 %d' % (i, fr.get('index'), i))
        vr = fr.get('valid_ratio')
        if vr is not None and not (0.0 <= float(vr) <= 1.0):
            errs.append('frames[%d].valid_ratio 越界' % i)
        ids = [x['tag_id'] for x in fr.get('instances', [])]
        if len(ids) != len(set(ids)):
            errs.append('frames[%d] 里 tag_id 重复：%s' % (i, ids))
        for inst in fr.get('instances', []):
            _check_pose(inst, 'frames[%d].instances[tag %s]' % (i, inst.get('tag_id')), errs)
            if inst.get('class') is not None and inst['class'] not in CLASSES:
                errs.append('%s 的 class=%r 不在 %s' % ('frames[%d]' % i, inst['class'], CLASSES))
    for inst in doc['instances']:
        _check_pose(inst, 'instances[tag %s]' % inst.get('tag_id'), errs)
        if inst.get('n_frames', 0) < 1:
            errs.append('instances[tag %s].n_frames < 1' % inst.get('tag_id'))
        _check_edge_symmetry(inst, 'instances[tag %s]' % inst.get('tag_id'), errs)
    if errs:
        raise ValueError('gt 文档不合法：\n  - ' + '\n  - '.join(errs))
    return True


def _check_edge_symmetry(inst, where, errs):
    ins = inst.get('install') or {}
    if ins.get('T_piece_tag') is not None:
        _check_rigid(ins['T_piece_tag'], '%s.install.T_piece_tag' % where, errs)
    if inst.get('edge_mm') is not None and not (float(inst['edge_mm']) > 0):
        errs.append('%s.edge_mm 必须 > 0' % where)
    if inst.get('edge_source') is not None and inst['edge_source'] not in EDGE_SOURCES:
        errs.append('%s.edge_source=%r 非法' % (where, inst['edge_source']))
    sym = inst.get('symmetry_yaw_deg')
    if sym is not None and float(sym) not in (0.0, 90.0, 180.0, 270.0):
        errs.append('%s.symmetry_yaw_deg=%r 非法' % (where, sym))


def _check_pose(inst, where, errs):
    for key in ('T_cam_tag', 'T_cam_piece'):
        _check_rigid(inst.get(key), '%s.%s' % (where, key), errs)
    for key in ('T_depth_tag', 'T_depth_piece'):
        if inst.get(key) is not None:
            _check_rigid(inst[key], '%s.%s' % (where, key), errs)


def _check_rigid(T, where, errs):
    if not isinstance(T, list) or len(T) != 16:
        errs.append('%s 不是 16 个数' % where)
        return
    if not all(np.isfinite(T)):
        errs.append('%s 含非有限数' % where)
        return
    M = np.asarray(T, np.float64).reshape(4, 4)
    R = M[:3, :3]
    if not np.allclose(R @ R.T, np.eye(3), atol=1e-3) or abs(np.linalg.det(R) - 1) > 1e-3:
        errs.append('%s 的旋转块不是正交阵' % where)
    if not np.allclose(M[3], [0, 0, 0, 1], atol=1e-6):
        errs.append('%s 最后一行不是 [0,0,0,1]' % where)


def load_gt(path):
    with open(path, encoding='utf-8') as f:
        doc = json.load(f)
    validate_gt(doc)
    return doc


# ------------------------------------------------------------------ 落盘

def write_placement(out_dir, doc, frames, masks, write_images=True, extra_meta=None):
    """把一次摆位写成目录：`c*.png` + `d*.png` + `tagmask_f*.png` + `meta.json` + `gt.json`。

    目录约定见 `docs/reference/课题/C13-采集与真值口径.md`；`meta.json` 保持旧工具
    （`tools/soma/eval_dir.py` 只读 `d*.png`）可读。
    `write_images=False`：只补 gt.json / meta.json / 掩膜（`--replay` 回放时不重写原图）。
    `extra_meta`：附加到 meta.json 的字段（采集侧用来记 `view_pose` 示教脉宽）。
    """
    import os
    os.makedirs(out_dir, exist_ok=True)
    for i, fr in enumerate(frames):
        if write_images:
            rgb = fr['rgb']
            if rgb.ndim == 3:
                cv2.imwrite(os.path.join(out_dir, 'c%d.png' % i), rgb)
            else:
                cv2.imwrite(os.path.join(out_dir, 'c%d.png' % i), cv2.cvtColor(rgb, cv2.COLOR_GRAY2BGR))
            if fr.get('depth_mm') is not None:
                cv2.imwrite(os.path.join(out_dir, 'd%d.png' % i),
                            np.asarray(fr['depth_mm'], np.uint16))
        cv2.imwrite(os.path.join(out_dir, 'tagmask_f%d.png' % i), masks[i])
    cam = doc.get('camera', {})
    meta = {'K': cam.get('K_rgb'), 'K_rgb_3x3': cam.get('K_rgb_3x3'), 'D_rgb': cam.get('D_rgb'),
            'K_depth': cam.get('K_depth'), 'K_depth_3x3': cam.get('K_depth_3x3'),
            'D_depth': cam.get('D_depth'), 'width': cam.get('width'),
            'height': cam.get('height'), 'depth_scale_mm': cam.get('depth_scale_mm', 1.0),
            'depth_aligned': cam.get('depth_aligned'), 'pairing': cam.get('pairing', 'index'),
            'joints': doc['frames'][0].get('joints') if frames else None,
            'light': doc['light'], 'tag': doc['tag'], 'note': doc.get('note', ''),
            'session': doc['session'], 'placement': doc['placement'],
            'view': doc.get('view', DEFAULT_VIEW),
            'edge_mm': doc.get('edge_mm'), 'edge_source': doc.get('edge_source'),
            'view_pose': doc.get('view_pose'), 'view_meta': doc.get('view_meta'),
            'model': doc.get('model'),
            'extrinsics': cam.get('extrinsics'), 'filters': doc.get('filters')}
    if extra_meta:
        meta.update(extra_meta)
    with open(os.path.join(out_dir, 'meta.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    gt_path = os.path.join(out_dir, 'gt.json')
    with open(gt_path, 'w', encoding='utf-8') as f:
        json.dump(doc, f, ensure_ascii=False, indent=1)
    return {'dir': out_dir, 'gt': gt_path, 'n_frames': len(frames)}


def dry_run_report(doc):
    """一行可读摘要（采集脚本收尾打印用）。"""
    c = doc['counts']
    parts = ['[%s] %d 帧 / %d 次检测 / %d 个 tag' % (
        doc.get('view', DEFAULT_VIEW), c['frames'], c['detections'], c['unique_tags'])]
    for inst in doc['instances']:
        z = float(np.asarray(inst['T_cam_tag'], np.float64).reshape(4, 4)[2, 3])
        parts.append('tag %d → %s @ %.3f m（离散 %.2f mm / %.2f°）' % (
            inst['tag_id'], inst['class'] or '未标', z,
            inst['trans_scatter_mm'], inst['rot_scatter_deg']))
    return ' | '.join(parts)


def _main(argv):
    """单张图片快速测：python3 tools/soma/tag_gt.py <image> [tag_size_m] [K: fx,cx,fy,cy]"""
    if not argv:
        print(__doc__)
        return 1
    img = cv2.imread(argv[0], cv2.IMREAD_GRAYSCALE)
    if img is None:
        print('读不到图：%s' % argv[0])
        return 1
    size = float(argv[1]) if len(argv) > 1 else DEFAULT_TAG_SIZE_M
    K = [float(x) for x in argv[2].split(',')] if len(argv) > 2 else [475.484, 319.592, 475.484, 199.504]
    corners, ids = detect_markers(img)
    print('检测到 %d 个 tag' % len(ids))
    for c, tid in zip(corners, ids):
        sol = solve_tag_pose(c, _as_k(K), size)
        if sol is None:
            print('  tag %d：位姿求解失败' % tid)
            continue
        t = sol['T_cam_tag'][:3, 3]
        print('  tag %d：t=(%.1f, %.1f, %.1f) mm  reproj=%.2f px  ambiguity=%.2f mm / %.2f°'
              % (tid, t[0] * 1000, t[1] * 1000, t[2] * 1000, sol['reproj_px'],
                 sol['ambiguity_mm'], sol['ambiguity_deg']))
    return 0 if ids else 2


if __name__ == '__main__':
    import sys
    sys.exit(_main(sys.argv[1:]))
