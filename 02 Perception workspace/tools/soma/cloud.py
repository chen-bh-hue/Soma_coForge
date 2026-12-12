# -*- coding: utf-8 -*-
"""几何小工具：深度 → 点云、桌面平面、件掩膜、完整形状点云（纯 numpy + cv2，无 ROS）。

用途：给采集脚本量「桌面平面 / 有效深度率」，给导出工具生成「输入点云 / 件掩膜 / 完整点云」。
读者：`scripts/veh/vision/capture_v2.py`、`tools/soma/tag_gt.py`、`tools/soma/export_view.py`。
更新时机：点云/掩膜口径变化时（与 `C13-采集与真值口径.md` 同步改）。

## 坐标与模型约定（改了就重标）

- 相机系：OpenCV（x 右、y 下、z 向前）；深度 16UC1，单位毫米（`depth_scale_mm=1`）。
- 件系：原点 = 块**底面**包围盒中心；x/y 沿块轴；z 向上。
- 模型 = `pieces.likely_pose(类)`（该类的稳定平放姿态，基准面朝下）——与 C14 的 tag 安装参数
  必须按同一约定标定，否则生成的完整点云会整体转 90°/180°。
- 桌面平面：`n · x + offset = 0`，约定 `n_z < 0`（法向指向相机一侧）。
"""
from __future__ import annotations

import pathlib
import sys

import cv2
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import pieces as P  # noqa: E402


# ------------------------------------------------------------------ 相机 / 反投影

def k3_from_k4(K):
    """`[fx,cx,fy,cy]` → 3×3 内参。"""
    fx, cx, fy, cy = [float(x) for x in np.ravel(K)[:4]]
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], np.float64)


def k4_from_k(K):
    """`[fx,cx,fy,cy]` 或 3×3 内参 → `[fx,cx,fy,cy]`（统一下游口径）。"""
    a = np.asarray(K, np.float64)
    if a.size == 9:
        a = a.reshape(3, 3)
        return [float(a[0, 0]), float(a[0, 2]), float(a[1, 1]), float(a[1, 2])]
    return [float(x) for x in a.ravel()[:4]]


def depth_to_xyz(depth_mm, K, D=None, scale_mm=1.0):
    """深度图 → 相机系点云。返回 (xyz (H,W,3) float32, valid (H,W) bool)。

    `D` 非空且非全零时按畸变模型反投影（`cv2.undistortPoints`）；否则按针孔。
    """
    depth = np.asarray(depth_mm, np.float32)
    h, w = depth.shape[:2]
    z = depth * (float(scale_mm) / 1000.0)
    valid = np.isfinite(z) & (z > 0)
    u, v = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    fx, cx, fy, cy = k4_from_k(K)
    xn = (u - cx) / fx
    yn = (v - cy) / fy
    if D is not None and np.any(np.asarray(D, np.float64) != 0):
        pts = np.stack([u[valid], v[valid]], 1).astype(np.float64).reshape(-1, 1, 2)
        und = cv2.undistortPoints(pts, k3_from_k4(K), np.asarray(D, np.float64).reshape(-1, 1))
        xn[valid] = und[:, 0, 0]
        yn[valid] = und[:, 0, 1]
    xyz = np.stack([xn * z, yn * z, z], -1).astype(np.float32)
    xyz[~valid] = 0.0
    return xyz, valid


def valid_ratio(depth_mm):
    """有效深度像素占比（0–1）；全零/空图返回 0。"""
    d = np.asarray(depth_mm)
    if d.size == 0:
        return 0.0
    return float((d > 0).mean())


# ------------------------------------------------------------------ 桌面平面

def table_plane(xyz, valid, stride=2, thr_m=0.004, iters=300, seed=13):
    """RANSAC 找主平面并做内点最小二乘；返回 dict 或 None（点太少/退化）。

    dict: `normal`(3, n_z<0) / `offset_m` / `residual_mm`(内点 RMS) / `n_points`。
    """
    pts = np.asarray(xyz, np.float64)[::stride, ::stride][np.asarray(valid, bool)[::stride, ::stride]]
    if len(pts) < 200:
        return None
    rng = np.random.default_rng(seed)
    best_n, best_d, best_cnt = None, 0.0, -1
    for _ in range(int(iters)):
        a, b, c = pts[rng.choice(len(pts), 3, replace=False)]
        nv = np.cross(b - a, c - a)
        ln = float(np.linalg.norm(nv))
        if ln < 1e-9:
            continue
        nv /= ln
        d = -float(nv @ a)
        cnt = int((np.abs(pts @ nv + d) < thr_m).sum())
        if cnt > best_cnt:
            best_n, best_d, best_cnt = nv, d, cnt
    if best_n is None:
        return None
    inl = np.abs(pts @ best_n + best_d) < thr_m
    q = pts[inl]
    if len(q) < 100:
        return None
    cen = q.mean(0)
    _u, _s, vt = np.linalg.svd(q - cen, full_matrices=False)
    nv = vt[2] / float(np.linalg.norm(vt[2]))
    d = -float(nv @ cen)
    if nv[2] > 0:                     # 约定：法向 z 分量 < 0（指向相机一侧）
        nv, d = -nv, -d
    res_mm = float(np.sqrt(np.mean((q @ nv + d) ** 2)) * 1000.0)
    return {'normal': [round(float(x), 6) for x in nv], 'offset_m': round(d, 6),
            'residual_mm': round(res_mm, 3), 'n_points': int(len(q))}


# ------------------------------------------------------------------ 件掩膜 / 完整点云

def model_cells(cls, pose='likely'):
    """类的模型格子；`pose='likely'` = 稳定平放姿态（与件系定义配套）。"""
    if cls not in P.SOMA7:
        raise KeyError('未知类别 %r（可选 %s）' % (cls, sorted(P.SOMA7)))
    cells = P.SOMA7[cls]
    return P.likely_pose(cells) if pose == 'likely' else tuple(cells)


def model_bbox(cells):
    """格子集合的包围盒（单位格数）：(nx, ny, nz)。"""
    return (max(c[0] for c in cells) + 1,
            max(c[1] for c in cells) + 1,
            max(c[2] for c in cells) + 1)


def piece_mask(cls, T_cam_piece, edge_mm, K, D=None, shape=None, pose='likely'):
    """把件的模型投影成二值掩膜（0/255，相机图像尺寸）；部件在相机后方时返回 None。

    按「远→近」画家算法逐格填充，得到的是**可见轮廓**（被上层格挡住的底层格
    不再多画）；否则俯视下 K4 这类有台阶的件会多出被遮挡的格，与深度实测掩膜对不上。

    ⚠️ 依赖 `T_cam_piece` 的精度：`install.verified=false` 时生成的掩膜只是占位，
    调用方应先检查（导出工具默认拒绝未标定的数据）。
    """
    if shape is None:
        raise ValueError('piece_mask 需要图像尺寸 shape=(h,w)')
    h, w = int(shape[0]), int(shape[1])
    cells = model_cells(cls, pose)
    e = float(edge_mm) / 1000.0
    nx, ny, _nz = model_bbox(cells)
    T = np.asarray(T_cam_piece, np.float64).reshape(4, 4)
    rvec, _ = cv2.Rodrigues(T[:3, :3])
    K3 = k3_from_k4(k4_from_k(K))
    mask = np.zeros((h, w), np.uint8)
    def _depth(cell):
        c = np.array([(cell[0] + 0.5) * e - nx * e / 2.0,
                      (cell[1] + 0.5) * e - ny * e / 2.0,
                      (cell[2] + 0.5) * e], np.float64)
        return float((T[:3, :3] @ c + T[:3, 3])[2])

    for (x, y, z) in sorted(cells, key=_depth, reverse=True):   # 远先画，近的后覆盖
        x0 = x * e - nx * e / 2.0
        y0 = y * e - ny * e / 2.0
        corners = np.array([[x0 + i * e, y0 + j * e, z * e + k * e]
                            for i in (0, 1) for j in (0, 1) for k in (0, 1)], np.float64)
        pc = (T[:3, :3] @ corners.T).T + T[:3, 3]
        if np.any(pc[:, 2] <= 0.01):
            return None
        uv, _ = cv2.projectPoints(corners, rvec, T[:3, 3], K3,
                                  None if D is None else np.asarray(D, np.float64))
        hull = cv2.convexHull(uv.reshape(-1, 1, 2).astype(np.float32))
        cv2.fillConvexPoly(mask, np.round(hull).astype(np.int32), 255)
    return mask


def mask_stats(mask, depth_mm):
    """掩膜面积 / 掩膜内有深度的像素数 / 可见比例（0–1）。"""
    m = np.asarray(mask) > 0
    area = int(m.sum())
    visible = int((m & (np.asarray(depth_mm) > 0)).sum())
    return {'area_px': area, 'visible_px': visible,
            'visible_ratio': round(visible / area, 4) if area else 0.0}


def full_cloud_piece(cls, T_cam_piece, edge_mm, spacing_mm=5.0, pose='likely'):
    """按类模型生成**完整形状**的表面点云（相机系，(N,3) float64）。

    采样：每个立方体的 6 个面按 `spacing_mm` 打网格；相邻方体共享的面不采（在内部），
    共享棱上的重复点四舍五入去重。点都在模型表面，可直接用于 CD/EMD 之类的补全指标。
    """
    cells = set(model_cells(cls, pose))
    e = float(edge_mm) / 1000.0
    step = max(2, int(round(float(edge_mm) / max(0.5, float(spacing_mm)))) + 1)
    nx, ny, _nz = model_bbox(cells)
    t = np.linspace(0.0, e, step)
    pts = []
    for (x, y, z) in cells:
        base = np.array([x * e - nx * e / 2.0, y * e - ny * e / 2.0, z * e], np.float64)
        for d in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
            if (x + d[0], y + d[1], z + d[2]) in cells:
                continue
            if d[0]:
                fx = base[0] + (e if d[0] > 0 else 0.0)
                yy, zz = np.meshgrid(base[1] + t, base[2] + t)
                pts.append(np.stack([np.full(yy.size, fx), yy.ravel(), zz.ravel()], 1))
            elif d[1]:
                fy = base[1] + (e if d[1] > 0 else 0.0)
                xx, zz = np.meshgrid(base[0] + t, base[2] + t)
                pts.append(np.stack([xx.ravel(), np.full(xx.size, fy), zz.ravel()], 1))
            else:
                fz = base[2] + (e if d[2] > 0 else 0.0)
                xx, yy = np.meshgrid(base[0] + t, base[1] + t)
                pts.append(np.stack([xx.ravel(), yy.ravel(), np.full(xx.size, fz)], 1))
    P_w = np.unique(np.round(np.concatenate(pts, 0), 6), axis=0)
    T = np.asarray(T_cam_piece, np.float64).reshape(4, 4)
    return (T[:3, :3] @ P_w.T).T + T[:3, 3]


def write_ply(path, points, color=None):
    """写 ASCII PLY（x y z [r g b]），便于 CloudCompare / Open3D 直接打开。"""
    pts = np.asarray(points, np.float64)
    has_c = color is not None
    with open(path, 'w', encoding='ascii') as f:
        f.write('ply\nformat ascii 1.0\n')
        f.write('element vertex %d\nproperty float x\nproperty float y\nproperty float z\n'
                % len(pts))
        if has_c:
            f.write('property uchar red\nproperty uchar green\nproperty uchar blue\n')
        f.write('end_header\n')
        for i, p in enumerate(pts):
            if has_c:
                c = np.asarray(color[i], np.int64)
                f.write('%.6f %.6f %.6f %d %d %d\n' % (p[0], p[1], p[2], c[0], c[1], c[2]))
            else:
                f.write('%.6f %.6f %.6f\n' % (p[0], p[1], p[2]))
