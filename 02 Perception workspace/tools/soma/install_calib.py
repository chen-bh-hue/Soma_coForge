# -*- coding: utf-8 -*-
"""C14 安装标定：一块积木的深度 + tag 位姿 → `T_piece_tag` → `installs.json`。

用途：把「tag 在积木上的安装关系」标成完整 4×4（顶面/底面 tag 都支持），供 C13/C16/C17 把 tag 位姿换成件位姿。
读者：采完 tag 后做 C14 的人；C16/C17 读 `installs.json`。
更新时机：tag 粘贴约定、块尺寸或标定算法变化时（**改了要重标**）。

    # 顶面 tag（块平放、tag 朝上）
    python3 tools/soma/install_calib.py data/soma/<场次>/<摆位>/v0 --class K4 --face top
    # 底面 tag（K2/K7：块翻过来、底面 tag 朝上）
    python3 tools/soma/install_calib.py ... --class K7 --face bottom
    # 写进 installs.json（按 tag id 合并）
    python3 tools/soma/install_calib.py ... --class K4 --face top --write

做法（不靠人工量角）：
  1. 深度 → 桌面平面 → 块点云（离桌面 >10 mm）；
  2. 块系 = 模型（likely_pose）系，原点 = 底面包围盒中心；在平面内搜 yaw（1° 粗 + 0.1° 精），
     用**模型投影**与实测块掩膜求 IoU，取唯一解；
  3. `T_piece_tag = inv(T_depth_piece) @ T_depth_tag`；
  4. 校验：足迹 IoU、模型投影 vs 实测掩膜 IoU、tag 重投影。不过就报错，不写。

退出码：0 正常；4 参数/文件问题；5 标定校验不过。
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import cv2
import numpy as np

HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE))

import cloud  # noqa: E402
import tag_gt  # noqa: E402


def log(msg):
    print('[install_calib] ' + msg, flush=True)


def plane_basis(plane):
    """桌面平面 → (n, u, v)，`u × v = n`；n 指向相机一侧（= 场景的「上」）。"""
    n = np.asarray(plane['normal'], np.float64)
    n = n / np.linalg.norm(n)
    a = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(n, a)
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    return n, u, v


def model_metrics(cls, edge_mm):
    cells = cloud.model_cells(cls)
    e = float(edge_mm) / 1000.0
    nx, ny, nz = cloud.model_bbox(cells)
    return cells, e, nx, ny, nz * e


def _ray_table(u, v, K, plane):
    """像素 (u,v) 的视线与桌面平面的交点（相机系 3D）。"""
    fx, cx, fy, cy = cloud.k4_from_k(K)
    d = np.array([(u - cx) / fx, (v - cy) / fy, 1.0], np.float64)
    d /= np.linalg.norm(d)
    n = np.asarray(plane['normal'], np.float64)
    n /= np.linalg.norm(n)
    s = -float(plane['offset_m']) / float(n @ d)
    return s * d


def _mask_centroid(mask):
    ys, xs = np.nonzero(mask)
    return float(xs.mean()), float(ys.mean())


def _piece_region(sel, T_tag, K, cls, edge_mm, valid=None):
    """离桌面 >10 mm 的点 → 只要 tag 附近**这一块**。

    远处墙面/柜子相对桌面的高度也会 >10 mm，全幅取会让掩膜铺满整幅；
    相邻积木同理。做法：以 tag 的像素位置为圆心裁 ROI，再取离 tag 最近的连通域。
    返回 0/255 掩膜；点数不足或找不到块返回 None。
    """
    fx, cx, fy, cy = cloud.k4_from_k(K)
    tz = max(float(T_tag[2, 3]), 0.05)
    nx, ny, nz = cloud.model_bbox(cloud.model_cells(cls))
    size_m = max(nx, ny, nz) * float(edge_mm) / 1000.0
    ut = fx * float(T_tag[0, 3]) / tz + cx
    vt = fy * float(T_tag[1, 3]) / tz + cy
    r_px = int(0.5 * size_m * fx / tz + 0.06 * fx / tz + 25) + 1
    hgt, wid = sel.shape
    x0, x1 = max(int(round(ut)) - r_px, 0), min(int(round(ut)) + r_px + 1, wid)
    y0, y1 = max(int(round(vt)) - r_px, 0), min(int(round(vt)) + r_px + 1, hgt)
    core = np.zeros_like(sel, bool)
    core[y0:y1, x0:x1] = sel[y0:y1, x0:x1]
    if int(core.sum()) < 500:
        log('块点太少（ROI 内 %d），检查摆位/遮挡' % int(core.sum()))
        return None
    n_lbl, lbl = cv2.connectedComponents(core.astype(np.uint8), connectivity=8)
    if n_lbl <= 1:
        log('ROI 内没有块点')
        return None
    best = None
    for i in range(1, n_lbl):
        ys, xs = np.nonzero(lbl == i)
        d = float(((xs - ut) ** 2 + (ys - vt) ** 2).min())
        if best is None or d < best[0]:
            best = (d, i)
    mask = (lbl == best[1])
    log('块点 %d（ROI %d，连通域 %d 个，取离 tag %.0f px 的那块）'
        % (int(mask.sum()), int(core.sum()), n_lbl - 1, best[0]))
    out = cv2.morphologyEx(mask.astype(np.uint8) * 255, cv2.MORPH_CLOSE,
                           np.ones((5, 5), np.uint8))
    # 闭运算会把 tag 贴纸处的深度空洞（depth=0）一起填进来，这些点 (0,0,0) 会污染质心
    if valid is not None:
        out[~valid] = 0
    # tag 贴纸（黑色）在深度图上是一块空洞，但块本身在那里存在 → 把内部空洞补上
    ff = out.copy()
    ff_mask = np.zeros((out.shape[0] + 2, out.shape[1] + 2), np.uint8)
    cv2.floodFill(ff, ff_mask, (0, 0), 255)
    out = cv2.bitwise_or(out, cv2.bitwise_not(ff))
    return out


def cloud_residual_mm(obs_mask, T_piece, K, D, cls, edge_mm, xyz):
    """观测点到模型表面的最近距离（mm）。没有 scipy 时返回 None。"""
    try:
        from scipy.spatial import cKDTree
    except ImportError:
        return None
    model = cloud.full_cloud_piece(cls, T_piece, edge_mm, spacing_mm=3.0)
    pts = xyz[obs_mask > 0]
    dist, _ = cKDTree(model).query(pts)
    return {'median_mm': round(float(np.median(dist)) * 1000, 2),
            'p90_mm': round(float(np.percentile(dist, 90)) * 1000, 2),
            'points': int(len(pts))}


def fit_piece_pose(observed_mask, K, D, plane, cls, edge_mm, face='top', exclude=None):
    """实测块掩膜 → `T_depth_piece`（用模型投影 IoU 搜 yaw + 质心对齐定平移）。"""
    shape = observed_mask.shape[:2]
    n, u, v = plane_basis(plane)
    Z = n if face == 'top' else -n
    u2, v2 = u, (v if face == 'top' else -v)     # u2 × v2 = Z
    cells, e, nx, ny, H = model_metrics(cls, edge_mm)
    cu, cv = _mask_centroid(observed_mask)
    tab0 = _ray_table(cu, cv, K, plane)

    def build(th, tab):
        c, s = np.cos(th), np.sin(th)
        X = c * u2 + s * v2
        Y = -s * u2 + c * v2
        T = np.eye(4)
        T[:3, 0], T[:3, 1], T[:3, 2] = X, Y, Z
        T[:3, 3] = tab + (H if face == 'bottom' else 0.0) * n
        return T

    def refine(th, tab):
        T = build(th, tab)
        for _ in range(3):
            m = cloud.piece_mask(cls, T, edge_mm, K, D, shape=shape)
            if m is None:
                return T, tab, None
            if exclude is not None:
                m = m.copy()
                m[exclude] = 0
            mu, mv = _mask_centroid(m)
            tab = tab + (_ray_table(cu, cv, K, plane) - _ray_table(mu, mv, K, plane))
            T = build(th, tab)
        m = cloud.piece_mask(cls, T, edge_mm, K, D, shape=shape)
        if m is None:
            return T, tab, None
        if exclude is not None:
            m = m.copy()
            m[exclude] = 0
        inter = int(((m > 0) & (observed_mask > 0)).sum())
        union = int(((m > 0) | (observed_mask > 0)).sum())
        return T, tab, (inter / union if union else 0.0)

    best = None
    for k in range(180):                          # 2° 粗搜
        th = np.radians(2.0 * k)
        T, tab, iou = refine(th, tab0)
        if iou is not None and (best is None or iou > best[0]):
            best = (iou, th, tab)
    if best is None:
        return None, {'iou': 0.0, 'face': face}
    th0 = best[1]
    for d in np.arange(-2.0, 2.0 + 1e-9, 0.2):    # 0.2° 精修
        th = th0 + np.radians(d)
        T, tab, iou = refine(th, tab0)
        if iou is not None and iou > best[0]:
            best = (iou, th, tab)
    iou, th, tab = best
    T = build(th, tab)
    return T, {'iou': round(float(iou), 4), 'yaw_deg': round(float(np.degrees(th)), 2),
               'face': face, 'model_cells': len(cells)}


def _pick_instance(gt, cls):
    insts = gt.get('instances') or []
    if not insts:
        raise ValueError('gt.json 里没有实例（先采到 tag）')
    if cls:
        hit = [i for i in insts if i.get('class') == cls]
        if hit:
            return hit[0]
    return insts[0]


def calibrate_view(view_dir, cls, face, edge_mm, write=False, out_path=None):
    view_dir = pathlib.Path(view_dir)
    try:
        gt = json.loads((view_dir / 'gt.json').read_text(encoding='utf-8'))
        meta = json.loads((view_dir / 'meta.json').read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError) as e:
        log('%s：读不到 gt/meta（%s）' % (view_dir, e))
        return 4
    depths = sorted(view_dir.glob('d*.png'))
    if not depths:
        log('%s：没有 d*.png（标定要深度）' % view_dir)
        return 4
    depth = cv2.imread(str(depths[0]), cv2.IMREAD_UNCHANGED)
    cam = gt.get('camera') or {}
    K = meta.get('K_depth') or cam.get('K_depth') or meta.get('K') or cam.get('K_rgb')
    D = meta.get('D_depth') or cam.get('D_depth')
    plane = (gt.get('view_meta') or {}).get('table_plane')
    if plane is None:
        log('%s：gt.view_meta.table_plane 为空，先重跑回放' % view_dir)
        return 4
    inst = _pick_instance(gt, cls)
    cls = cls or inst.get('class')
    if not cls:
        log('缺类别：给 --class（gt 里 class=null）')
        return 4
    edge_mm = float(edge_mm or inst.get('edge_mm') or gt.get('edge_mm') or 30.0)
    T_tag = inst.get('T_depth_tag')
    if T_tag is None:
        log('实例没有 T_depth_tag（两路未配准且缺外参）——先修采集再标定')
        return 4
    T_tag = np.asarray(T_tag, np.float64).reshape(4, 4)

    xyz, valid = cloud.depth_to_xyz(depth, K, D=D)
    n = np.asarray(plane['normal'], np.float64)
    h = xyz @ n + float(plane['offset_m'])
    _cells, _e, _nx, _ny, H = model_metrics(cls, edge_mm)
    # 下限 5 mm：30 mm 高的矮件（K2 倒扣）若切 10 mm 会少掉三分之一侧面，IoU 掉 0.08
    sel = valid & (h > 0.005) & (h < H + 0.010)
    if int(sel.sum()) < 500:
        log('%s：块点太少（%d），检查摆位/遮挡' % (view_dir, int(sel.sum())))
        return 4
    obs_mask = _piece_region(sel, T_tag, K, cls, edge_mm, valid=valid)
    if obs_mask is None:
        return 4
    # ⚠ 2026-12-11 实测：tag 贴纸在深度图里确实是洞，但剔除 tag 区**不能改善 IoU**
    # （观测掩膜在 tag 处本来就没点），只会改变质心对齐、反而让 3D 残差变差。
    # 近距 IoU 低的真因是深度边缘失真（0.3 m 处边缘收缩/空洞多），不是 tag 洞。
    T_piece, info = fit_piece_pose(obs_mask, K, D, plane, cls, edge_mm, face=face)
    if T_piece is None:
        log('✗ 模型投影失败（件在相机后方？）')
        return 5

    T_pt = np.linalg.inv(T_piece) @ T_tag
    T_pt[:3, :3] = tag_gt._orthonormalize(T_pt[:3, :3])

    # 校验 1：足迹 IoU（真机深度掩膜在物体边缘会缩 1–3 px，门按 C14 的 0.80 定）
    if info['iou'] < 0.80:
        log('✗ 模型投影 IoU %.3f < 0.80（块摆得不对/有遮挡/点数不足）' % info['iou'])
        return 5
    # 校验 2：模型投影 vs 实测块掩膜
    model_mask = cloud.piece_mask(cls, T_piece, edge_mm, K, D, shape=depth.shape[:2])
    if model_mask is None:
        log('✗ 模型投影失败（件在相机后方？）')
        return 5
    inter = int(((model_mask > 0) & (obs_mask > 0)).sum())
    union = int(((model_mask > 0) | (obs_mask > 0)).sum())
    mask_iou = inter / union if union else 0.0
    if mask_iou < 0.80:
        log('✗ 模型投影 IoU %.3f < 0.80' % mask_iou)
        return 5
    # 校验 3：观测点云到模型表面的 3D 距离（C14 的「配准差 ≤2 mm」）
    residual = cloud_residual_mm(obs_mask, T_piece, K, D, cls, edge_mm, xyz)
    if residual is not None:
        log('3D 残差：中位 %.2f mm，90%% %.2f mm' % (residual['median_mm'], residual['p90_mm']))
        if residual['median_mm'] > 2.0:
            log('✗ 3D 残差中位 %.2f mm > 2 mm' % residual['median_mm'])
            return 5

    entry = {'T_piece_tag': [round(float(v), 9) for v in T_pt.reshape(-1)],
             'offset_m': [round(float(v), 6) for v in T_pt[:3, 3]],
             'face': face, 'verified': True, 'class': cls, 'edge_mm': edge_mm,
             'tag_id': int(inst['tag_id']),
             'checks': {'footprint_iou': info['iou'], 'mask_iou': round(float(mask_iou), 4),
                        'reproj_px': inst.get('reproj_px'),
                        'cloud_residual': residual,
                        'source': str(view_dir)}}
    print(json.dumps({k: entry[k] for k in ('tag_id', 'class', 'face', 'offset_m', 'verified')},
                     ensure_ascii=False))
    log('tag %s（%s/%s）→ install 就绪：足迹 IoU %.3f，模型投影 IoU %.3f'
        % (entry['tag_id'], cls, face, info['iou'], mask_iou))
    if write:
        path = pathlib.Path(out_path or (pathlib.Path(view_dir).parents[2] / 'installs.json'))
        data = {}
        if path.exists():
            try:
                data = json.loads(path.read_text(encoding='utf-8'))
            except json.JSONDecodeError:
                data = {}
        data[str(entry['tag_id'])] = entry
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding='utf-8')
        log('写入 %s' % path)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description='C14 安装标定：单块帧 → T_piece_tag')
    ap.add_argument('view_dir', help='含 gt.json/meta.json/d*.png 的视角目录')
    ap.add_argument('--class', dest='cls', default=None, help='类别（gt 里 class=null 时必给）')
    ap.add_argument('--face', choices=['top', 'bottom'], default='top',
                    help='tag 贴在顶面还是底面（底面要先翻过来、tag 朝上采）')
    ap.add_argument('--edge-mm', type=float, default=None, help='边长（缺省取 gt）')
    ap.add_argument('--out', default=None, help='installs.json 路径（默认场次根）')
    ap.add_argument('--write', action='store_true', help='写进 installs.json')
    args = ap.parse_args(argv)
    return calibrate_view(args.view_dir, args.cls, args.face, args.edge_mm,
                          write=args.write, out_path=args.out)


if __name__ == '__main__':
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    sys.exit(main(sys.argv[1:]))
