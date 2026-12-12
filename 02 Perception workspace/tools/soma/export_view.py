# -*- coding: utf-8 -*-
"""导出派生数据：输入点云（无颜色）/ 件掩膜 / 完整形状点云 / 视角质量。

用途：把采集目录里的 DEPTH + 真值变成训练与评测直接能读的东西；**派生数据可随时重算**，
     所以不写进 `gt.json`，统一放各视角目录下的 `derived/`。
读者：A3/C16 训练管线、C17/A4 评测、要看点云的人。
更新时机：点云/掩膜口径或 `gt.json` 字段变化时。

    python3 tools/soma/export_view.py data/soma/2026-12-15-a          # 整场
    python3 tools/soma/export_view.py data/soma/.../s01-on/v0 --piece # 单个视角

约定：
  · 输入点云 = 深度图按 `K`/`D` 反投影（**不含颜色**，颜色只在 `--with-color` 时附带）；
  · 件掩膜 = 该类模型（`pieces.likely_pose`）按 `T_cam_piece` 投影 → 0/255；
    ⚠️ `install.verified=false` 时件位姿只是占位，默认**不生成**（要生成加 `--allow-unverified`）；
  · 完整点云 = 模型表面按 `--spacing-mm` 采样（相机系），供 CD/EMD/F-score 用；
  · 只取第 1 帧（与数据集口径一致）；`--all-frames` 才逐帧导。

退出码：0 正常；4 参数/文件问题（目录里没有 gt.json、内参缺失等）。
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


def log(msg):
    print('[export_view] ' + msg, flush=True)


def find_view_dirs(root):
    """root 可以是场次 / 摆位 / 视角目录；返回含 gt.json 的视角目录（排序）。"""
    root = pathlib.Path(root)
    if not root.is_dir():
        return []
    if (root / 'gt.json').exists():
        return [root]
    return sorted(p.parent for p in root.rglob('gt.json') if 'derived' not in p.parts)


def _load_meta(view_dir):
    p = pathlib.Path(view_dir) / 'meta.json'
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding='utf-8'))


def _k4(meta, gt, key='K'):
    k = meta.get(key) or gt.get('camera', {}).get('K_rgb')
    if k is None:
        raise ValueError('缺内参（meta.json 的 K）')
    return k


def _k_depth(meta, gt):
    """点云/件掩膜一律用**深度自己的内参**（两路未配准时 K_rgb 不适用）。"""
    k = meta.get('K_depth') or gt.get('camera', {}).get('K_depth')
    return k if k is not None else _k4(meta, gt, 'K')


def _d_depth(meta, gt):
    d = meta.get('D_depth') or gt.get('camera', {}).get('D_depth')
    return d


def _depth_files(view_dir):
    return sorted(pathlib.Path(view_dir).glob('d*.png'),
                  key=lambda p: int(''.join(filter(str.isdigit, p.stem)) or 0))


def export_clouds(view_dir, gt, meta, frames_idx, spacing_mm, ply):
    """逐帧写 `derived/cloud_f*.npz`；返回第一帧的 (xyz, valid, depth) 供件掩膜统计。"""
    out_dir = pathlib.Path(view_dir) / 'derived'
    out_dir.mkdir(parents=True, exist_ok=True)
    K = _k_depth(meta, gt)
    D = _d_depth(meta, gt)
    scale = float(meta.get('depth_scale_mm') or gt['camera'].get('depth_scale_mm', 1.0))
    depths = _depth_files(view_dir)
    first = None
    for i in frames_idx:
        if i >= len(depths):
            continue
        depth = cv2.imread(str(depths[i]), cv2.IMREAD_UNCHANGED)
        xyz, valid = cloud.depth_to_xyz(depth, K, D=D, scale_mm=scale)
        h, w = depth.shape[:2]
        u, v = np.meshgrid(np.arange(w), np.arange(h))
        payload = {'xyz': xyz[valid].astype(np.float32),
                   'uv': np.stack([u[valid], v[valid]], 1).astype(np.int32),
                   'K': np.asarray(cloud.k4_from_k(K), np.float64),
                   'K3': cloud.k3_from_k4(cloud.k4_from_k(K)),
                   'D': np.asarray(D, np.float64) if D is not None else np.zeros(0),
                   'frame': np.int32(i), 'depth_scale_mm': np.float64(scale)}
        if first is None:
            first = (xyz, valid, depth)
        np.savez_compressed(out_dir / ('cloud_f%d.npz' % i), **payload)
        if ply:
            cloud.write_ply(str(out_dir / ('cloud_f%d.ply' % i)), payload['xyz'])
    return first, out_dir


def export_pieces(view_dir, gt, meta, shape, allow_unverified, spacing_mm, ply):
    """逐实例写件掩膜 + 完整点云；返回统计列表。"""
    out_dir = pathlib.Path(view_dir) / 'derived'
    K = _k_depth(meta, gt)
    D = _d_depth(meta, gt)
    depths = _depth_files(view_dir)
    depth0 = cv2.imread(str(depths[0]), cv2.IMREAD_UNCHANGED) if depths else None
    stats = []
    for inst in gt.get('instances', []):
        tid, cls = inst.get('tag_id'), inst.get('class')
        rec = {'tag_id': tid, 'class': cls, 'status': 'ok'}
        if not cls:
            rec.update(status='skipped: class=null'); stats.append(rec); continue
        if not (inst.get('install') or {}).get('verified') and not allow_unverified:
            rec.update(status='skipped: install.verified=false'); stats.append(rec); continue
        edge = float(inst.get('edge_mm') or gt.get('edge_mm') or 30.0)
        T_depth = inst.get('T_depth_piece')
        if T_depth is None:
            aligned = bool(gt.get('camera', {}).get('depth_aligned'))
            has_ex = bool((gt.get('camera', {}).get('extrinsics') or {}).get('T_depth_color'))
            if not (aligned or has_ex):
                rec.update(status='skipped: 两路未配准且缺外参，无法把件位姿换到深度系')
                stats.append(rec)
                continue
            T_depth = inst['T_cam_piece']
        T = np.asarray(T_depth, np.float64).reshape(4, 4)
        try:
            mask = cloud.piece_mask(cls, T, edge, K, D=D, shape=shape)
        except KeyError as e:
            rec.update(status='skipped: %s' % e); stats.append(rec); continue
        if mask is None:
            rec.update(status='skipped: 件在相机后方'); stats.append(rec); continue
        name = 'piecemask_t%d.png' % tid
        cv2.imwrite(str(out_dir / name), mask)
        rec['mask'] = name
        rec['area_px'] = int((mask > 0).sum())
        if depth0 is not None:
            rec.update(cloud.mask_stats(mask, depth0))
        try:
            full = cloud.full_cloud_piece(cls, T, edge, spacing_mm=spacing_mm)
        except KeyError as e:
            rec.update(status='skipped: %s' % e); stats.append(rec); continue
        rec['n_points_full'] = int(len(full))
        fname = 'full_cloud_t%d.npz' % tid
        np.savez_compressed(out_dir / fname, points=full.astype(np.float64))
        rec['full_cloud'] = fname
        if ply:
            cloud.write_ply(str(out_dir / ('full_cloud_t%d.ply' % tid)), full)
        stats.append(rec)
    return stats


def export_view(view_dir, args):
    view_dir = pathlib.Path(view_dir)
    try:
        gt = json.loads((view_dir / 'gt.json').read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError) as e:
        log('%s：读不到 gt.json（%s）' % (view_dir, e))
        return 4
    meta = _load_meta(view_dir)
    n = int(gt['counts']['frames'])
    frames_idx = list(range(n)) if args.all_frames else [0]
    try:
        first, out_dir = export_clouds(view_dir, gt, meta, frames_idx, args.spacing_mm, args.ply)
    except ValueError as e:
        log('%s：%s' % (view_dir, e))
        return 4
    if first is None:
        log('%s：没有 d*.png（无深度，跳过点云）' % view_dir)
        return 4
    xyz, valid, depth0 = first
    stats = export_pieces(view_dir, gt, meta, depth0.shape[:2],
                          args.allow_unverified, args.spacing_mm, args.ply)
    quality = {'session': gt.get('session'), 'placement': gt.get('placement'),
               'view': gt.get('view'), 'light': gt.get('light'),
               'valid_ratio': round(float(valid.mean()), 4),
               'n_points': int(valid.sum()),
               'table_plane': (gt.get('view_meta') or {}).get('table_plane'),
               'pieces': stats}
    (out_dir / 'quality.json').write_text(json.dumps(quality, ensure_ascii=False, indent=1),
                                          encoding='utf-8')
    log('%s/%s：%d 点；%d 个实例（%s）→ %s'
        % (gt.get('placement'), gt.get('view'), int(valid.sum()), len(stats),
           ', '.join('%s:%s' % (s['tag_id'], s['status']) for s in stats), out_dir))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description='导出输入点云 / 件掩膜 / 完整点云（派生数据）')
    ap.add_argument('root', help='场次 / 摆位 / 视角目录')
    ap.add_argument('--all-frames', action='store_true', help='逐帧导出（默认只第 1 帧）')
    ap.add_argument('--spacing-mm', type=float, default=5.0, help='完整点云的表面采样间距（mm）')
    ap.add_argument('--allow-unverified', action='store_true',
                    help='install.verified=false 时也生成件掩膜（占位，仅供预览）')
    ap.add_argument('--ply', action='store_true', help='同时写 ASCII PLY')
    args = ap.parse_args(argv)
    dirs = find_view_dirs(args.root)
    if not dirs:
        log('没有找到含 gt.json 的视角目录：%s' % args.root)
        return 4
    codes = [export_view(d, args) for d in dirs]
    log('完成 %d 个视角目录' % len(dirs))
    return max(codes)


if __name__ == '__main__':
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    sys.exit(main(sys.argv[1:]))
