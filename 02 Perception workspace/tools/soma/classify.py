# -*- coding: utf-8 -*-
"""索玛积木 2.5D 分类器（纯计算，无 ROS 依赖，可离线测）。

来源：2026-11-20 晚车端验证过的判定流水线，从临时脚本 `cap.py` 收进仓库。
机制：点云 → 拟合桌面 → 高度 → **边长逐帧自估（C12）** → 网格量化（(行,列,层) 整数集合）
      → 与 `pieces.py` 的模型库做**精确集合相等**（允许 4 个 90° 旋转）
      → 网格方形区域与实测点区域做**像素 IoU**，用于选对齐（防错轴）。

边长从哪来（C12，2026-11-22）——**不做穷举搜索**，用两条几何事实反推：
  ① 立方体从桌面垒起 ⇒ 每根柱子的顶面高度都是边长的整数倍；   （层高约束）
  ② 足迹面积 = 格数 × 边长²，索玛件只有 3 / 4 个立方体 ⇒ 格数 ∈ {2,3,4}。（面积约束）
候选只有「最高层 / k，k=1..4」，两条约束一起把倍数错（30 vs 15）排除掉。
②对面积精度要求很低（±40 % 足够），因为它只用来分辨 4 倍关系。详见 `estimate_cube`。

⚠️ 适用条件（2.5D 的固有边界，别忘）：
  · 件必须是**面接触**平放/半立（顶面法向与桌面法向夹角小）；斜置、单脚、悬空都会失败；
  · 只能表达「每格最高到几层」，**表达不了悬空与侧壁** ⇒ 支撑 1 格的姿态会与别的类撞车；
  · 失败表现为**拒绝**（`class` 为空），不会静默给错类别——这是设计意图，不要改成"猜一个"。

用法：
    python3 tests/soma/test_classify.py         # 用 fixtures 里的实测帧做回归
    python3 tests/soma/test_cube.py             # C12 边长估计判据（真实帧 + 合成 4 档）
    from classify import identify               # 离线使用：identify(depth_u16, K)
"""

from __future__ import annotations

import itertools
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import pieces as P  # noqa: E402

DEFAULT_CUBE = 0.030   # 边长的**先验 / 回退值**（2026-11-20 用户确认：7 类同尺寸）
HDEV_FLAT_MM = 2.0     # 平放门：格内高度离散度超过它 ⇒ 判「不平放」，不给位置（C10 代理量）
CUBE = DEFAULT_CUBE    # 兼容旧调用（test_position 等读过它）；identify 内部用逐帧估计值
MIN_CUBE, MAX_CUBE = 0.010, 0.050   # 边长接受范围（C12）：覆盖 15/20/30/40 档并留余量
STRIDE = 1
MIN_POINTS = 3000


# ------------------------------------------------------------------ 基础几何

def _plane_ransac(pts, thr=0.004, iters=400, seed=13):
    rng = np.random.default_rng(seed)
    best, best_n = None, -1
    for _ in range(iters):
        a, b, c = pts[rng.choice(len(pts), 3, replace=False)]
        nv = np.cross(b - a, c - a)
        ln = np.linalg.norm(nv)
        if ln < 1e-9:
            continue
        nv /= ln
        d = -nv @ a
        cnt = int((np.abs(pts @ nv + d) < thr).sum())
        if cnt > best_n:
            best_n, best = cnt, nv
    return best


def _plane_fit(pts):
    c = pts.mean(0)
    _u, s, vt = np.linalg.svd(pts - c, full_matrices=False)
    nv = vt[2] / np.linalg.norm(vt[2])
    if nv[2] > 0:
        nv = -nv
    return nv, float(c @ nv), float(s[2] / np.sqrt(len(pts)))


def _top_surface(hh, zc, fx, fy, stride, nvt, band=0.0020, min_pts=60, min_frac=0.08):
    """把点分成「水平顶面」并给出各层面积 —— **不依赖边长**（C12 的前置量）。

    做法：0.5 mm 直方图 → 1.5 mm 平滑 → 取显著峰。顶面在高度上是「平台」，会成峰；
    侧壁在高度上是连续的，不成峰。每峰取 ±`band` 内点数 × 像元面积。
    像元面积按桌面倾角修正：图像上的面积 = 真面积 × |n·ẑ| ⇒ 真面积 = 图像面积 / |n·ẑ|。

    返回 `(levels, area_tot)`：levels = `[(h_m, area_m2)]` 按高度升序。
    实测噪声 σ ≈ 0.6 mm（3 帧中位后；见 tools/soma/README.md）⇒ 0.5 mm bin + ±2 mm 够用。
    """
    if len(hh) < 200:
        return [], 0.0
    step = 0.0005
    nb = int(np.ceil((float(hh.max()) + 2 * step) / step))
    hist, _edges = np.histogram(hh, bins=nb, range=(0.0, nb * step))
    sm = np.convolve(hist.astype(float), np.ones(3) / 3, mode='same')   # 1.5 mm 平滑
    smax = float(sm.max())
    if smax <= 0:
        return [], 0.0
    cand = [(i, sm[i]) for i in range(1, len(sm) - 1)
            if sm[i] >= sm[i - 1] and sm[i] > sm[i + 1]
            and hist[i] >= min_pts and sm[i] >= min_frac * smax]
    peaks = []
    for i, _s in sorted(cand, key=lambda t: -t[1]):        # 从高到低取峰，3 mm 内只留一个
        h = (i + 0.5) * step
        if all(abs(h - p) > 0.003 for p in peaks):
            peaks.append(h)
    peaks.sort()
    cos_t = max(1e-6, abs(float(nvt[2])))
    px = (zc / fx) * (zc / fy) * (stride ** 2) / cos_t     # 桌面平面上每个点的面积
    levels = []
    for h in peaks:
        m = np.abs(hh - h) <= band
        n = int(m.sum())
        if n >= min_pts:
            levels.append((float(np.median(hh[m])), n * px))
    return levels, float(sum(a for _h, a in levels))


def cube_candidates(levels, area_tot):
    """按可信度排序的边长候选 `[(resid, cube_m, info)]`；空列表 = 判不出。

    三条约束筛候选（都是几何事实，不是拟合、不是穷举）：
      ① 每根柱子的顶面高度 = 整数 × 边长（立方体从桌面垒起）；
      ② 足迹面积 / 边长² = 足迹格数，且格数 ∈ {2,3,4}（索玛件 3/4 个立方体 ⇒ 2–4 列）；
      ③ **立方体总数 = Σ（每层格数 × 该层序号）∈ {3,4,5}** —— 3/4 是件本身的立方体数，
         5 是「有一个立方体悬空（单脚/悬臂）」的合法姿态：模型库里 58 个样子中有 12 个
         是这种（Σ 层高 = 5 而件只有 4 个立方体），所以**不能写成「必须 = 3 或 4」**。
         ③ 挡住的是「只看到半个件 ⇒ 误取一半边长」这类错误（那要求 4 格 × 2 层 = 8 个立方体）。

    倍数错（30 / 15 / 10）在 ②③ 上就基本被排除；**剩下的歧义不在这里裁决**，交给调用方用
    「模型精确集合相等」判——那一步本来就要做，见 `_solve`。
    """
    if not levels or area_tot <= 0:
        return []
    h_max = max(h for h, _a in levels)
    heights = [h for h, _a in levels]
    areas = [a for _h, a in levels]
    out = []
    for k in range(1, 5):
        g = h_max / k
        if not (MIN_CUBE <= g <= MAX_CUBE):
            continue
        ks, ok, resid = [], True, 0.0
        for h in heights:
            r = h / g
            kk = int(round(r))
            if kk < 1 or abs(r - kk) > 0.12:          # ① 层高必须是整数倍（12 % 容差）
                ok = False
                break
            ks.append(kk)
            resid += abs(r - kk)
        if not ok or len(set(ks)) != len(ks):
            continue
        g2 = g * g
        fit = [a_ / g2 for a_ in areas]                # 每层「面积 / 边长²」≈ 整数格
        n_tot = sum(fit)
        # ② 足迹格数 2–4；面积实测系统性偏高 +5~15 %（顶面边缘/侧壁顶部贡献），上界放宽到 4.8
        if not (1.5 <= n_tot <= 4.8):
            continue
        cands = [range(max(1, int(np.floor(m))), int(np.ceil(m)) + 2) for m in fit]
        local = None
        for combo in itertools.product(*cands):        # ≤4 层 ⇒ 至多百余种组合
            n_cell = sum(combo)
            if n_cell < 2 or n_cell > 4:
                continue
            cubes = sum(c_ * q for c_, q in zip(combo, ks))
            if cubes not in (3, 4, 5):                 # ③ 总立方体数 3 / 4 / 5（含悬空）
                continue
            err = sum(abs(m - c_) for m, c_ in zip(fit, combo))
            if err > 0.9:                              # 面积与整数格的偏离上限
                continue
            if local is None or (err, n_cell) < (local[0], local[1]):
                local = (err, n_cell, combo, cubes)    # 偏离相同则取格数少的那个
        if local is None:
            continue
        out.append((round(resid + local[0], 3), float(g), {
            'k': k,
            'h_max_mm': round(h_max * 1000, 1),
            'area_cm2': round(area_tot * 1e4, 2),
            'levels': [(round(h * 1000, 1), round(a_ * 1e4, 2)) for h, a_ in levels],
            'per_level_cells': list(local[2]),
            'per_level_fit': [round(m, 2) for m in fit],
            'n_expected': int(local[1]),
            'cubes': int(local[3]),
            'resid': round(local[0], 3),
        }))
    out.sort(key=lambda t: t[0])
    return out

def _connected(cells):
    pts = set(cells)
    if not pts:
        return False
    start = next(iter(pts))
    stack, seen = [start], {start}
    while stack:
        r, c = stack.pop()
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            q = (r + dr, c + dc)
            if q in pts and q not in seen:
                seen.add(q)
                stack.append(q)
    return len(seen) == len(pts)


def _rots(cells):
    """(行,列,层) 集合的 4 个平面内旋转（归一化到最小角）。"""
    def rot(x):
        return frozenset((c, -r, h) for r, c, h in x)

    def norm(x):
        a = min(q[0] for q in x)
        b = min(q[1] for q in x)
        return frozenset((r - a, c - b, h) for r, c, h in x)

    out, cur = set(), norm(cells)
    for _ in range(4):
        out.add(cur)
        cur = norm(rot(cur))
    return out


def build_models(min_support=2):
    """模型库：7 类 × 稳定姿态（支撑格数 >= min_support）的 2.5D 样子。

    min_support=2 是当前口径：支撑 1 格的姿态被排除（2.5D 在这些姿态上与别的类撞车，
    详见 docs/analysis/E1-相机取证-2026-11-20/ 的讨论）。
    """
    models = []
    for k, cells in P.SOMA7.items():
        for pose in P.resting_orientations(cells):
            if P.support_area(pose) < min_support:
                continue
            fp = P.footprint(pose)
            rs = [q[0] for q in fp]
            cs = [q[1] for q in fp]
            rc = frozenset((y - min(rs), x - min(cs), h) for (x, y), h in fp.items())
            models.append((k, P.SOMA_NAMES[k], rc))
    return models


MODELS = build_models()


def _cells_at(aa, bb, hh, dx, dy, cube, n_allowed, nexp, pix):
    """把已旋转的平面坐标量化到 cube 网格，返回 `(score, cells, iou, hdev_mm)`；不合法返回 None。

    `n_allowed`：允许的格数集合。**不用硬等于一个数**——顶面面积估计有 ±15 % 误差，
    格数在 3↔4 之间会抖（实测 s20：面积 +12 % ⇒ 3.55 进位到 4，硬判就漏判）。
    cells: `{(行, 列): (点数, 该格中位高度)}`；iou = 观测像素掩膜 ∩ 网格掩膜。
    `(dx, dy)` 是网格原点在 (a, b) 里相对观测最小值的平移，由外层搜索给出。

    ⚠️ **不能只用 IoU 对齐**：IoU 只看轮廓，内部 1 层→2 层的台阶不约束网格，
    于是一个格会骑在台阶上（中位高 40 mm、层号算错）⇒ 位置偏半格。所以加一项
    「格内高度离散度」惩罚（截断在 cube/2，抗侧壁点），score = iou − 0.5·hdev/cube。
    """
    am, bm = aa.min(), bb.min()
    u = aa - am + dx
    v = bb - bm + dy
    ii = (u / pix).astype(int)
    jj = (v / pix).astype(int)
    ci = (u / cube).astype(int)
    cj = (v / cube).astype(int)
    key = ci * 1000 + cj
    cells, n, dev = {}, 0, 0.0
    for kk in np.unique(key):
        m = key == kk
        cnt = int(m.sum())
        if cnt < 0.35 * nexp:                  # 少于 1/3 格的点 ⇒ 不是一整格
            continue
        med = float(np.median(hh[m]))
        cells[(int(kk // 1000), int(kk % 1000))] = (cnt, med)
        dev += float(np.minimum(np.abs(hh[m] - med), 0.5 * cube).sum())
        n += cnt
    if len(cells) not in n_allowed or n == 0 or not _connected(cells):
        return None
    wi, hj = int(ii.max()) + 2, int(jj.max()) + 2
    obs = np.zeros((wi, hj), bool)
    obs[ii, jj] = True
    pred = np.zeros((wi, hj), bool)
    kc = max(2, int(round(cube / pix)))
    for (r, c) in cells:
        r0 = int(r * cube / pix)
        c0 = int(c * cube / pix)
        pred[r0:r0 + kc, c0:c0 + kc] = True
    uni = np.count_nonzero(obs | pred)
    if uni == 0:
        return None
    iou = np.count_nonzero(obs & pred) / uni
    hdev = dev / n
    return (iou - 0.5 * hdev / cube, cells, float(iou), float(hdev) * 1000)


def _refine(a, b, hh, best, cube, n_allowed, nexp, pix=0.0015):
    """在粗搜最优解邻域做局部搜索：角度 ±2°（步 1°）× 平移 ±cube/8（步 cube/16）。

    粗搜是 3°/7.5 mm 量级，分类够用但位置不够用（C11 判据 ≤ ±5 mm）。
    返回 `(score, 角度, cells, hyp, iou)`，`hyp = (ca, sa, a_min, b_min, dx, dy)`。
    """
    best_cand = best                          # (score, 角度, cells, hyp, iou[, hdev_mm])
    ang0 = best[1]
    hypo = best[3]
    for ang in np.arange(ang0 - 2.0, ang0 + 2.01, 1.0):
        t = np.radians(ang)
        ca, sa = np.cos(t), np.sin(t)
        aa = ca * a - sa * b
        bb = sa * a + ca * b
        for ddx in np.arange(-cube / 8, cube / 8 + 1e-9, cube / 16):
            for ddy in np.arange(-cube / 8, cube / 8 + 1e-9, cube / 16):
                got = _cells_at(aa, bb, hh, hypo[4] + ddx, hypo[5] + ddy,
                                cube, n_allowed, nexp, pix)
                if got is None:
                    continue
                if got[0] > best_cand[0]:
                    best_cand = (got[0], ang, got[1],
                                 (float(ca), float(sa), float(aa.min()), float(bb.min()),
                                  hypo[4] + ddx, hypo[5] + ddy), got[2], got[3])
    return best_cand


# ------------------------------------------------------------------ 主流程

def _solve(a, b, hh, cube, n_expected, nexp, pix=0.002):
    """给定边长与格数，跑「粗搜 → 精修 → 模型匹配」，返回 dict 或 None。

    格数按 n_expected ±1 开区间（2–4），因为顶面面积估计有 ±15 % 误差、格数会在 3↔4
    抖动；最终由 IoU/hdev 分数与模型的精确集合相等裁决。
    """
    n_allowed = {v for v in (n_expected - 1, n_expected, n_expected + 1) if 2 <= v <= 4}
    best = None
    for ang in np.arange(0, 90, 3.0):
        t = np.radians(ang)
        ca, sa = np.cos(t), np.sin(t)
        aa = ca * a - sa * b
        bb = sa * a + ca * b
        for dx in np.arange(0, cube, cube / 4):
            for dy in np.arange(0, cube, cube / 4):
                got = _cells_at(aa, bb, hh, dx, dy, cube, n_allowed, nexp, pix)
                if got is None:
                    continue
                if best is None or got[0] > best[0]:
                    best = (got[0], ang, got[1],
                            (float(ca), float(sa), float(aa.min()), float(bb.min()), dx, dy),
                            got[2], got[3])
    if best is None:
        return None
    score, ang, cells, hyp, iou, hdev_mm = _refine(a, b, hh, best, cube, n_allowed, nexp)
    r0 = min(c[0] for c in cells)
    c0 = min(c[1] for c in cells)
    obs_set = frozenset((r - r0, c - c0, int(round(v[1] / cube))) for (r, c), v in cells.items())
    obs_rots = _rots(obs_set)
    hits = [(k, name, rc) for (k, name, rc) in MODELS if _rots(rc) & obs_rots]
    return {'score': float(score), 'ang': float(ang), 'cells': cells, 'hyp': hyp,
            'iou': float(iou), 'hdev_mm': float(hdev_mm), 'obs_set': obs_set, 'hits': hits}


def identify(depth_u16, K, stride=STRIDE, debug=False, cube=None):
    """depth_u16: uint16 深度图（mm）；K = (fx, cx, fy, cy)。

    `cube`：立方体边长（米）。**None ⇒ 逐帧自估（C12）**；显式给值则按给定值判定
    （回归对照、或「尺寸已知」时复现旧行为）。

    返回 dict：成功时含 class/look/cells/objects/iou/cube_mm 等；失败时含 'error'。
    `objects` 是每格顶面中心（相机系，米），见 C11；`debug=True` 时额外给每格的
    `obs_center_cam_m`（该格实测点的质心，供 `test_position.py` 判「偏差 ≤ 5 mm」）
    与 `cube_info`（边长候选与取舍）。
    """
    fx, cx, fy, cy = K
    h, w = depth_u16.shape
    vv, uu = np.meshgrid(np.arange(0, h, stride), np.arange(0, w, stride), indexing='ij')
    z = depth_u16[vv, uu].astype(np.float32) / 1000.0
    ok = (z > 0.15) & (z < 0.8)
    if ok.sum() < MIN_POINTS:
        return {'error': 'few valid pts'}
    p = np.stack([(uu[ok] - cx) * z[ok] / fx, (vv[ok] - cy) * z[ok] / fy, z[ok]], 1)

    nv0 = _plane_ransac(p)
    if nv0 is None:
        return {'error': 'table ransac failed'}
    inl = np.abs(p @ nv0 - np.median(p @ nv0)) < 0.004
    nvt, dt, res = _plane_fit(p[inl])
    hgt = p @ nvt - dt

    # 高度窗口按「最大档 × 最高层」定：40 mm 件三层 = 120 mm，留余量到 150 mm。
    # ⚠️ 旧值 90 mm 是按 30 mm×3 层写死的，40 mm 档会被截断（C12 实测：K2 直立姿态整层丢失）。
    # 代价：0.09–0.15 m 之间若有异物（腕上夹爪就在这个高度带）会多出峰——但峰必须通过
    # 「层高是边长整数倍」校验才会被采用，异物只会导致回退先验，不会给出错尺度。
    sel = (hgt > 0.012) & (hgt < 0.150)
    if sel.sum() < 800:
        return {'error': 'no piece', 'n': int(sel.sum()), 'plane_res_mm': round(res * 1000, 2)}

    q, hh = p[sel], hgt[sel]
    zc = float(np.median(q[:, 2]))

    # C12：边长逐帧自估（不再写死 30 mm）
    levels, area_top = _top_surface(hh, zc, fx, fy, stride, nvt)
    if area_top <= 0:                                  # 兜底：老口径（依赖边长）
        ref = float(cube) if cube else DEFAULT_CUBE
        tn = np.abs(hh - np.round(hh / ref) * ref) < 0.005
        area_top = float(tn.sum()) * (zc / fx) * (zc / fy) * (stride ** 2)

    def _n_exp(g):
        return int(min(4, max(2, int(round(area_top / (g * g))))))

    if cube is not None:
        cands = [(0.0, float(cube), {'why': 'given', 'n_expected': _n_exp(cube)})]
        cube_src = 'given'
    else:
        cands = cube_candidates(levels, area_top)
        cube_src = 'estimate'
        if not cands:                                  # 判不出 ⇒ 回退先验，并标明原因
            cands = [(0.0, DEFAULT_CUBE, {'why': 'no candidate',
                                          'n_expected': _n_exp(DEFAULT_CUBE)})]
            cube_src = 'prior'

    e1 = np.cross(nvt, [0, 0, -1.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(nvt, e1)
    a = q @ e1
    b = q @ e2

    # 候选按可信度依次试；**第一个能命中模型的尺度胜出**（尺度与类别同一把尺子裁决），
    # 都不命中时取分数最高的那个（保留「拒判但给出估计」的可观测性）。
    solved, backup = None, None
    for _resid, g, cinfo in cands[:3]:
        nexp = (g * fx / zc) ** 2 / (stride ** 2)      # 单格（一个立方体顶面）期望点数
        n_exp = int(cinfo.get('n_expected') or _n_exp(g))
        got = _solve(a, b, hh, g, n_exp, nexp)
        if got is None:
            continue
        got['cube'], got['cube_info'] = g, cinfo
        if got['hits']:
            solved = got
            break
        if backup is None or got['score'] > backup['score']:
            backup = got
    got = solved if solved is not None else backup
    if got is None:
        return {'error': 'quantize failed',
                'cube_mm': round(cands[0][1] * 1000, 1),
                'n_expected': cands[0][2].get('n_expected'),
                'area_cm2': round(area_top * 1e4, 2),
                'cube_info': {'candidates': [c[2] for c in cands[:3]]}}

    cube = got['cube']
    ang, cells, hyp, iou = got['ang'], got['cells'], got['hyp'], got['iou']
    obs_set, hits = got['obs_set'], got['hits']

    # 平放门（C10 的代理量）：格内高度离散度大 ⇒ 件不平（斜置/单脚），位置不能用。
    # 实测分离度很高：21 帧里平放件 hdev 0.00–0.83 mm，斜置 43.5° 的那帧 5.65 mm。
    flat = got['hdev_mm'] <= HDEV_FLAT_MM

    # 每格顶面中心（相机系，米）：e1/e2/nvt 是正交基，故 q = a·e1 + b·e2 + (h + dt)·nvt。
    ca, sa, am, bm, dx, dy = hyp
    r0 = min(c[0] for c in cells)
    c0 = min(c[1] for c in cells)
    objects, raws = [], []
    for (r, c), (_cnt, htop) in sorted(cells.items()):
        u = (r + 0.5) * cube
        v = (c + 0.5) * cube
        aa = u + am - dx                     # u = aa - am + dx 的反解
        bb = v + bm - dy
        ea = ca * aa + sa * bb               # 平面内旋转的逆变换
        eb = -sa * aa + ca * bb
        p3 = ea * e1 + eb * e2 + (htop + dt) * nvt
        objects.append({
            'cell': [int(r - r0), int(c - c0)],
            'level': int(round(htop / cube)),
            'center_cam_m': [round(float(x), 4) for x in p3],
            'top_mm': round(float(htop) * 1000, 1),
        })
        raws.append((r, c))

    if debug:                                  # 判据用：每格实测质心（同一坐标系）
        kk = ((ca * a - sa * b - am + dx) / cube).astype(int) * 1000 + \
             ((sa * a + ca * b - bm + dy) / cube).astype(int)
        for o, (r, c) in zip(objects, raws):
            m = kk == (r * 1000 + c)
            if m.any():
                o['obs_center_cam_m'] = [round(float(x), 4) for x in q[m].mean(0)]

    out = {
        'class': sorted({h[0] for h in hits}),
        'look': sorted({str(min(_rots(h[2]))) for h in hits}),
        'cells': sorted(obs_set),
        'n_cells': len(obs_set),
        # 拒判时不给位置：避免上层拿「没判出类别」的坐标去抓；不平放时也不给（位置不可信）
        'objects': objects if (hits and flat) else [],
        'iou': round(float(iou), 3),
        'plane_res_mm': round(res * 1000, 2),
        'table_tilt_deg': round(float(np.degrees(np.arccos(np.clip(-nvt[2], -1, 1)))), 1),
        'yaw_deg': round(float(ang), 1),
        'area_cm2': round(area_top * 1e4, 2),
        'cube_mm': round(cube * 1000, 1),
        'cube_src': cube_src,      # estimate = 逐帧估出；prior = 层结构不可读、回退先验；given = 调用方指定
        'hdev_mm': round(float(got['hdev_mm']), 2),   # 格内高度离散度：平放门用（C10 的代理量）
        'flat': bool(flat),
    }
    if debug:
        out['cube_info'] = {'chosen': got['cube_info'],
                            'candidates': [c[2] for c in cands[:3]]}
    return out
