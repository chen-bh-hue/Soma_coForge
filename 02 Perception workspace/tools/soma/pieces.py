# -*- coding: utf-8 -*-
"""索玛积木 7 类的几何定义 —— 全部由枚举计算得出，不靠记忆。

用法：
    python3 tools/soma/pieces.py              # 打印 7 类表 + 混淆对
    python3 tools/soma/pieces.py --markdown   # 输出 markdown 片段（写文档用）

约定：
  · 一个积木 = 单位立方体的集合；每个元组是格子坐标（已归一，最小值 0）。
  · 「类」按**自由多连方**（只允许旋转）枚举；镜像是否合并另行统计
    （`chirality_report()` 用 48 个正交矩阵再算一遍，两者差别即手性件）。
  · 顶视「2.5D」= 足迹（哪些格被占）+ 高度图（每格顶面高度）。
    腕上相机看的就是这个的斜视版，所以顶视可区分性是好用的几何基线。
"""

from __future__ import annotations

import itertools
import sys

Cell = tuple  # (x, y, z)


# ---------------------------------------------------------------- 旋转群

def _matrices(det_filter):
    """24 个纯旋转（det=+1）或 48 个正交矩阵（含镜像）。"""
    out = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            rows = []
            for i, p in enumerate(perm):
                row = [0, 0, 0]
                row[p] = signs[i]
                rows.append(tuple(row))
            m = tuple(rows)
            det = (
                m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
                - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
                + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
            )
            if det_filter is None or det == det_filter:
                out.append(m)
    return tuple(out)


ROT24 = _matrices(1)
ROT48 = _matrices(None)


def _apply(m, cells):
    return tuple((m[0][0] * x + m[0][1] * y + m[0][2] * z,
                  m[1][0] * x + m[1][1] * y + m[1][2] * z,
                  m[2][0] * x + m[2][1] * y + m[2][2] * z) for (x, y, z) in cells)


def _drop(cells):
    """平移到第一象限，使 min(x)=min(y)=min(z)=0。"""
    mx = min(c[0] for c in cells)
    my = min(c[1] for c in cells)
    mz = min(c[2] for c in cells)
    return tuple(sorted((x - mx, y - my, z - mz) for (x, y, z) in cells))


def canonical(cells, group=ROT24):
    return min(_drop(_apply(m, cells)) for m in group)


def variants(cells, group=ROT24):
    return {_drop(_apply(m, cells)) for m in group}


# ---------------------------------------------------------------- 枚举

def all_polycubes(n, group=ROT24):
    """n 个立方体的全部连通形状（按 group 归一）。"""
    seed = canonical(((0, 0, 0),), group)
    shapes = {seed}
    for _ in range(n - 1):
        grown = set()
        for shape in shapes:
            for (x, y, z) in shape:
                for d in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
                    new = (x + d[0], y + d[1], z + d[2])
                    if new in shape:          # 该邻格已被占用 ⇒ 不长大
                        continue
                    cand = tuple(sorted(set(shape) | {new}))
                    if cand not in grown:
                        grown.add(cand)
        shapes = {canonical(s, group) for s in grown}
    return shapes


TRI_FREE = sorted(all_polycubes(3))
TETRA_FREE = sorted(all_polycubes(4))
TETRA_MIRROR = sorted(all_polycubes(4, ROT48))

STRAIGHT4 = canonical(((0, 0, 0), (1, 0, 0), (2, 0, 0), (3, 0, 0)))
SQUARE4 = canonical(((0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0)))

# 索玛套件 = 1 个三连方（V，非直条）+ 6 个四连方（8 个四连方去掉直条与方块）
def _is_straight(cells):
    """共线：只有一个轴上有多个不同坐标。"""
    return sum(1 for i in range(3) if len({c[i] for c in cells}) > 1) == 1


V_TRICUBE = [s for s in TRI_FREE if not _is_straight(s)][0]
SOMA_TETRA = [s for s in TETRA_FREE if s not in (STRAIGHT4, SQUARE4)]


# ---------------------------------------------------------------- 类别编号与命名

def footprint(cells):
    """{(x, y): 高度}，高度 = 该格最高的顶面。"""
    fp = {}
    for (x, y, z) in cells:
        fp[(x, y)] = max(fp.get((x, y), 0), z + 1)
    return fp


def _fp_key(fp):
    """足迹签名：平移到原点 + 只做平面内 4 个 90° 旋转（允许整体转向）。"""
    best = None
    for k in range(4):
        rot = {}
        for (x, y), h in fp.items():
            for _ in range(k):
                x, y = -y, x
            rot[(x, y)] = h
        mx = min(p[0] for p in rot)
        my = min(p[1] for p in rot)
        norm = tuple(sorted(((x - mx, y - my, h) for (x, y), h in rot.items())))
        if best is None or norm < best:
            best = norm
    return best


def so2d(cells):
    return _fp_key(footprint(cells))


def _in_union(p, squares, eps=1e-9):
    for (x, y) in squares:
        if x - eps <= p[0] <= x + 1 + eps and y - eps <= p[1] <= y + 1 + eps:
            return True
    return False


def resting_orientations(cells):
    """能稳定放在桌面上的姿态（CG 落在支撑多边形内），按几何去重。"""
    out, seen = [], set()
    for m in ROT24:
        c = _drop(_apply(m, cells))
        if c in seen:
            continue
        seen.add(c)
        bottom = [(x, y) for (x, y, z) in c if z == 0]
        cg = (sum(x + 0.5 for (x, _y, _z) in c) / len(c),
              sum(y + 0.5 for (_x, y, _z) in c) / len(c))
        if _in_union(cg, bottom):
            out.append(c)
    return out


def support_area(cells):
    return len([1 for c in cells if c[2] == 0])


def likely_pose(cells):
    """最可能的静止姿态：支撑面积最大；平局取重心最低，再按几何序。"""
    poses = resting_orientations(cells)
    poses.sort(key=lambda c: (-support_area(c),
                              sum(z + 0.5 for (_x, _y, z) in c) / len(c),
                              c))
    return poses[0]


def ascii_footprint(fp, blank="."):
    xs = [p[0] for p in fp]
    ys = [p[1] for p in fp]
    rows = []
    for y in range(max(ys), min(ys) - 1, -1):
        row = []
        for x in range(min(xs), max(xs) + 1):
            h = fp.get((x, y), 0)
            row.append(blank if h == 0 else (str(h) if h < 10 else "*"))
        rows.append("".join(row))
    return rows


def ascii_cells(cells):
    """三层正交投影：顶视(xy) / 正视(xz) / 侧视(yz)。"""
    def proj(pairs, h, v):
        grid = {}
        for (a, b) in pairs:
            grid[(a, b)] = grid.get((a, b), 0) + 1
        xs = [p[0] for p in grid]
        ys = [p[1] for p in grid]
        rows = []
        for yy in range(max(ys), min(ys) - 1, -1):
            rows.append("".join("#" if (xx, yy) in grid else "." for xx in range(min(xs), max(xs) + 1)))
        return rows

    return {
        "top": proj([(x, y) for (x, y, _z) in cells], 2, 1),
        "front": proj([(x, z) for (x, _y, z) in cells], 1, 2),
        "side": proj([(y, z) for (_x, y, z) in cells], 0, 2),
    }


def describe(cells):
    fp = footprint(cells)
    return {
        "n": len(cells),
        "planar": any(len({c[i] for c in cells}) == 1 for i in range(3)),
        "height": max(fp.values()),
        "footprint_area": len(fp),
        "stable": len(resting_orientations(cells)),
        "longest_run": _longest_run(cells),
    }


def _longest_run(cells):
    best = 1
    for axis in range(3):
        for line in {tuple(c[i] for i in range(3) if i != axis) for c in cells}:
            coords = sorted({c[axis] for c in cells
                             if tuple(c[i] for i in range(3) if i != axis) == line})
            run = 1
            for a, b in zip(coords, coords[1:]):
                run = run + 1 if b == a + 1 else 1
                best = max(best, run)
    return best


def _flat_pose(cells):
    for m in ROT24:
        c = _drop(_apply(m, cells))
        if any(len({cell[i] for cell in c}) == 1 for i in range(3)):
            return c
    return None


def _kind_2d(pts):
    """平面四格点集 → 2D 形状名（L / T / Z / I / O）。"""
    pts = sorted(set(pts))
    if len(pts) != 4:
        return "平面·%d格" % len(pts)
    us = [p[0] for p in pts]
    vs = [p[1] for p in pts]
    if max(vs) == min(vs):
        return "I·直条"
    if max(us) - min(us) == 1 and max(vs) - min(vs) == 1:
        return "O·方块"
    for swap in (False, True):
        p2 = [(p[1], p[0]) if swap else p for p in pts]
        rows = {}
        for (u, v) in p2:
            rows.setdefault(v, []).append(u)
        for v, row in rows.items():
            if len(row) == 3:
                rest = [q for q in p2 if q[1] != v]
                if len(rest) == 1:
                    return "T·三连+中格" if rest[0][0] == sorted(row)[1] else "L·三连+端格"
    return "Z·交错2+2"


def _planar_kind(cells):
    """平面四连方：找到共面姿态，取平面上的两轴做 2D 判定。"""
    c = _flat_pose(cells)
    ci = [i for i in range(3) if len({cell[i] for cell in c}) == 1][0]
    axes = [i for i in range(3) if i != ci]
    return _kind_2d({(cell[axes[0]], cell[axes[1]]) for cell in c})


def handedness(cells):
    """手性符号：任意但确定（规范形与镜像规范形的字典序比较）。"""
    return 1 if canonical(cells) < mirror_shape(cells) else -1


def _name(cells):
    """计算式具名。字母名仅取几何含义，与实物的对号在拍照贴标签时固定。"""
    if len(cells) == 3:
        return "V·三连折角"
    if _is_straight(cells):
        return "I·直条"
    if describe(cells)["planar"]:
        return _planar_kind(cells)
    if is_chiral(cells):
        return "螺旋-%s（手性件）" % ("A" if handedness(cells) > 0 else "B")
    return "三脚·顶置一格"


SOMA7 = {}
for _i, _cells in enumerate([V_TRICUBE] + sorted(SOMA_TETRA, key=lambda s: (len(s), so2d(likely_pose(s)), s))):
    SOMA7["K%d" % (_i + 1)] = _cells


# ---------------------------------------------------------------- 手性

def chirality_report():
    n_free = len(TETRA_FREE)
    n_mirror = len(TETRA_MIRROR)
    return {
        "tetra_rotation_only": n_free,
        "tetra_with_mirror": n_mirror,
        "chiral_pairs": n_free - n_mirror,
        "tri_rotation_only": len(TRI_FREE),
        "soma_tetra_used": len(SOMA_TETRA),
        "soma_volume": 3 + 4 * len(SOMA_TETRA),
    }


MIRROR_X = ((-1, 0, 0), (0, 1, 0), (0, 0, 1))


def mirror_shape(cells):
    """镜像后在**同一群（24 旋转）**下归一 —— 这样才能与 `canonical()` 直接比。"""
    return canonical(_apply(MIRROR_X, cells), ROT24)


def is_chiral(cells):
    """镜像不在自身旋转轨道里 ⇒ 手性件。"""
    return mirror_shape(cells) not in variants(cells, ROT24)


def chiral_pair_in_soma():
    """索玛 6 个四连方里是否存在互为镜像的两件。"""
    ids = list(SOMA7)
    out = []
    for a in ids:
        for b in ids:
            if a < b and mirror_shape(SOMA7[a]) == canonical(SOMA7[b]):
                out.append((a, b))
    return out


# ---------------------------------------------------------------- 混淆分析

SOMA_NAMES = {k: _name(_drop(v)) for k, v in SOMA7.items()}

# 模型库版本：生成「完整点云 / 件掩膜」时写进 gt.json；改几何或类定义就要升版本。
MODEL_VERSION = 'soma7-1'


def _rotz180(cells):
    """绕 z 轴 180°：x → max_x − x、y → max_y − y（格子已归一，最小值 0）。"""
    mx = max(c[0] for c in cells)
    my = max(c[1] for c in cells)
    return tuple((mx - x, my - y, z) for (x, y, z) in cells)


def yaw_symmetry_deg(cls):
    """该类型在**稳定平放姿态**下绕 z 轴的偏航对称角（0 或 180）。

    180° 旋转后与自身重合 ⇒ 偏航有二义（K5，2026-11-25 自核算结论）。
    对称性用于训练/评测（对称感知的位姿损失与指标），不参与采集。
    """
    cells = likely_pose(SOMA7[cls])
    return 180 if set(_rotz180(cells)) == set(cells) else 0


SYMMETRY_YAW_DEG = {k: yaw_symmetry_deg(k) for k in SOMA7}


def symmetry_rots(cls):
    """该类在稳定平放姿态下的**完整旋转对称群**（ROT24 中把模型映到自身的旋转）。

    返回 4×4 行主序的 9 个数列表（含单位旋转）。6D 位姿的损失/评测要按这个群做对称感知，
    只记偏航会漏掉绕水平轴的 180°（K1/K3/K4/K6）和 K7 的 120°。
    """
    cells = likely_pose(SOMA7[cls])
    out = []
    for m in ROT24:
        if _drop(_apply(m, cells)) == cells:
            out.append([float(m[i][j]) for i in range(3) for j in range(3)])
    return out


SYMMETRY_ROTS = {k: symmetry_rots(k) for k in SOMA7}
def confusion_pairs(include_all_poses=True):
    """两两类别之间「存在顶视 2.5D 完全相同的姿态」的组合。"""
    ids = list(SOMA7)
    sigs = {}
    for k in ids:
        poses = resting_orientations(SOMA7[k]) if include_all_poses else [likely_pose(SOMA7[k])]
        sigs[k] = {so2d(p) for p in poses}
    out = []
    for a, b in itertools.combinations(ids, 2):
        shared = sigs[a] & sigs[b]
        if shared:
            out.append((a, b, shared))
    return out


def unique_in_likely_pose():
    """最可能静止姿态下，7 类的顶视签名是否两两不同。"""
    sig = {k: so2d(likely_pose(v)) for k, v in SOMA7.items()}
    groups = {}
    for k, s in sig.items():
        groups.setdefault(s, []).append(k)
    return {tuple(sorted(v)): s for s, v in groups.items()}


# ---------------------------------------------------------------- 输出

def render_markdown():
    lines = []
    lines.append("| 类 | 计算名 | 立方体 | 平面? | 稳定姿态数 | 支撑面积 | 最可能姿态的足迹 | 高度 |")
    lines.append("|:--:|---|:--:|:--:|:--:|:--:|---|---|")
    for k, cells in SOMA7.items():
        d = describe(cells)
        lp = likely_pose(cells)
        art = "<br>".join("`" + r + "`" for r in ascii_footprint(footprint(lp)))
        lines.append("| %s | %s | %d | %s | %d | %d | %s | %d |" % (
            k, SOMA_NAMES[k], d["n"], "是" if d["planar"] else "否",
            d["stable"], support_area(lp), art, d["height"]))
    return "\n".join(lines)


def main(argv):
    markdown = "--markdown" in argv
    ch = chirality_report()
    if markdown:
        print(render_markdown())
        return 0

    print("== 旋转群 ==")
    print("ROT24 = %d，ROT48 = %d" % (len(ROT24), len(ROT48)))
    print("\n== 手性事实 ==")
    for k, v in ch.items():
        print("  %-22s %s" % (k, v))
    print("\n== 7 类 ==")
    for k, cells in SOMA7.items():
        d = describe(cells)
        lp = likely_pose(cells)
        print("\n[%s] %s" % (k, SOMA_NAMES[k]))
        print("  格子: %s" % (_drop(cells),))
        print("  立方体 %d · %s · 稳定姿态 %d · 支撑 %d 格 · 最高 %d"
              % (d["n"], "平面" if d["planar"] else "非平面", d["stable"],
                 support_area(lp), d["height"]))
        art = ascii_cells(lp)
        for i in range(max(len(art["top"]), len(art["front"]))):
            t = art["top"][i] if i < len(art["top"]) else ""
            f = art["front"][i] if i < len(art["front"]) else ""
            s = art["side"][i] if i < len(art["side"]) else ""
            print("    %-8s %-8s %-8s" % (t, f, s))
    print("\n== 最可能静止姿态下的唯一性 ==")
    groups = unique_in_likely_pose()
    for g in groups:
        print("  %s" % (g,))
    print("  -> %d 组互不相同的签名 / 共 %d 类" % (len(groups), len(SOMA7)))
    print("\n== 手性（逐类） ==")
    for k, cells in SOMA7.items():
        m = mirror_shape(cells)
        twin = [x for x in SOMA7 if canonical(SOMA7[x]) == m and x != k]
        print("  %s: 手性=%s  镜像同族=%s" % (k, "是" if is_chiral(cells) else "否", twin or "无"))
    print("  索玛套件内互为镜像的两件: %s" % (chiral_pair_in_soma() or "无",))

    print("\n== 存在不可区分姿态的类别对 ==")
    pairs = confusion_pairs()
    if not pairs:
        print("  无")
    for a, b, shared in pairs:
        poses_a = [p for p in resting_orientations(SOMA7[a]) if so2d(p) in shared]
        poses_b = [p for p in resting_orientations(SOMA7[b]) if so2d(p) in shared]
        sup = sorted({support_area(p) for p in poses_a + poses_b})
        like = (so2d(likely_pose(SOMA7[a])) in shared) or (so2d(likely_pose(SOMA7[b])) in shared)
        print("  %s vs %s：%d 种签名重合 · 该姿态支撑 %s 格 · 命中「最可能静止姿态」=%s"
              % (a, b, len(shared), sup, "是" if like else "否"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
