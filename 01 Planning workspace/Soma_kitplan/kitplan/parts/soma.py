# -*- coding: utf-8 -*-
"""零件库：七块索玛积木的占格、旋转和镜像。"""

from __future__ import annotations

from itertools import permutations, product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
MODELS = ROOT / "models"

# 七块索玛积木。A、B 是一对镜像，不能靠旋转重合。
PIECES: dict[str, dict] = {
    "V": {
        "name": "V 形角块",
        "cells": 3,
        "cubes": [(0, 0, 0), (1, 0, 0), (0, 1, 0)],
    },
    "L": {
        "name": "L 形",
        "cells": 4,
        "cubes": [(0, 0, 0), (1, 0, 0), (2, 0, 0), (2, 1, 0)],
    },
    "T": {
        "name": "T 形",
        "cells": 4,
        "cubes": [(0, 0, 0), (1, 0, 0), (2, 0, 0), (1, 1, 0)],
    },
    "Z": {
        "name": "Z 形",
        "cells": 4,
        "cubes": [(0, 0, 0), (1, 0, 0), (1, 1, 0), (2, 1, 0)],
    },
    "A": {
        "name": "左旋",
        "cells": 4,
        "cubes": [(0, 0, 0), (1, 0, 0), (1, 1, 0), (1, 1, 1)],
    },
    "B": {
        "name": "右旋",
        "cells": 4,
        "cubes": [(0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 1, 1)],
    },
    "P": {
        "name": "三脚块",
        "cells": 4,
        "cubes": [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)],
    },
}

ORDER = ("V", "L", "T", "Z", "A", "B", "P")


def _det(m: list[list[int]]) -> int:
    return (
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    )


def rotation_matrices() -> list[list[list[int]]]:
    """立方体旋转群，共 24 个，行列式为 +1。"""
    mats = []
    for perm in permutations(range(3)):
        for signs in product((-1, 1), repeat=3):
            mat = [[0, 0, 0] for _ in range(3)]
            for row, axis in enumerate(perm):
                mat[row][axis] = signs[row]
            if _det(mat) == 1:
                mats.append(mat)
    if len(mats) != 24:
        raise RuntimeError(f"旋转矩阵数量应为 24，实际 {len(mats)}")
    return mats


ROTATIONS = rotation_matrices()


def transform_matrices() -> list[list[list[int]]]:
    """立方体的全部旋转与镜像，共 48 个。"""
    mats = []
    for perm in permutations(range(3)):
        for signs in product((-1, 1), repeat=3):
            mat = [[0, 0, 0] for _ in range(3)]
            for row, axis in enumerate(perm):
                mat[row][axis] = signs[row]
            mats.append(mat)
    if len(mats) != 48:
        raise RuntimeError(f"旋转与镜像合计应为 48，实际 {len(mats)}")
    return mats


TRANSFORMS = transform_matrices()


def _apply(mat: list[list[int]], p: tuple[int, int, int]) -> tuple[int, int, int]:
    return (
        mat[0][0] * p[0] + mat[0][1] * p[1] + mat[0][2] * p[2],
        mat[1][0] * p[0] + mat[1][1] * p[1] + mat[1][2] * p[2],
        mat[2][0] * p[0] + mat[2][1] * p[1] + mat[2][2] * p[2],
    )


def _relabel(name: str, swap_chiral: bool) -> str:
    """镜像会把左旋和右旋对调，其余五块的镜像可以靠旋转重合。"""
    if not swap_chiral:
        return name
    if name == "A":
        return "B"
    if name == "B":
        return "A"
    return name

def _connected(cubes: list[tuple[int, int, int]]) -> bool:
    remaining = set(cubes)
    stack = [cubes[0]]
    seen = {cubes[0]}
    while stack:
        x, y, z = stack.pop()
        for n in (
            (x + 1, y, z),
            (x - 1, y, z),
            (x, y + 1, z),
            (x, y - 1, z),
            (x, y, z + 1),
            (x, y, z - 1),
        ):
            if n in remaining and n not in seen:
                seen.add(n)
                stack.append(n)
    return len(seen) == len(remaining)


def validate_pieces() -> None:
    total = 0
    for name in ORDER:
        cubes = PIECES[name]["cubes"]
        if len(cubes) != PIECES[name]["cells"]:
            raise RuntimeError(f"{name} 格子数与定义不符")
        if len(set(cubes)) != len(cubes):
            raise RuntimeError(f"{name} 有重复格子")
        if not _connected(cubes):
            raise RuntimeError(f"{name} 不是面相连的一块")
        total += len(cubes)
    if total != 27:
        raise RuntimeError(f"七块合计应为 27 格，实际 {total}")
    # A 不能旋成 B
    a_shapes = _orientations(PIECES["A"]["cubes"])
    b0 = tuple(sorted(PIECES["B"]["cubes"]))
    if b0 in a_shapes:
        raise RuntimeError("A 与 B 应是一对不能靠旋转重合的镜像")


def _orientations(cubes: list[tuple[int, int, int]]) -> set[tuple]:
    found = set()
    for mat in ROTATIONS:
        rotated = [_apply(mat, p) for p in cubes]
        mins = [min(p[i] for p in rotated) for i in range(3)]
        base = tuple(sorted((p[0] - mins[0], p[1] - mins[1], p[2] - mins[2]) for p in rotated))
        found.add(base)
    return found


def write_obj(path: Path, cubes: list[tuple[int, int, int]]) -> None:
    """把一块积木写成单位立方体网格。"""
    verts: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int]] = []
    for x, y, z in cubes:
        base = len(verts)
        for dz, dy, dx in product((0, 1), repeat=3):
            verts.append((x + dx, y + dy, z + dz))
        # 每个单位立方体 8 个顶点，按 (dx,dy,dz) 的二进制顺序 0..7
        # product((0,1)) 的顺序是 dz, dy, dx 变化，重新按 dx+2dy+4dz 排
        corner = {}
        i0 = base
        for dz, dy, dx in product((0, 1), repeat=3):
            corner[(dx, dy, dz)] = i0
            i0 += 1
        quads = [
            ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)),
            ((0, 0, 1), (0, 1, 1), (1, 1, 1), (1, 0, 1)),
            ((0, 0, 0), (0, 0, 1), (1, 0, 1), (1, 0, 0)),
            ((0, 1, 0), (1, 1, 0), (1, 1, 1), (0, 1, 1)),
            ((0, 0, 0), (0, 1, 0), (0, 1, 1), (0, 0, 1)),
            ((1, 0, 0), (1, 0, 1), (1, 1, 1), (1, 1, 0)),
        ]
        for a, b, c, d in quads:
            faces.append((corner[a], corner[b], corner[c]))
            faces.append((corner[a], corner[c], corner[d]))
    with path.open("w", encoding="utf-8") as f:
        f.write(f"# {path.stem}\n")
        for v in verts:
            f.write(f"v {v[0]} {v[1]} {v[2]}\n")
        for a, b, c in faces:
            f.write(f"f {a + 1} {b + 1} {c + 1}\n")


