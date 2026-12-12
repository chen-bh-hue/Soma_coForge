# -*- coding: utf-8 -*-
"""把零件库填进任意场地格子。不依赖事先算好的填法文件。"""

from __future__ import annotations

from kitplan.parts.catalog import Cell
from kitplan.parts.soma import ORDER, PIECES, ROTATIONS, _apply
from kitplan.planning.filling import Filling


def _placements(cubes: list[tuple[int, int, int]], index: dict[Cell, int]) -> list[frozenset[Cell]]:
    found: dict[frozenset[Cell], None] = {}
    for mat in ROTATIONS:
        rotated = [_apply(mat, point) for point in cubes]
        anchor = rotated[0]
        for target in index:
            shift = (
                target[0] - anchor[0],
                target[1] - anchor[1],
                target[2] - anchor[2],
            )
            placed: list[Cell] = []
            ok = True
            for x, y, z in rotated:
                cell = (x + shift[0], y + shift[1], z + shift[2])
                if cell not in index:
                    ok = False
                    break
                placed.append(cell)
            if ok:
                found[frozenset(placed)] = None
    return list(found)


def enumerate_fillings(cells: tuple[Cell, ...]) -> list[Filling]:
    index = {cell: i for i, cell in enumerate(cells)}
    options = {
        name: _placements(list(PIECES[name]["cubes"]), index) for name in ORDER
    }
    sequence = sorted(ORDER, key=lambda name: len(options[name]))
    found: list[Filling] = []
    chosen: dict[str, frozenset[Cell]] = {}

    def covers(pose: frozenset[Cell], occupied: set[Cell]) -> bool:
        return pose.isdisjoint(occupied)

    def rec(i: int, occupied: set[Cell]) -> None:
        if i == len(sequence):
            found.append(Filling(dict(chosen)))
            return
        name = sequence[i]
        for pose in options[name]:
            if not covers(pose, occupied):
                continue
            chosen[name] = pose
            rec(i + 1, occupied | pose)
            del chosen[name]

    rec(0, set())
    return found
