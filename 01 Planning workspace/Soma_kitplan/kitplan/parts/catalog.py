# -*- coding: utf-8 -*-
"""零件空间：种类、占格、质心。不记录这块现在在不在场上。"""

from __future__ import annotations

from kitplan.parts.soma import ORDER, PIECES

Cell = tuple[int, int, int]

Cell = tuple[int, int, int]


def center_of_mass(cells: frozenset[Cell]) -> tuple[float, float, float]:
    n = len(cells)
    return (
        sum(c[0] for c in cells) / n,
        sum(c[1] for c in cells) / n,
        sum(c[2] for c in cells) / n,
    )


def part_names() -> tuple[str, ...]:
    return ORDER


def describe(name: str) -> str:
    return PIECES[name]["name"]
