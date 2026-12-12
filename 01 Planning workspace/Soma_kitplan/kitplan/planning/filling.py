# -*- coding: utf-8 -*-
"""一种填法：每个零件在这个任务里的占格。格子顺序由场地给出。"""

from __future__ import annotations

import json
from dataclasses import dataclass

from kitplan.parts.catalog import Cell
from kitplan.parts.soma import ORDER
from kitplan.task.voxel import VoxelTask
from kitplan.workspace.site import Site


@dataclass(frozen=True)
class Filling:
    poses: dict[str, frozenset[Cell]]

    def cells_of(self, name: str) -> frozenset[Cell]:
        return self.poses[name]


def filling_from_grid(grid: tuple[str, ...], shape: tuple[Cell, ...]) -> Filling:
    buckets: dict[str, set[Cell]] = {name: set() for name in ORDER}
    for cell, name in zip(shape, grid):
        buckets[name].add(cell)
    return Filling({name: frozenset(cells) for name, cells in buckets.items()})


def load_grids(site: Site) -> tuple[VoxelTask, list[tuple[str, ...]]]:
    raw = json.loads(site.solutions.read_text(encoding="utf-8"))
    bases: list[tuple[str, ...]] = []
    for item in raw["solutions"]:
        grid = [""] * len(site.cells)
        for name, cells in item["pieces"].items():
            for x, y, z in cells:
                grid[site.index[(x, y, z)]] = name
        bases.append(tuple(grid))
    seen: set[tuple[str, ...]] = set()
    grids: list[tuple[str, ...]] = []
    for grid in bases:
        for kind, swap in site.symmetries:
            image = site.apply(grid, kind, swap)
            if image not in seen:
                seen.add(image)
                grids.append(image)
    return VoxelTask(site.name, frozenset(site.cells)), grids
