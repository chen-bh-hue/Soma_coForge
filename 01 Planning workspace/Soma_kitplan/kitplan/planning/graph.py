# -*- coding: utf-8 -*-
"""一张填法上的硬关系：支撑依赖，以及谁挡住了谁的向上通道。"""

from __future__ import annotations

from dataclasses import dataclass

from kitplan.parts.soma import ORDER

from kitplan.planning.filling import Filling


@dataclass(frozen=True)
class DependencyGraph:
    """support[name] 是托住它的零件。blocks[name] 是正上方挡住它抽出的零件。"""

    support: dict[str, frozenset[str]]
    blocks: dict[str, frozenset[str]]

    def level(self, name: str) -> int:
        if not self.support[name]:
            return 1
        return 1 + max(self.level(other) for other in self.support[name])


def build_graph(filling: Filling) -> DependencyGraph:
    cells = {name: filling.cells_of(name) for name in ORDER}
    support = {name: set() for name in ORDER}
    blocks = {name: set() for name in ORDER}
    for name, cubes in cells.items():
        for x, y, z in cubes:
            if z == 0:
                continue
            below = (x, y, z - 1)
            for other, other_cells in cells.items():
                if other != name and below in other_cells:
                    support[name].add(other)
                    blocks[other].add(name)
    return DependencyGraph(
        {name: frozenset(deps) for name, deps in support.items()},
        {name: frozenset(deps) for name, deps in blocks.items()},
    )
