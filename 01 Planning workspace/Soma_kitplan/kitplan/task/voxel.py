# -*- coding: utf-8 -*-
"""任务空间：做成什么样算完。现在只接体素轮廓。"""

from __future__ import annotations

from dataclasses import dataclass

from kitplan.parts.catalog import Cell


@dataclass(frozen=True)
class VoxelTask:
    name: str
    cells: frozenset[Cell]

    @property
    def height(self) -> int:
        return max(cell[2] for cell in self.cells) + 1

    def complete(self, occupied: set[Cell]) -> bool:
        return self.cells <= occupied
