# -*- coding: utf-8 -*-
"""场地。格子和对称都来自案例数据，不写死某一种外形。"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from kitplan.parts.catalog import Cell
from kitplan.parts.soma import ROOT, _relabel


@dataclass(frozen=True)
class Site:
    name: str
    cells: tuple[Cell, ...]
    span: tuple[int, int]
    symmetries: tuple[tuple[str, bool], ...]
    solutions: Path | None = None

    @property
    def index(self) -> dict[Cell, int]:
        return {cell: i for i, cell in enumerate(self.cells)}

    def map_cell(self, cell: Cell, kind: str) -> Cell:
        x, y, z = cell
        width, depth = self.span
        if kind == "id":
            return cell
        if kind == "x":
            return (width - 1 - x, y, z)
        if kind == "y":
            return (x, depth - 1 - y, z)
        if kind == "half":
            return (width - 1 - x, depth - 1 - y, z)
        raise KeyError(kind)

    def apply(self, grid: tuple[str, ...], kind: str, swap: bool) -> tuple[str, ...]:
        by_cell = {cell: grid[i] for i, cell in enumerate(self.cells)}
        turned = [""] * len(self.cells)
        for cell, name in by_cell.items():
            mapped = self.map_cell(cell, kind)
            turned[self.index[mapped]] = _relabel(name, swap)
        return tuple(turned)


def load_site(path: Path) -> Site:
    raw = json.loads(path.read_text(encoding="utf-8"))
    cells = tuple(tuple(cell) for cell in raw["cells"])
    symmetries = tuple((item["kind"], item["swap_chiral"]) for item in raw["symmetries"])
    solutions = None
    if "solutions" in raw:
        solutions = Path(raw["solutions"])
        if not solutions.is_absolute():
            solutions = ROOT / solutions
    return Site(
        raw["name"],
        cells,
        (raw["span"][0], raw["span"][1]),
        symmetries,
        solutions,
    )
