# -*- coding: utf-8 -*-
"""方案集：能做完的建造顺序收成一棵前缀树。"""

from __future__ import annotations

from dataclasses import dataclass, field

from kitplan.planning.feasibility import BuildStep
from kitplan.parts.catalog import Cell
from kitplan.planning.score import worst_grasp


PoseKey = tuple[str, frozenset[Cell]]


@dataclass
class PlanNode:
    children: dict[PoseKey, PlanNode] = field(default_factory=dict)
    steps: dict[PoseKey, BuildStep] = field(default_factory=dict)
    completions: int = 0

    def leaves(self) -> int:
        if not self.children:
            return 1
        return sum(child.leaves() for child in self.children.values())

    def size(self) -> int:
        return 1 + sum(child.size() for child in self.children.values())


@dataclass
class PlanTree:
    root: PlanNode
    plans: int
    scores: list[int]

    def next_parts(self, node: PlanNode | None = None) -> dict[str, list[PoseKey]]:
        node = self.root if node is None else node
        found: dict[str, list[PoseKey]] = {}
        for key in node.children:
            found.setdefault(key[0], []).append(key)
        return found


def build_plan_tree(sequences: list[list[BuildStep]]) -> PlanTree:
    root = PlanNode()
    scores: list[int] = []
    for steps in sequences:
        node = root
        node.completions += 1
        for step in steps:
            key = (step.part, step.cells)
            child = node.children.get(key)
            if child is None:
                child = PlanNode()
                node.children[key] = child
                node.steps[key] = step
            node = child
            node.completions += 1
        scores.append(worst_grasp(steps))
    return PlanTree(root, len(sequences), scores)
