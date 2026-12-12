# -*- coding: utf-8 -*-
"""把离线各模块串起来。案例只通过场地文件进入，填法在这里现算。"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from kitplan.equipment.workstation import Workstation
from kitplan.planning.enumerate import enumerate_fillings
from kitplan.planning.feasibility import feasible_build
from kitplan.planning.graph import DependencyGraph, build_graph
from kitplan.planning.plantree import PlanTree
from kitplan.planning.plantree import build_plan_tree as prefix_tree
from kitplan.task.voxel import VoxelTask
from kitplan.workspace.site import Site, load_site


@dataclass
class World:
    site: Site
    task: VoxelTask
    station: Workstation
    graphs: list[DependencyGraph]
    tree: PlanTree
    fillings: int


def _support(graph: DependencyGraph) -> str:
    parts = [f"{name}:{','.join(sorted(deps))}" for name, deps in graph.support.items() if deps]
    return ";".join(parts) if parts else "-"


def build_plan_tree(case_path: Path, trace: Callable[[str], None] | None = None) -> World:
    def say(line: str) -> None:
        if trace is not None:
            trace(line)

    say(f"INFO call load_site path={case_path.as_posix()}")
    site = load_site(case_path)
    say(
        f"INFO return load_site name={site.name} cells={len(site.cells)} "
        f"span={site.span} symmetries={site.symmetries}"
    )
    say(f"INFO call VoxelTask name={site.name} cells={len(site.cells)}")
    task = VoxelTask(site.name, frozenset(site.cells))
    say(f"INFO return VoxelTask name={task.name} height={task.height}")
    say(f"INFO call Workstation name={site.name} arms_in_cell=1")
    station = Workstation(site.name)
    say(f"INFO return Workstation name={station.name} arms_in_cell={station.arms_in_cell}")
    say(f"INFO call enumerate_fillings cells={len(site.cells)}")
    fillings = enumerate_fillings(site.cells)
    say(f"INFO return enumerate_fillings fillings={len(fillings)}")
    sequences = []
    graphs = []
    for index, filling in enumerate(fillings, start=1):
        say(f"INFO call feasible_build index={index} task={task.name} height={task.height}")
        steps = feasible_build(filling, task)
        if steps is None:
            say(f"INFO return feasible_build index={index} result=discard")
            continue
        say(f"INFO return feasible_build index={index} result=keep steps={len(steps)}")
        say(f"INFO call build_graph index={index}")
        graph = build_graph(filling)
        say(f"INFO return build_graph index={index} support={_support(graph)}")
        sequences.append(steps)
        graphs.append(graph)
    say(f"INFO call plantree.build_plan_tree sequences={len(sequences)}")
    tree = prefix_tree(sequences)
    say(f"INFO return plantree.build_plan_tree plans={tree.plans} nodes={tree.root.size()}")
    return World(site, task, station, graphs, tree, len(fillings))
