# -*- coding: utf-8 -*-
"""python -m kitplan

启动后询问目标文件地址。函数调用写入 output/<案例名>.log，方案树写入 output/<案例名>.json。
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from kitplan.parts.soma import ROOT
from kitplan.planning.export import OUTPUT, write_plan_tree
from kitplan.planning.pipeline import build_plan_tree


def _ask_case() -> Path:
    print("索玛装配规划")
    print("函数调用写入 output 下的日志，方案树写入同名的 json。")
    while True:
        raw = input("目标文件地址: ").strip().strip('"').strip("'")
        if not raw:
            print("请输入案例文件的路径。")
            continue
        path = Path(raw)
        if not path.is_file():
            other = ROOT / raw
            if other.is_file():
                path = other
            else:
                print(f"找不到文件: {raw}")
                continue
        return path


def main() -> None:
    case = _ask_case()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    log_path = OUTPUT / f"{case.stem}.log"
    with log_path.open("w", encoding="utf-8") as log_file:

        def trace(message: str) -> None:
            stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            log_file.write(f"{stamp} {message}\n")
            log_file.flush()

        world = build_plan_tree(case, trace=trace)
        trace(
            f"INFO call write_plan_tree name={world.task.name} source={case.as_posix()} "
            f"fillings={world.fillings} plans={world.tree.plans}"
        )
        written = write_plan_tree(world, case)
        trace(f"INFO return write_plan_tree path={written}")
    print(f"日志 {log_path}")
    print(f"方案 {written}")
    print(f"填法 {world.fillings}，方案 {world.tree.plans}，节点 {world.tree.root.size()}")


if __name__ == "__main__":
    main()
