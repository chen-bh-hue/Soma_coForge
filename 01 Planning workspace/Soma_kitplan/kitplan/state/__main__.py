# -*- coding: utf-8 -*-
"""状态空间入口说明。在线选步请直接调用 API。"""

from __future__ import annotations

import sys


def main() -> int:
    print(
        "kitplan.state：在线装配状态与选步。\n"
        "  核心 API：Yard、on_arrival、pick_child、to_placement\n"
        "  示例：from kitplan.state import Yard, on_arrival\n"
        "离线规划入口：python -m kitplan",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
