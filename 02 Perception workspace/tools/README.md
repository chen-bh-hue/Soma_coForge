# tools — 离线工具

> 用途：纯计算 / 离线回放用的 Python 工具，不依赖 ROS；车端节点靠相对路径引用它们。
> 读者：改算法、跑离线回归的人。更新时机：新增工具模块时。

| 目录 / 文件 | 管什么 | 状态 |
|---|---|---|
| [`soma/`](soma/README.md) | 索玛 7 类几何枚举、2.5D 分类、批量评测、块顶 tag 真值 | 现役 |
| [`arm_kinematics/`](arm_kinematics/README.md) | JetArm 5-DoF 解析 FK/IK、实机标定、抓取动作序列 | 现役 |
| [`session_inject_audit.py`](session_inject_audit.py) | 会话指令注入审计：体积、变体、溢出三判据 | 现役 |

- `soma/` 与 `scripts/veh/vision/`、`arm_kinematics/` 与 `scripts/veh/arm/` 必须保持仓库相对结构，部署脚本按此拷贝。
- 测试不在本目录：`tests/<模块>/`。
