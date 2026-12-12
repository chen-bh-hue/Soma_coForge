# Soma_kitplan

索玛积木装配的**离线规划**与**在线选步**源码，属于 Soma-coForge 规划工作空间。

给定目标外形（体素格子），在固定七块积木与场地约束下，枚举可完成的装配方案并收成前缀树；运行时根据到来的零件，在树上选择装到哪一套、走哪一步。关节轨迹不在本模块。

## 目录

```text
Soma_kitplan/
  README.md
  kitplan/
    parts/       零件库（占格、旋转、镜像）
    workspace/   场地
    equipment/   工位容量等
    task/        完成条件（体素任务）
    planning/    离线：填法 → 可行性 → 方案树 → 调姿
    state/       在线：Yard / 来件选步 / 下发给臂的一步动作
```

本提交**不含**仿真评估（容量扫描、篮子供给等）与案例数据、生成物；案例 JSON 与 `output/` 方案树请在本地另行准备。

## 环境

- Python 3.10+（与当前开发环境一致即可）
- 将本目录（`Soma_kitplan`，即包含 `kitplan` 包的那一层）加入 `PYTHONPATH`

PowerShell 示例：

```powershell
cd "...\01 Planning workspace\Soma_kitplan"
$env:PYTHONPATH = (Get-Location).Path
```

## 离线规划

入口：

```text
python -m kitplan
```

启动后输入案例文件路径（需自备，格式与原先 `cases/*.json` 相同：外形名、宽深、对称、27 个目标格子）。

过程概要：

1. 用七块积木的旋转填满目标格子  
2. 倒序拆卸检验：可抽出、夹持与退出路径合法、剩余支撑成立  
3. 可行方案收成前缀树  

输出（默认写到仓库约定的 `output/`，相对项目根由 `kitplan.parts.soma.ROOT` 解析）：

- `<案例名>.json`：方案树（零件、占格、夹取、放入方向、退出路径等）  
- `<案例名>.log`：调用日志  

调姿（来料朝向 → 方案要求的夹持位姿）：

```text
python -m kitplan.planning.regrasp
```

## 在线选步（动态装配）

实现位置：`kitplan/state/`。

- `Yard`：场上半成品与容量  
- `pick_child`：在方案树当前节点的后继里为该零件选型/落点；`local_opt=True` 时偏好放完后可接种类更多的边  
- `on_arrival`：来了一块零件时的决策——能接到某套在制就装（多套可接时更深优先）；否则在容量与开工约束允许时开新套；否则等待  

装配侧走的是**动态**逻辑：不绑死全局零件顺序，只认当前节点合法后继。固定全序对照属于评估仿真，未纳入本目录。

交给执行层的是一步 `Decision` / `Placement`（哪块、占格、夹取格、姿态与进出方向），见 `runtime.py` 与 `execute.py`。

## 模块关系

```text
parts / workspace / equipment / task
                ↓
            planning  →  前缀树（方案 JSON）
                ↑
  现场来件  →  state（Yard + on_arrival）
                ↓
            单步动作  →  控制 / 机械臂
```

## 说明

- 规划只决定装配与夹持几何相关量；关节级运动规划在控制工作空间。  
- 若实测占格与树后继对不上，应退回规划重算，而不是在状态层硬编新填法。  
