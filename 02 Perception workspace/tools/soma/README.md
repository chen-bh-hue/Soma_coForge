# 索玛积木几何（离线枚举）

> 2026-11-20 起。**类别表与可分性结论全部由枚举计算得出，不靠记忆**；`tests/soma/test_pieces.py` 守门。
> 测试与 fixtures 自 2026-11-23 起在 `tests/soma/`（不在本目录）。

## 文件

| 文件 | 内容 | 依赖 |
|---|---|---|
| `pieces.py` | 24 旋转群、多连方枚举、索玛 7 类、稳定姿态、顶视 2.5D 签名、手性判定、混淆分析 | 仅标准库 |
| `classify.py` | 2.5D 分类器（平面→网格→集合比对+IoU），纯计算；输出 **类别 + 每格位置**（C11）+ **边长自估**（C12） | numpy |
| `eval_dir.py` | 对一批采集帧跑分类并统计准确率/拒绝/错判 | numpy + cv2 |
| `tag_gt.py` | **C13**：块顶 AprilTag → 相机系位姿 + 抹除掩膜 + `gt.json`（帧约定与字段见 `docs/reference/课题/C13-采集与真值口径.md`） | numpy + cv2（aruco） |
| `cloud.py` | 深度反投影 / 桌面平面 / 件掩膜 / 完整形状点云（几何小工具，无 ROS） | numpy + cv2 |
| `export_view.py` | **C13 派生数据**：每视角点云（无颜色）+ 件掩膜 + 完整点云 + `quality.json` → `<view>/derived/` | numpy + cv2 |
| `make_split.py` | **切分与 L1 封存**：`manifest.json` → `split.json`（两档光照同侧、SHA256 封存） | 仅标准库 |
| `install_calib.py` | **C14 安装标定**：单块帧 → `T_piece_tag`（顶/底面 tag）→ `installs.json`；校验 = 足迹 IoU ≥0.80 + 3D 残差中位 ≤2 mm + tag 重投影 | numpy + cv2（scipy 可选） |

## 测试（在 `tests/soma/`）

| 文件 | 内容 | 依赖 |
|---|---|---|
| `test_classify.py` | 用实拍 fixtures 做回归（4 例 + 拒绝行为） | numpy |
| `test_position.py` | **C11 位置判据**：每格中心 vs 该格实测质心 ≤ 5 mm、格间距、层高自洽 | numpy + cv2 |
| `test_cube.py` | **C12 边长判据**：真实帧（真值 E1 实测 28.95 mm）+ 合成 4 档（15/20/30/40）×5 次，误差 ≤ 1 mm | numpy + cv2 |
| `test_pieces.py` | 离线单测（裸 `assert`，无 pytest） | 仅标准库 |
| `test_tag_gt.py` | **C13 判据**：合成 tag 场景 → 位置 ≤1.5 mm / 偏航 ≤1°、多 tag 同框、掩膜抹除、gt.json 落盘、10 摆位循环 | numpy + cv2（aruco） |
| `test_export.py` | **P1 判据**：反投影/桌面平面/件掩膜/完整点云；导出工具（verified 出掩膜、未标定跳过） | numpy + cv2 |
| `test_split.py` | **P0 判据**：自动/显式切分、光照同侧、L1 封存与 `--force` | 仅标准库 |
| `test_install_calib.py` | **C14 判据**：合成块掩膜 → 原点 ≤2 mm、旋转 ≤1°、投影 IoU ≥0.99（7 类顶面 + K2/K7 底面） | numpy + cv2 |
| `fixtures/` | 4 张实拍深度帧（各 23 KB）+ 2 张 36h11 tag 模块图（8×8 px）——冻结的回归基线 | — |

## 用法

```bash
python3 tools/soma/pieces.py              # 打印 7 类 + 手性 + 混淆对
python3 tools/soma/pieces.py --markdown   # 输出 markdown 表（写文档用）
python3 tests/soma/test_pieces.py         # 单测（仅标准库）
python3 tests/soma/test_classify.py       # fixtures 分类回归
python3 tests/soma/test_position.py       # C11 位置判据（约 30 s）
python3 tests/soma/test_cube.py           # C12 边长判据（真实帧 + 合成 4 档，约 1 min）
python3 tools/soma/eval_dir.py            # 对整批采集帧统计准确率
python3 tools/soma/export_view.py <场次目录>    # 派生点云 / 件掩膜 / 完整点云
python3 tools/soma/make_split.py <场次目录> --val-per-class 2   # 切分 + L1 封存
python3 tools/soma/install_calib.py <视角目录> --class K4 --face top --write  # C14 安装标定
```

## 输出（`identify` 返回的 dict）

```json
{"class": ["K5"], "look": ["..."], "cells": [[0,1,1],[1,0,1],[1,1,1],[2,0,1]],
 "n_cells": 4,
 "objects": [{"cell": [0,1], "level": 1, "center_cam_m": [0.0500, -0.0187, 0.2744], "top_mm": 29.1}],
 "iou": 0.935, "plane_res_mm": 0.72, "table_tilt_deg": 12.7, "yaw_deg": 46.0, "area_cm2": 35.6}
```

- `objects[*].center_cam_m` = **该格顶面中心**（相机系，米），抓取用这个点；`level` = 该列高度层数。
- **拒判帧（`class` 空）不给 `objects`** ⇒ 上层不会拿到没判出类别的坐标去抓。
- `debug=True` 时每格多一个 `obs_center_cam_m`（该格实测点质心），只给 `test_position.py` 用；另给 `cube_info`（边长候选与取舍）。
- `cube_mm` = 该帧估出的立方体边长（C12）；**`cube_src` 必须一起看**：`estimate` 才是估计值，`prior` = 层结构不可读、回退到 30 mm 先验（尺寸未知时应拒用），`given` = 调用方指定。

## 已定的计算结论（改动这里的定义 ⇒ 文档结论要跟着改）

- 四连方：只允许旋转 **8 种**，含镜像 **7 种** ⇒ 恰好 **1 对镜像件**。
- 索玛 7 类 = 1 个三连折角 + 6 个四连方（去掉直条 `I` 与方块 `O`），总体积 **27**。
- **套件内两件互为镜像**（`K4` / `K6`）⇒ 手性区分是真实需求，不是理论洁癖。
- 最可能静止姿态下 7 类顶视签名**两两不同**；4 组混淆姿态**全部为单格支撑**（不稳定），已写成断言。
- **网格对齐不能只用轮廓 IoU**：IoU 不约束「1 层→2 层」的内部台阶，一个格会骑在台阶上（中位高 40 mm、层号算错、位置偏半格）。打分必须加「格内高度离散度」惩罚（`score = iou − 0.5·hdev/CUBE`）。
- **位置判据（C11）**：17 个可判帧、每格中心 vs 该格实测质心**最大 4.38 mm**（判据 ≤5 mm）；格间距与层高自洽。偏大的那几格都是**紧挨高柱、被自遮挡**的格，其「实测质心」本身被可见面积拉偏 ⇒ 这个判据偏保守。

- **边长自估（C12）**：不写死 30 mm。用两条几何事实反推——① 每根柱顶面高度 = 整数 × 边长；② 足迹面积 = 格数 × 边长²，格数 ∈ {2,3,4}。候选只有「最高层 ÷ k，k=1..4」，倍数歧义（30 / 15 / 10）由「总立方体数 ∈ {3,4,5}」与**模型精确匹配**裁决。实测：真实 30 mm 帧 17/17 误差 ≤ 0.45 mm；合成 4 档 20/20 误差 0.00 mm。
- **高度窗口随档位放宽**：旧值 90 mm 是按 30 mm×3 层写死的，40 mm 档三层 = 120 mm 会被截断（实测整层丢失）；现取 150 mm。

- **tag 角点必须用 AprilTag 专用细化**：同一批合成帧，位置误差 NONE 4.3 mm / SUBPIX 2.4 mm / `CORNER_REFINE_APRILTAG` **0.3 mm**。
  20 mm tag、265 mm 距离下位姿 **0.06–0.64 mm / 偏航 <0.3°**；16 mm 会掉到 1–3 mm。见 `tag_gt.py` 模块说明。

## 与其它模块的关系

- `docs/plans/C0-类别表与分类路线.md`：类别表、数据集口径、路线建议（消费本目录的计算结果）。
- C2a/C2b 的几何先验（每类的立方体并集、稳定姿态、足迹）应**直接从本目录取**，不要另写一份。
- 实物对号（哪个实物件 = K?）在采集时用照片固定，写 `piece-map.md`，不要把字母名写死进代码。
