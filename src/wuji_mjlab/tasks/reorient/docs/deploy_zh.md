# 方块翻转 · 部署

[English](deploy.md) · [任务首页](../README_zh.md) · [硬件搭建](setup_zh.md) · [训练](train_zh.md) · [部署](deploy_zh.md)

所有命令均在**仓库根目录**运行。硬件与打印资源见 [硬件搭建](setup_zh.md)，训练与导出见 [训练](train_zh.md)。

**启动顺序：先启动相机观测，确认方块位姿有效，再启动策略。可选镜像窗口由独立进程运行。** 命令见[启动相机与策略](#启动相机与策略)。

## 策略模型下载

| 策略 | 下载链接 | 包内位置 |
|---|---|---|
| WUJI Hand 1 · Reorient | [合并资源包](https://github.com/wuji-technology/wuji-mjlab/releases/download/v2026.12.25/wuji-mjlab-v2026.12.25-assets.zip) | `reorient/checkpoints/hand1/` |
| WUJI Hand 2 · Reorient | [合并资源包](https://github.com/wuji-technology/wuji-mjlab/releases/download/v2026.12.25/wuji-mjlab-v2026.12.25-assets.zip) | `reorient/checkpoints/hand2/` |

策略推理使用 **numpy + onnxruntime**，部署时不导入 torch/mjlab。
GRU 部署另外使用 MuJoCo 的 CPU 正运动学检测掉块清状态事件，不推进仿真、
不打开窗口。同一份部署目录通过 `--gen {1,2}` 同时支持 WUJI Hand 1 和 WUJI Hand 2：

| | gen1（`wuji_hand`） | gen2（手套模型） |
|---|---|---|
| 驱动 | `wujihandpy` | `wuji_sdk` |

Gen2 渲染与模型校验使用 PyPI 包 [wuji-hand2-2-description](https://pypi.org/project/wuji-hand2-2-description/2026.12.21/) 中的已发布手套 MJCF
`mjcf/right_with_glove.xml`，与转笔使用的相同。
新导出的 WUJI Hand 2 策略必须来自 50 Hz 手套任务，详见[导出 ONNX](train_zh.md#导出-onnx)。

策略权重与源码分开提供，资源包入口： [`wuji-mjlab` release `v2026.12.25`](https://github.com/wuji-technology/wuji-mjlab/releases/tag/v2026.12.25)。

**WUJI Hand 2 部署以 MIT_V2 驱动手，并从策略的 `config.json` 读取增益与力矩上限。** 缺少这些字段的 WUJI Hand 2 策略会被拒绝；请使用本 release 资源包中的策略，或用本 release 的代码训练并导出你自己的策略。

**跑 `--gen 1` 需要已发布的 gen1 策略——它未随本仓提交，见下文[策略](#策略不纳入-git-追踪)一节。**

## 架构：3 个 ZMQ 进程

```
终端 1（观测）：     cube_world_observer.py  --preview
                          相机 -> AprilTag/ArUco PnP -> 方块位姿
                          发布到 ZMQ:5555（默认值）

终端 2（控制）：  run_policy.py --gen N --hand H
                          方块位姿（默认 5555）-> obs[69*history_len] -> ONNX -> action[20]
                          -> 插值关节目标 -> 手部驱动
                          发布目标四元数到 ZMQ:5556（默认值），关节到
                          ZMQ:5557（默认值）

终端 3（可选）：   render_viewer.py --gen N --hand H
                          订阅默认端口 5555（方块）、5556（目标）、
                          5557（关节）
                          显示 MuJoCo 镜像场景；仅负责可视化，
                          不运行策略或控制硬件
```

实际端口统一取自 `config/control.yaml` 的 `zmq` 段，三个进程都跟随。

终端 3 是可选的，纯粹是一个可视化镜像；闭环由 终端 1 + 2
构成（相机 -> 策略 -> 手）。

`config/camera.yaml` 的 `fast_roi` 和 `config/control.yaml` 的 `goal.timeout_s`
只是默认值，请按实际装置调整；`fast_roi` 用观测程序的交互式选择器框选，见[相机安装](setup_zh.md#52-相机安装)。
`play-real` 读取控制设置，不读取相机文件；它消费观测进程已标定好的
标签坐标系位姿。

## 安装

单一 pixi 环境 `reorient-deploy`（覆盖WUJI Hand 1 和 WUJI Hand 2）：

```bash
pixi install -e reorient-deploy
```

环境对主机有 glibc 下限，另有一个依赖根本不在 PyPI 上：

- **主机 glibc ≥ 2.34**（如 Ubuntu 22.04+）：与 `pixi.toml` 的工作区平台约束一致。
- **Hikvision MVS 相机 SDK**（`MvImport`）是厂商安装包，不在 PyPI 上。
  请从 https://www.hikrobotics.com 安装。它只在
  `cube_world_observer.py` / `camera_calibrate.py`（相机路径）时需要——
  `play-real -- --mock` 不需要它。

各代手的前提：

- **WUJI Hand 2** 最低要求主控与关节固件均为 **3.1.0 或更高**，推荐升级至最新固件
  **3.3.1**（`3.3.0+`），以匹配 `wuji_sdk` 2026.12.21（由 `reorient-deploy` 环境钉住）
  与本版固件力矩上限。固件低于 3.1.0 时连接阶段即被拒绝；请按
  [WUJI Hand Upgrader 升级说明](https://docs.wuji.tech/docs/en/wuji-hand-upgrader/latest/upgrade)升级。
- **WUJI Hand 1** 从 `wuji-description` 子模块读取模型，该子模块默认不拉取。运行任何
  `--gen 1` 命令之前（包括 [端到端验证](#wuji-hand-1-端到端验证)），先执行
  `git submodule update --init src/wuji_mjlab/assets/robots/wuji-description`。

## 启动相机与策略

策略/手部脚本接收 `--gen {1,2}`（默认 2）
和 `--hand right`。相机观测程序（`vision`）与代际无关（无 `--gen`）。

先下载并解压[合并资源包](https://github.com/wuji-technology/wuji-mjlab/releases/download/v2026.12.25/wuji-mjlab-v2026.12.25-assets.zip)。每代手使用各自目录中的 `policy.onnx` 与 `config.json`，保持两者在同一目录；不要混用。已按硬件搭建文档解压本版本时可跳过下载。

```bash
# 方式 A：GitHub CLI
gh release download v2026.12.25 --repo wuji-technology/wuji-mjlab --pattern 'wuji-mjlab-v2026.12.25-assets.zip'

# 方式 B：curl（无需登录 GitHub）
curl -fLO https://github.com/wuji-technology/wuji-mjlab/releases/download/v2026.12.25/wuji-mjlab-v2026.12.25-assets.zip

unzip wuji-mjlab-v2026.12.25-assets.zip
if [ -e release-assets ]; then mv release-assets "release-assets.bak-$(date +%Y%m%d%H%M%S)"; fi
mv -T wuji-mjlab-v2026.12.25-assets release-assets
```

### 1. 启动相机观测

```bash
pixi run -e reorient-deploy vision

# 使用自定义方块标签配置
pixi run -e reorient-deploy vision -- --cube path/to/cube_tags.json

```

### 2. 启动策略控制

WUJI Hand 2 只在 `wuji_sdk` 的 MIT_V2 控制模式下运行，最低要求主控与关节固件均为
3.1.0 或更高，推荐升级至 3.3.1（`3.3.0+`），升级说明见[安装](#安装)。连接后，`play-real` 先检查固件版本，低于
3.1.0 就报错退出并提示升级；随后把手切到 MIT_V2，写入逐关节的刚度、阻尼与力矩上限，
逐项读回核对，全部一致才给手上电。

这些数值取自 ONNX 策略旁边的 `config.json`（`<name>.onnx.config.json`，或同目录下的
普通 `config.json`）。每个键是 20 个数的列表，顺序与该文件的 `joint_order` 一致：

| 键 | 单位 |
|---|---|
| `kp_nm_per_rad` | N·m/rad |
| `kd_nm_s_per_rad` | N·m·s/rad |
| `torque_limit_nm` | N·m |

策略缺少三个键中的任何一个，都会在创建驱动前被拒绝，
并提示使用本 release 资源包中的策略，或用本 release 的代码训练并导出你自己的策略。`--verbose` 会打印逐关节的刚度、阻尼与力矩上限。
`--effort-limit`（单位 A）只用于 WUJI Hand 1；与 `--gen 2` 同用会报错。

```bash
pixi run -e reorient-deploy play-real -- --gen 2 --hand right \
  --ckpt release-assets/reorient/checkpoints/hand2/policy.onnx
# 或者，无硬件（仍订阅 ZMQ:5555 上的实时视觉观测）：
pixi run -e reorient-deploy play-real -- --gen 2 --hand right --mock \
  --ckpt release-assets/reorient/checkpoints/hand2/policy.onnx
# 或者，无相机且无硬件的端到端链路冒烟：
pixi run -e reorient-deploy play-real -- --gen 2 --hand right --mock --mock-cube \
  --ckpt release-assets/reorient/checkpoints/hand2/policy.onnx
```

`--mock-cube` 仅允许与 `--mock` 同时开启（不带 `--mock` 会直接报错拒绝，避免合成位姿驱动真机）。该模式在腕部标签坐标系下合成掌内慢旋方块位姿喂入 `ObsAssembler`，并通过 ZMQ 发布，方便在无相机、无手部硬件时校验观测、ONNX 推理与 ZMQ 链路。

每次运行都会在退出时保存逐拍日志（观测、动作、目标、编码器、方块位姿、目标姿态），
并在启动时打印路径：
`/tmp/wuji-reorient-deploy/<YYYYMMDD>/<YYYYMMDD-HHMMSS>_<sn>_<hand>_<run>-<sha256 prefix>.npz`。
`<sn>` 是手的序列号（`--mock` 时为 `mock`，自动连接时为 `auto`），`<run>` 是存放
`policy.onnx` 的目录名，`<sha256 prefix>` 是它的 SHA-256 前 8 位。`WUJI_REORIENT_LOG_DIR` 可替换
`/tmp/wuji-reorient-deploy`，`--log-npz PATH.npz` 指定文件，`--no-log` 不记录。日志不会被
覆盖：文件名已被占用时追加 `-2`、`-3`……（`--log-npz` 指定的路径被占用时追加
`-YYYYMMDD-HHMMSS`）。

### 3. 可选镜像窗口

```bash
pixi run -e reorient-deploy render -- --gen 2 --hand right
```

镜像窗口默认启用高质量渲染（多光源柔光箱、浅银灰细格地面，并隐藏碰撞壳与调试坐标轴）。若在低配或核显机器上遇到性能问题，或需要查看调试坐标轴/碰撞壳排查标定对齐，可附加 `--no-hq-render` 切回原始低负载调试渲染。

### 其他工具

```bash
# 让手平滑回到默认抓握姿态
# （--ckpt 默认是 deploy/reorient/policies/policy_hand{gen}_{hand}.onnx；WUJI Hand 2 的保持增益
# 与力矩上限来自该策略的 config.json；WUJI Hand 1（--gen 1）不可传 --ckpt，传了会报错）
pixi run -e reorient-deploy home -- --gen 2 --hand right --ckpt release-assets/reorient/checkpoints/hand2/policy.onnx

# 离线预检：依赖、SDK、策略 IO；WUJI Hand 2 另检查三个增益字段
# （--ckpt 必填——它校验你即将部署的那个 ONNX；check 不会连接手）
pixi run -e reorient-deploy check -- --gen 2 --hand right --ckpt release-assets/reorient/checkpoints/hand2/policy.onnx
```

`tools/` 下的其他工具：`camera_calibrate.py` / `view_release_cube.py`
（相机内参标定和方块打印网格预览；两者都需要显示器，
`camera_calibrate.py` 另外还需要 MVS SDK 和一台已连接的相机）。

## 策略（不纳入 git 追踪）

checkpoint 导出方法见[导出 ONNX](train_zh.md#导出-onnx)。

对 WUJI Hand 2，`config.json` 还必须包含三个增益字段 `kp_nm_per_rad`、`kd_nm_s_per_rad`
和 `torque_limit_nm`（见[启动策略控制](#2-启动策略控制)）；`play-real`、`home` 和 `check`
会拒绝缺少它们的 Hand 2 策略。

`run_policy.py` 将默认 checkpoint 路径
解析为 `policies/policy_hand{gen}_{hand}.onnx`，并从它旁边读取 配套配置
（`<name>.onnx.config.json`，或同目录下的普通 `config.json`）。所以：要么把
导出的 `.onnx` + 配置放进 `deploy/reorient/policies/`，要么用 `--ckpt`
指向任意一个同时含这两者的目录——例如某次训练 运行的日志目录：

```bash
pixi run -e reorient-deploy play-real -- --gen 2 --hand right \
    --ckpt "logs/rsl_rl/wuji_reorient_hand2/<run>/policy.onnx"
```

合并资源包已包含 WUJI Hand 1 模型及身份元数据，无需再次写入身份。保持相机观测运行，选择 WUJI Hand 1 模型：

```bash
pixi run -e reorient-deploy play-real -- --gen 1 --hand right \
    --ckpt release-assets/reorient/checkpoints/hand1/policy.onnx
```

### GRU 协议：换目标保留记忆，回合边界清零

导出配置必须与 ONNX 模型一起保存。MLP 配置不含 `recurrent`，仍使用原来的
单输入、单输出图。仅 actor 使用 GRU 的配置包含以下字典：

```json
{
  "history_len": 1,
  "episode_length_s": 50.0,
  "recurrent": {
    "rnn_type": "gru",
    "hidden_size": 256,
    "num_layers": 1,
    "input_name": "h_in",
    "output_name": "h_out"
  }
}
```

这只是配套配置中的循环网络部分，不能替代原有身份和控制参数。
`hidden_size` 和 `num_layers` 支持正整数；非 GRU 的循环网络类型会被拒绝。

| 张量 | 方向 | 上述配置的形状 | 类型 |
|---|---|---|---|
| `obs` | 输入 | `[1, 69]` | float32 |
| `h_in` | 输入 | `[1, 1, 256]` | float32 |
| `actions` | 输出 | `[1, 20]` | float32 |
| `h_out` | 输出 | `[1, 1, 256]` | float32 |

一般情况下，hidden 形状为 `[num_layers, 1, hidden_size]`，观测宽度为
`69 * history_len`。运行时在控制手之前核对循环图全部输入输出的名称、类型和形状。
离线 `check -- --ckpt ...` 会报告配置的历史长度、图的实际 IO、循环类型、层数、
hidden 大小以及 `h_in->h_out` 映射；它不会连接硬件。

每个 [ONNXPolicy](../../../../../deploy/reorient/wuji_reorient_deploy/onnx_policy.py)
实例独立保存初始为零的 float32 hidden，每次调用把上一步 `h_out` 作为
本步 `h_in`。`policy.reset()` 清零 hidden，对 MLP 不做任何操作。
两种策略返回给部署动作处理链的 action 都仍为 float64。

[控制循环](../../../../../deploy/reorient/scripts/run_policy.py) 的事件映射如下：

| 事件 | hidden | 原有控制行为 |
|---|---|---|
| 启动时 `driver.home()` 完成、手动重新启动 | 清零并重新计算回合步数 | 开始新的控制运行 |
| Ctrl+C / 手动中断并回 home | 回 home 前清零 | 回 home、关闭驱动并退出 |
| 观测超过 `--cube-timeout` 或从未收到 | 清零 | 停止并关闭驱动，不自动恢复 |
| 暂时沿用旧位姿，但尚未超过时限 | 保留，每个控制 tick 都继续推进 | 使用最近有效位姿继续控制 |
| 目标成功、成功后的等待、普通换目标 | 保留 | 只改变目标 |
| 单个目标超时 | 保留 | 只换目标，不重置场景 |
| 达到训练回合时长 `episode_length_s` | 清零并重新计算回合步数 | 不让手回 home，不换目标 |
| 掉块计数达到或超过阈值 | 超阈值期间，每次推理前清零并重启回合计时 | 不新增回 home、重抓或驱动动作 |
| 故障、异常以及策略加载后的其他退出 | 在 `finally` 中清零 | 关闭已经打开的驱动 |

掉块判据使用掌坐标系中的轴对齐包围盒：根据实测关节编码器和仓库机器人模型，
计算当前掌部及每根手指 link1–link4 的 body 原点；将跟踪到的方块中心从腕部标签
坐标系变换到同一掌坐标系。盒子边界余量为 0.01 m，掌法向正方向上界余量为
0.03 m。方块在盒外时计数加 1，回到盒内时减 0.5，计数限制在零与上限之间。
Hand2 的掌法向是 Y 轴，阈值为 25，上限为 37.5；Hand1 是 X 轴，阈值为 10，
上限为 15。定义来自当前[掉块计算](../mdp/cage.py)、
[body 选择](../reorient_terms.py)及 [Hand2 覆盖参数](../config/wuji_hand2/env_cfgs.py)，
不是凭空指定世界坐标 Z 阈值。仅循环策略启用检测，MLP 控制路径保持不变。
该判据依赖标签标定及名义机器人运动学，不会自动拾回或重新抓住掉落的方块。

循环策略控制还要求训练配置提供正且有限的 `episode_length_s`；缺失或非法值会被拒绝。
本次导出的 Hand2 运行值为 50.0 s。控制器按 tick 计数，完成
`ceil(episode_length_s / ctrl_dt)` 步后，在下一次推理前清 hidden。
该计时独立于单目标超时，回 home 或掉块清状态时重新计数。

训练在回合终止时清 hidden，成功换目标不清。部署的单目标超时只换目标，因此保留；
现有仿真评测的超时会重置场景，因此要清零。其他调用方若重置回合或场景，也必须调用
`policy.reset()`；仅换目标不应调用它。

硬件安装与标定见[硬件搭建](setup_zh.md)；WUJI Hand 1 端到端检查见下文[WUJI Hand 1 端到端验证](#wuji-hand-1-端到端验证)。

## WUJI Hand 1 端到端验证

完成硬件搭建和标定后，依次检查以下步骤。某一步失败时，先修复对应问题再继续。

WUJI Hand 1 从 `wuji-description` 子模块读取模型，该子模块默认不拉取。开始前先执行一次
`git submodule update --init src/wuji_mjlab/assets/robots/wuji-description`。

### 1. 手部回到初始姿态

运行 `pixi run -e reorient-deploy home -- --gen 1 --hand right`，手部会平滑移动到默认姿态。终端先显示 `[home_check] gen=1 hand=right effort=0.5A — homing to default pose…`，到位后显示 `[home_check] holding at default pose. Ctrl+C to disable & exit.`。

程序保持该姿态直到按 Ctrl+C。确认 20 个关节与默认姿态的偏差在 ±2° 内；若手指卡顿或遇到硬限位，先停止运行，检查连接后重新尝试。

### 2. 启动方块观测

运行 `pixi run -e reorient-deploy vision`。应出现 OpenCV 预览窗口；保持腕部标签可见，黄色 `World Sampling: N/100` 进度条完成后变为绿色 `WORLD FIXED`。静止方块上的坐标轴叠加应保持稳定。

### 3. 检查 ZMQ 位姿数据流

保持 `vision` 运行，在另一个终端确认端口 **5555** 正在发布方块位姿。该端口由 `control.yaml::zmq.cube_port` 配置：

```bash
pixi run -e reorient-deploy python - <<'EOF'
import json, zmq
sock = zmq.Context().socket(zmq.SUB)
sock.connect("tcp://localhost:5555")
sock.subscribe(b"")
sock.setsockopt(zmq.RCVTIMEO, 5000)  # 5 秒未收到数据则超时
try:
    for _ in range(3):
        msg = json.loads(sock.recv_string())
        p = msg["cube1"]["position"]
        print(f"frame={msg['frame']:5d}  pos=({p['x']:+.3f},{p['y']:+.3f},{p['z']:+.3f})")
except zmq.Again:
    print("no pose received in 5s — is `vision` running and publishing on port 5555?")
EOF
```

应看到三个新的帧编号；方块静止时，输出的位置应稳定。

### 4. 检查方块位姿可视化

保持 `vision` 运行：

```bash
pixi run -e reorient-deploy python deploy/reorient/scripts/render_viewer.py --gen 1 --hand right
```

程序打开 MuJoCo 镜像窗口，订阅 ZMQ:5555 的方块位姿。如果 `play-real` 也在运行，还会订阅 ZMQ:5557 的实时关节状态；否则手保持默认姿态。移动实物方块，检查渲染出的方块是否同步移动。

重点检查以下问题：

- **坐标轴不一致**：绕某一轴旋转实物，渲染方块应绕同一轴旋转（需要显示坐标轴时可加 `--no-hq-render`）。镜像运动或相差 90° 通常表示 `cube_tags.json::face_rotations` 或标签粘贴方向有误。
- **位置偏移**：把方块放在掌心中央，渲染方块也应位于掌心。偏差超过 2 cm 时，检查搭建文档中的[手部安装](setup_zh.md#51-手部安装)与[相机内参](setup_zh.md#6-相机内参标定)。
- **延迟或抖动**：对照搭建文档的[位姿观测排查](setup_zh.md#7-位姿观测排查)检查滤波参数。

按 Ctrl+C 或关闭窗口退出。

### 5. 运行闭环策略

资源包内的 WUJI Hand 1 模型已经包含身份元数据，直接使用配套文件运行：

```bash
pixi run -e reorient-deploy play-real -- --gen 1 --hand right \
    --ckpt release-assets/reorient/checkpoints/hand1/policy.onnx
```

程序加载 ONNX 策略，打印配套配置，并通过 `driver.home()` 让手回到初始姿态。连接真机且未使用 `--mock` 时，在提示处按回车后才开始策略控制。

镜像窗口由[方块位姿可视化检查](#4-检查方块位姿可视化)中的 `render_viewer.py` 独立运行，`play-real` 本身不打开观察窗口。

若策略一开始就出现明显偏差，按[故障排查](#故障排查)检查。

### 故障排查

| 现象 | 可能原因 | 处理方法 |
|---|---|---|
| 相机无法打开 | 未安装 MVS SDK，或未配置 `MVS_PYTHON_PATH` | 按搭建文档的 [SDK 安装说明](setup_zh.md#22-hikrobot-mvs-sdk)重新检查安装和导入 |
| 始终检测不到腕部标签 | 光照、标签系列、ID 或尺寸不正确 | 确认 AprilTag36h11、ID 0、检测尺寸 50.4 mm，并改善光照 |
| `World Sampling` 采样无法完成 | 腕部标签过小或模糊 | 调整位置，使标签宽度至少约 80 像素，并重新对焦 |
| 频繁丢失方块 | 重投影误差超过阈值 | 重新[标定内参](setup_zh.md#6-相机内参标定)，并按[方块位姿可视化检查](#4-检查方块位姿可视化)检查标签面映射 |
| 策略第一步就明显偏离 | [方块位姿可视化检查](#4-检查方块位姿可视化)中发现标签方向与配置不一致 | 修正 `cube_tags.json::face_rotations` 或相应标签的粘贴方向 |
| 运行时手部抖动 | 控制参数不匹配 | 分别检查 ONNX 配套配置的 `ctrl_dt` 和 `control.yaml::control.servo_hz`。WUJI Hand 1 的低通截止频率由 `hand1.py` 的 `lowpass_cutoff` 定义，默认 3.0 Hz，无 YAML 或命令行设置；WUJI Hand 2 在 `wuji_sdk` 的 MIT_V2 下运行，没有该低通设置。 |
| 镜像窗口中的手保持默认姿态，显示 `joints=NO` | 没有进程发布关节状态 | 启动 `play-real`，检查 `control.yaml::zmq.joint_port`，默认端口为 5557 |
| WUJI Hand 2 连接时因固件报错退出 | 固件低于 3.1.0 | 按 [WUJI Hand Upgrader 升级说明](https://docs.wuji.tech/docs/en/wuji-hand-upgrader/latest/upgrade)升级 |
| WUJI Hand 2 策略因缺少增益字段被拒绝 | 策略的 `config.json` 缺少 `kp_nm_per_rad` / `kd_nm_s_per_rad` / `torque_limit_nm` | 使用本 release 资源包中的策略，或用本 release 的代码训练并导出你自己的策略 |
