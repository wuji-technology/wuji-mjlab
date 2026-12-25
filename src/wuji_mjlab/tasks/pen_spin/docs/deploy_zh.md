# 转笔 · 部署

[English](deploy.md) · [任务首页](../README_zh.md) · [硬件搭建](setup_zh.md) · [训练](train_zh.md) · [部署](deploy_zh.md)

所有命令均在**仓库根目录**运行。硬件与打印资源见 [硬件搭建](setup_zh.md)，训练与导出见 [训练](train_zh.md)。

**启动顺序：先开相机观测，确认笔的位姿有效，再开策略。`pen-policy` 默认同时打开实时镜像窗口。** 具体命令见[启动相机与策略](#启动相机与策略)。

## 策略

下载并解压 [v2026.12.25 合并资源包](https://github.com/wuji-technology/wuji-mjlab/releases/download/v2026.12.25/wuji-mjlab-v2026.12.25-assets.zip)（若 `release-assets/` 已是本版本可跳过），然后将包内的 `pen_spin/checkpoints/` 复制到仓库的 `src/wuji_mjlab/tasks/pen_spin/data/checkpoints/`，保留目录及下方所有配套文件。

```bash
# 方式 A：GitHub CLI
gh release download v2026.12.25 --repo wuji-technology/wuji-mjlab --pattern 'wuji-mjlab-v2026.12.25-assets.zip'

# 方式 B：curl（无需登录 GitHub）
curl -fLO https://github.com/wuji-technology/wuji-mjlab/releases/download/v2026.12.25/wuji-mjlab-v2026.12.25-assets.zip

unzip wuji-mjlab-v2026.12.25-assets.zip
if [ -e release-assets ]; then mv release-assets "release-assets.bak-$(date +%Y%m%d%H%M%S)"; fi
mv -T wuji-mjlab-v2026.12.25-assets release-assets

# 将策略目录复制到任务目录
mkdir -p src/wuji_mjlab/tasks/pen_spin/data
cp -r release-assets/pen_spin/checkpoints src/wuji_mjlab/tasks/pen_spin/data/
```

```text
src/wuji_mjlab/tasks/pen_spin/data/checkpoints/03_continuous_multi_axis/
├── model.pt
├── policy.onnx
├── config.json
└── params/
    ├── actuator_gains.yaml
    ├── agent.yaml
    └── env.yaml
```

请成套保留这些文件。部署使用 `policy.onnx` 与 `src/wuji_mjlab/tasks/pen_spin/data/rawdata/clips/03_continuous_multi_axis/` 中的参考轨迹，轨迹需先按[训练 · 数据集](train_zh.md#数据集)从资源包复制。自行训练时，另外保留原始训练目录中的 `params/`，用于复现训练配置。

运行时从 ONNX 旁边的 `config.json`（`<policy>.onnx.config.json`，或同目录下的普通 `config.json`）读取控制设置、执行器增益与力矩上限，因此该文件必须随模型保留。控制设置为 `ctrl_dt`（单位 s，资源包中的策略为 0.02，即 50 Hz）、`action_scale`、`action_residual_clip`（`[下限, 上限]` 两个数）和 `action_ema_alpha`。增益部分要有 `joint_order` 和三个按该顺序排列的 20 个数的列表：

| 键 | 单位 |
|---|---|
| `kp_nm_per_rad` | N·m/rad |
| `kd_nm_s_per_rad` | N·m·s/rad |
| `torque_limit_nm` | N·m |

缺少这些字段的策略在加载时被拒绝，并提示使用本 release 资源包中的策略，或用本 release 的代码训练并导出你自己的策略。

## 硬件与环境

准备 WUJI Hand 2、250 mm 标签笔、腕部 AprilTag、Hikrobot 相机和厂商 MVS SDK。标签笔对应 178 mm 裸露笔杆、14.9 mm 杆直径。手的主控与关节固件最低要求 3.1.0 或更高，推荐升级至 3.3.1（`3.3.0+`）以适配 `wuji_sdk` 2026.12.21 与本版力矩上限，升级见[升级说明](https://docs.wuji.tech/docs/en/wuji-hand-upgrader/latest/upgrade)。连接后，`pen-policy` 先检查固件版本，低于 3.1.0 就报错退出并提示升级；随后把手切到 MIT_V2，写入策略 `config.json` 中的增益与力矩上限，逐项读回核对，全部一致才给手上电。部署环境钉住 `wuji_sdk` 2026.12.21。部署环境独立安装：

```bash
pixi install -e pen-spin-deploy
```

核对[相机标定](../../../../../deploy/pen_spin/config/camera.yaml)、[笔标签布局](../../../../../deploy/pen_spin/config/pen_tags.json)和[控制配置](../../../../../deploy/pen_spin/config/control.yaml)。相机内参应对应实际设备；MVS SDK 安装和装置检查见[硬件搭建说明](setup_zh.md)。

## 相机位置与观测质量

部署前先找好相机位置，使笔位姿观测稳定、连续，尽量减少遮挡和运动模糊。装配实物图和相机观测参考图见[转笔硬件文档](setup_zh.md#5-相机摆位与光照)。

1. 将笔的两端标签、完整运动范围和腕部基准标签放入视野，避免手指、支架长期遮挡；调整焦距、曝光和补光，让运动中的标签仍然清晰。
2. 尽量采用能看到多个标签面的斜视角。出现 `1 faces / COPLANAR` 时表示当前为单面共面观测，可进一步调整角度以改善位姿稳定性。
3. 确认检测线框与实物贴合，笔轴、头尾和位置一致；检查整个动作过程中是否出现跳变、翻转或持续丢帧。
4. 固定世界坐标后保持相机和手座不动；移动后按预览窗口的 `w` 重新采样腕部基准，并再次检查对齐。

## 启动相机与策略

默认部署只需 **两个终端**，都从仓库根目录运行。`pen-policy` 会同时启动**真机策略控制和实时 MuJoCo 镜像窗口**，显示实际关节、相机观测到的笔和参考动作。镜像窗口用 WUJI Hand 2 手套模型渲染，用于观察真机，并不意味着只在仿真中运行。

### 1. 先启动相机观测，并保持运行

```bash
# 终端 1：先运行，部署期间不要关闭
pixi run -e pen-spin-deploy pen-observer --preview
```

等待腕部标签采样完成、世界坐标固定，并确认笔的线框位置正确、位姿持续更新，再启动策略。仅打开相机窗口不代表观测已经就绪。相机未就绪时，策略会在连接手之前退出；应先恢复相机观测，再重新运行策略命令。

### 2. 再启动策略与实时镜像

先准备 ONNX 和 NPZ 参考轨迹；路径必须指向已有文件。

```bash
# 终端 2：真机控制 + 实时镜像，默认打开窗口
pixi run -e pen-spin-deploy pen-policy \
  --policy src/wuji_mjlab/tasks/pen_spin/data/checkpoints/03_continuous_multi_axis/policy.onnx \
  --motion src/wuji_mjlab/tasks/pen_spin/data/rawdata/clips/03_continuous_multi_axis/clip_001.npz
```

同一只手一次只运行一个策略进程，启动新进程前先退出旧策略，相机进程可以保持运行。

`--motion` 指向随包提供的一段 `.npz` 轨迹；多手场景通过 `--hand-sn "<序列号>"` 指定设备。

`pen-sim` 是可选的独立只读观察器，可用于启动策略前检查观测。`pen-policy` 与 `pen-sim` 镜像窗口默认启用高质量渲染（隐藏碰撞壳与调试坐标轴）；若遇到低配/核显机器性能问题，或需要查看调试坐标轴/碰撞壳排查标定对齐，可附加 `--no-hq-render` 切回原始低负载调试渲染。

**控制进程会驱动真机，启动前清空手指运动范围**。程序缓慢到达起始手型后进入 `FROZEN`：

| 操作 | 效果 |
|---|---|
| 第一次 Enter | 检查笔的起始位姿，进入 `HOLD`，保持第一帧 |
| 第二次 Enter | 进入 `POLICY`，开始沿参考轨迹执行 |
| `r` | 张开手并退出 |
| Ctrl+C | 退出进程；不能替代硬件急停 |

`--hold-last-frame` 可让动作结束后保持最后一帧。更多运行参数见下文。

## 策略约定与运行选项

直接使用 release 提供的 `.npz` 参考轨迹和转笔策略。运行时的控制与动作配置取自策略的 `config.json`（见[策略](#策略)）。

开始前会拒绝“笔未被看见、位姿过旧、位置偏差超过 50 mm、笔轴偏差超过
60 度或头尾放反”的情况。

`--hold-last-frame` 让参考停在最后一帧（参考速度为零），直到按 `r` 或 Ctrl+C。
`--open-loop` 使用轨迹中的关节状态作为策略推理输入。
`--pen-axis-offset-m d` 让实时笔观测沿笔轴向 A_top 平移 `d`。

`--servo-hz` 设置伺服频率，默认取 [`control.yaml`](../../../../../deploy/pen_spin/config/control.yaml) 的 `timing.servo_hz`。

## 笔标签布局

`deploy/pen_spin/config/pen_tags.json` 已包含当前 250 mm 笔（露出笔杆 178 mm）的完整布局，直接使用即可。以下命令检查布局能否加载，并输出标签数量和笔总长：

```bash
pixi run -e pen-spin-deploy python - <<'PY'
from lib.pen_pose import PenTagLayout
layout = PenTagLayout("deploy/pen_spin/config/pen_tags.json")
print(f"tags={len(layout)}, length_mm={layout.total_length * 1000:.1f}")
PY
```

预期输出 `tags=18, length_mm=250.0`。实物尺寸及贴图必须与布局一致。
