# 转笔 · 训练

[English](train.md) · [任务首页](../README_zh.md) · [硬件搭建](setup_zh.md) · [训练](train_zh.md) · [部署](deploy_zh.md)

## 环境准备

所有命令均在**仓库根目录**运行。训练需要 Linux x86_64、NVIDIA GPU，以及仓库配置的 CUDA 12.8／PyTorch 环境。安装 Pixi 的方法见[项目首页](../../../../../README_zh.md)。

```bash
pixi install
pixi run list-envs
```

任务 ID 为 `WujiHand2_PenSpin`。

转笔仿真使用 `wuji-hand2-2-description` 包中的已发布手套 MJCF `mjcf/right_with_glove.xml`。手套外壳按转笔自己的接触参数参与碰撞，厂商的全部接触排除都保留，手掌的 7 块外壳合并为一个凸包，与转方块相同。训练环境默认同时启用腕部固定件与 5-box 校准治具台碰撞体。

## 数据集

训练所需的动作数据随 [v2026.12.25 合并资源包](https://github.com/wuji-technology/wuji-mjlab/releases/download/v2026.12.25/wuji-mjlab-v2026.12.25-assets.zip) 提供。下载并解压后，将 `pen_spin/data/rawdata/clips/` 复制到任务目录：

```bash
# 方式 A：GitHub CLI（https://cli.github.com）和 unzip
gh release download v2026.12.25 --repo wuji-technology/wuji-mjlab --pattern 'wuji-mjlab-v2026.12.25-assets.zip'

# 方式 B：curl（无需登录 GitHub）
curl -fLO https://github.com/wuji-technology/wuji-mjlab/releases/download/v2026.12.25/wuji-mjlab-v2026.12.25-assets.zip

# release-assets 目录已是本版本时，跳过下面三条命令
unzip wuji-mjlab-v2026.12.25-assets.zip
if [ -e release-assets ]; then mv release-assets "release-assets.bak-$(date +%Y%m%d%H%M%S)"; fi
mv -T wuji-mjlab-v2026.12.25-assets release-assets

# 可复制到任务目录（或创建目录软链接），也可在命令行直接通过 clips_root 零拷贝指定：
mkdir -p src/wuji_mjlab/tasks/pen_spin/data/rawdata
cp -r release-assets/pen_spin/data/rawdata/clips src/wuji_mjlab/tasks/pen_spin/data/rawdata/
```

训练默认使用仓库自带的 recipe `data/recipe/03_continuous_multi_axis.json`，对应连续多轴旋转。资源包中的策略位于 `pen_spin/checkpoints/`，放置说明见 [部署](deploy_zh.md)。

```text
src/wuji_mjlab/tasks/pen_spin/data/
├── rawdata/clips/
│   └── 03_continuous_multi_axis/
│       ├── index.json
│       ├── clip_001.npz
│       └── ...
└── recipe/
    └── 03_continuous_multi_axis.json
```

轨迹以 NPZ 格式提供，帧间隔为 **0.02 s（50 Hz）**。将数据包中的 `clips/` 放入 `data/rawdata/`；保持 `index.json`、NPZ 文件名和内容不变。训练程序会根据索引读取轨迹并校验 SHA-256。片段放在包外时，可直接零拷贝传入 `env.commands.motion.clips_root=release-assets/pen_spin/data/rawdata/clips`（`clips_root` 支持目录或指向目录的软链接，其下包含 `03_continuous_multi_axis/index.json` 与对应的 `clip_*.npz`）；路径不存在或 SHA-256 校验失败会直接报错，不会回退到包内路径。

## 启动训练

```bash
pixi run train --task WujiHand2_PenSpin \
  --agent.logger tensorboard --agent.upload-model False \
  agent.run_name="PenSpin"
```

显存不足时，降低 `env.scene.num_envs`。

扰动强度随训练进度增强：物体随机外力、指尖随机推力、随机冻结部分关节目标，以及复位时笔的滑动与滚转扰动，在前 10% 的 `agent.max_iterations` 内关闭，之后线性增强，到 60% 时达到满强度。修改 `agent.max_iterations` 会按比例缩放这一进度。从 checkpoint 续训时，进度按总迭代数计算：checkpoint 的迭代数加上 `agent.max_iterations`。

训练日志与 checkpoint 保存在：

```text
logs/rsl_rl/wuji_pen_spin_hand2/<时间>_<run_name>/
├── model_*.pt
└── params/
    ├── actuator_gains.yaml
    ├── agent.yaml
    └── env.yaml
```

默认每 500 次迭代保存一次 checkpoint。保留完整训练目录。训练默认写入 TensorBoard，无需任何 W&B 凭据。若使用 W&B，请传入 `--agent.logger wandb`，通过 `WANDB_PROJECT`（优先）或 `--agent.wandb-project` 指定项目名，并配合 `WANDB_API_KEY`、本机 `wandb login` 或 `WANDB_MODE=offline`。

## 回放预训练或自行训练的策略

直接从 `release-assets` 回放随包发布的预训练权重（远程 SSH 无桌面环境可加 `--viewer viser`，录视频可加 `--video True`）：

```bash
pixi run play --task WujiHand2_PenSpin \
  --checkpoint-file release-assets/pen_spin/checkpoints/03_continuous_multi_axis/model.pt \
  env.commands.motion.clips_root=release-assets/pen_spin/data/rawdata/clips
```

回放自行训练的结果时，请将 `<run>` 和文件名替换为实际名称：

```bash
CHECKPOINT="logs/rsl_rl/wuji_pen_spin_hand2/<run>/model_3999.pt"

pixi run play --task WujiHand2_PenSpin \
  --checkpoint-file "$CHECKPOINT"
```

## 导出 ONNX

```bash
pixi run export-onnx "$CHECKPOINT"
```

导出后，在 checkpoint 所在目录生成 `policy.onnx` 和 `config.json`。保留配套配置，真机部署使用导出的 ONNX。

导出还会把 `joint_order` 以及训练所用模型的执行器增益与力矩上限写入 `config.json`，键为 `kp_nm_per_rad`（N·m/rad）、`kd_nm_s_per_rad`（N·m·s/rad）和 `torque_limit_nm`（N·m），每个键是按 `joint_order` 排列的 20 个数。它们取自 `params/actuator_gains.yaml`（训练开始时按仿真模型的增益写出），所以训练之后代码里的增益再改，也不会改变已导出的策略。记录里的 `joint_order` 必须与策略的关节顺序逐项一致，不一致或记录损坏时导出中止。没有该记录的运行（例如本版本之前训练的 checkpoint）无法导出：请使用本版本资源包里的策略，或用本版本的代码重新训练；请把 `params/` 与 checkpoint 一起保留。`config.json` 中的控制设置取自 `params/env.yaml`：`ctrl_dt`（`decimation` × `timestep`，本任务为 0.02 s，即 50 Hz）、`action_scale`、`action_residual_clip` 和 `action_ema_alpha`。部署从 ONNX 旁边的 `config.json` 读取这些设置和增益，缺少时会拒绝该策略，因此该文件必须随模型保留；缺少这些字段的策略无法部署，请使用本版本资源包中的策略，或用本版本的代码训练并导出你自己的策略。

下一步：按 [部署](deploy_zh.md) 在真机上运行策略。
