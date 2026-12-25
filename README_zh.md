# wuji-mjlab

[English version](README.md)

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Release](https://img.shields.io/github/v/release/wuji-technology/wuji-mjlab)](https://github.com/wuji-technology/wuji-mjlab/releases) [![文档](https://img.shields.io/badge/docs-docs.wuji.tech-blue.svg)](https://docs.wuji.tech)
[![Python](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.7%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![CUDA](https://img.shields.io/badge/CUDA-12.8-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![GitHub Stars](https://img.shields.io/github/stars/wuji-technology/wuji-mjlab?style=social&label=Stars)](https://github.com/wuji-technology/wuji-mjlab/stargazers)

> WUJI Hand 灵巧操作：基于 mjlab 和 PPO，支持 WUJI Hand 1、WUJI Hand 2 的方块手内翻转，以及 WUJI Hand 2 的参考动作跟踪转笔，并提供真机闭环部署。

## 视频展示

<table width="100%">
  <tr>
    <td width="50%" align="center" valign="top">
      <a href="src/wuji_mjlab/tasks/reorient/docs/assets/hand2_reorient_sim_real.gif"><img src="src/wuji_mjlab/tasks/reorient/docs/assets/hand2_reorient_sim_real.gif" width="100%" alt="WUJI Hand 2 · 方块手内翻转（仿真 vs 真机，1×）" /></a>
      <br />
      <sub><b>WUJI Hand 2 · 方块手内翻转</b>（SIM vs REAL，1× 原速）</sub>
    </td>
    <td width="50%" align="center" valign="top">
      <a href="src/wuji_mjlab/tasks/pen_spin/docs/assets/hand2_penspin_sim_real.gif"><img src="src/wuji_mjlab/tasks/pen_spin/docs/assets/hand2_penspin_sim_real.gif" width="100%" alt="WUJI Hand 2 · 参考轨迹跟踪转笔（仿真 vs 真机，1×）" /></a>
      <br />
      <sub><b>WUJI Hand 2 · 参考轨迹跟踪转笔</b>（SIM vs REAL，1× 原速）</sub>
    </td>
  </tr>
</table>

基于 mjlab 训练的 50 Hz 闭环强化学习策略，在 20 自由度 **WUJI Hand 2** 真机上以 1× 原速运行；点击任一卡片可放大查看。

<details>
<summary><b>WUJI Hand 1 · 方块手内翻转（仿真与真机对比）</b></summary>
<br />
<table width="100%">
  <tr>
    <td width="50%" align="center" valign="top">
      <a href="src/wuji_mjlab/tasks/reorient/docs/assets/sim_labeled.gif"><img src="src/wuji_mjlab/tasks/reorient/docs/assets/sim_labeled.gif" width="100%" alt="WUJI Hand 1 转方块仿真" /></a>
      <br />
      <sub><b>WUJI Hand 1 · 方块翻转（仿真，1×）</b></sub>
    </td>
    <td width="50%" align="center" valign="top">
      <a href="src/wuji_mjlab/tasks/reorient/docs/assets/real_labeled.gif"><img src="src/wuji_mjlab/tasks/reorient/docs/assets/real_labeled.gif" width="100%" alt="WUJI Hand 1 转方块真机" /></a>
      <br />
      <sub><b>WUJI Hand 1 · 方块翻转（真机，1×）</b></sub>
    </td>
  </tr>
</table>
</details>

## 环境要求

- Linux x86_64（glibc ≥ 2.34，如 Ubuntu 22.04+）
- NVIDIA GPU，CUDA 12.8（支持 Blackwell sm_120 / RTX 50 系列）
- [pixi](https://pixi.sh) ≥ 0.72 —— **唯一支持的安装方式**

> ⚠️ **注意**：本仓库**仅支持 pixi**。`conda + pip install -e .` 未经测试且不受支持。

## 安装

```bash
# 1. 安装 pixi（仅需一次）
curl -fsSL https://pixi.sh/install.sh | bash
export PATH="$HOME/.pixi/bin:$PATH"

# 2. 克隆仓库并安装训练环境
git clone https://github.com/wuji-technology/wuji-mjlab
cd wuji-mjlab
pixi install

# 3. 验证安装，列出已注册任务
pixi run list-envs
```

`pixi install` 创建训练与回放共用的 `default` 环境。转方块与转笔使用的 WUJI Hand 2 手套模型（`mjcf/right_with_glove.xml`）来自 `pixi install` 安装的 PyPI 包 [wuji-hand2-2-description 2026.12.21](https://pypi.org/project/wuji-hand2-2-description/2026.12.21/)。WUJI Hand 1 的模型在 [wuji-description 子模块](src/wuji_mjlab/assets/robots/wuji-description)里，默认不拉取；训练、部署或测试 WUJI Hand 1 之前先执行：

```bash
git submodule update --init src/wuji_mjlab/assets/robots/wuji-description
```

各任务加载时的修改见[资源说明](src/wuji_mjlab/assets/README.md)。

## 快速体验（纯仿真，无需硬件）

下载并解压 `v2026.12.25` 合并资源包（支持 GitHub CLI 或免登录 `curl`）：

```bash
# 方式 A：GitHub CLI
gh release download v2026.12.25 --repo wuji-technology/wuji-mjlab --pattern 'wuji-mjlab-v2026.12.25-assets.zip'

# 方式 B：curl（无需登录 GitHub）
curl -fLO https://github.com/wuji-technology/wuji-mjlab/releases/download/v2026.12.25/wuji-mjlab-v2026.12.25-assets.zip

unzip wuji-mjlab-v2026.12.25-assets.zip
if [ -e release-assets ]; then mv release-assets "release-assets.bak-$(date +%Y%m%d%H%M%S)"; fi
mv -T wuji-mjlab-v2026.12.25-assets release-assets
```

在仿真中回放预训练的 WUJI Hand 2 权重（远程 SSH 无桌面环境可加 `--viewer viser`，录视频可加 `--video True`）：

```bash
# 方块翻转（WUJI Hand 2）
pixi run play --task WujiHand2_Reorient \
  --checkpoint-file release-assets/reorient/checkpoints/hand2/model.pt

# 转笔（WUJI Hand 2）
pixi run play --task WujiHand2_PenSpin \
  --checkpoint-file release-assets/pen_spin/checkpoints/03_continuous_multi_axis/model.pt \
  env.commands.motion.clips_root=release-assets/pen_spin/data/rawdata/clips
```

运行无头 100-trial CPU MuJoCo ONNX 评测（`WujiHand2_Reorient`）：

```bash
pixi run python -m wuji_mjlab.tasks.reorient.scripts.eval_success_rate \
  release-assets/reorient/checkpoints/hand2/policy.onnx \
  --num-trials 100 --no-viewer --json-output logs/eval/hand2_reorient/result.json
```

从零启动训练（默认记录到 TensorBoard；可按显存通过 `env.scene.num_envs=<N>` 下调并行环境数）：

```bash
pixi run train --task WujiHand2_Reorient
pixi run train --task WujiHand2_PenSpin \
  env.commands.motion.clips_root=release-assets/pen_spin/data/rawdata/clips
```

## 任务

[v2026.12.25 发布页](https://github.com/wuji-technology/wuji-mjlab/releases/tag/v2026.12.25) · [下载合并资源包](https://github.com/wuji-technology/wuji-mjlab/releases/download/v2026.12.25/wuji-mjlab-v2026.12.25-assets.zip)

下表路径均相对于解压后的资源包目录。

| 资源包路径 | 内容 |
|---|---|
| `hardware/hand1/`、`hardware/hand2/` | WUJI Hand 1 和 WUJI Hand 2 工装；WUJI Hand 2 工装供转方块与转笔共用 |
| `reorient/checkpoints/`、`pen_spin/checkpoints/` | `model.pt`、`policy.onnx`、`config.json`；转方块按手型各一套；WUJI Hand 2 的两套策略另有 `params/`（训练配置与增益记录） |
| `reorient/hardware/` | 方块 STEP、3MF、OBJ、MTL、PNG |
| `pen_spin/hardware/` | 笔的 STEP、3MF；`tags/` 存放标签素材 |
| `pen_spin/data/rawdata/clips/`、`pen_spin/data/recipe/` | 转笔动作数据 |

| 任务 | 支持手型 | 硬件搭建 | 训练 | 部署 |
|---|---|---|---|---|
| [方块翻转](src/wuji_mjlab/tasks/reorient/README_zh.md) | WUJI Hand 1 · 右手 / WUJI Hand 2 · 右手 | [硬件搭建](src/wuji_mjlab/tasks/reorient/docs/setup_zh.md) | [训练](src/wuji_mjlab/tasks/reorient/docs/train_zh.md) | [部署](src/wuji_mjlab/tasks/reorient/docs/deploy_zh.md) |
| [转笔](src/wuji_mjlab/tasks/pen_spin/README_zh.md) | WUJI Hand 2 · 右手 | [硬件搭建](src/wuji_mjlab/tasks/pen_spin/docs/setup_zh.md) | [训练](src/wuji_mjlab/tasks/pen_spin/docs/train_zh.md) | [部署](src/wuji_mjlab/tasks/pen_spin/docs/deploy_zh.md) |

### 发布权重

| 任务 ID | 手型 | 控制 / 物理频率 | 默认 `num_envs` | 资源包权重路径 | 说明 |
|---|---|---|---|---|---|
| `WujiHand2_Reorient` | WUJI Hand 2 · 右手 | 50 Hz / 200 Hz | `8192` | `reorient/checkpoints/hand2/` | — |
| `WujiHand_Reorient` | WUJI Hand 1 · 右手 | 20 Hz / 100 Hz | `8192` | `reorient/checkpoints/hand1/` | 需初始化 `wuji-description` 子模块 |
| `WujiHand2_PenSpin` | WUJI Hand 2 · 右手 | 50 Hz / 200 Hz | `16384` | `pen_spin/checkpoints/03_continuous_multi_axis/` | 默认配方：`03_continuous_multi_axis` |

可根据 GPU 显存通过 `env.scene.num_envs` 按需下调并行环境数。

## 开发

```bash
pixi run -e lint pre-commit-install
```

每个克隆执行一次：从 `.pre-commit-config.yaml` 注册本地 git hook（lint、lockfile 同步检查）。所有 hook 都在一个独立的轻量环境里通过 `pixi run -e lint ...` 执行——不从网络拉取任何 hook 仓库，安装过程也不需要训练用的重量级环境。

## 贡献者

- [Jielin Wu](https://github.com/AIRJASON50)
- [Shenzhe Yao](https://github.com/LeopoldYao)
- [Han Yang](https://github.com/yanghan-a)
- [Xiangrui Jiang](https://github.com/XiangruiJiang)
- [Wentao Zhang](https://github.com/zhangwt20011015)
- [Chengmeng Li](https://github.com/AsahelLee)
- [Lijie Sheng](https://github.com/2384447291)
- [Yayan Li](https://github.com/yayan-li)
- [Qingxin Wang](https://github.com/Qingxin-Wang)
- [Xiaohan Liu](https://github.com/Infas12)
- [Guanqi He](https://github.com/GuanqiHe)

## 引用

如果本项目对你有帮助，欢迎引用：

```bibtex
@software{wuji2026mjlab,
  title={WUJI-MJLab: RL Training for WUJI Hand Dexterous Manipulation},
  author={{Wuji Technology}},
  year={2026},
  url={https://github.com/wuji-technology/wuji-mjlab}
}
```

## 许可协议

Apache 2.0。详见 [LICENSE](LICENSE) 与 [NOTICE](NOTICE) 中关于第三方组件的署名信息。
