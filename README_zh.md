# wuji-mjlab

[English version](README.md)

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Release](https://img.shields.io/github/v/release/wuji-technology/wuji-mjlab)](https://github.com/wuji-technology/wuji-mjlab/releases)
[![Python](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.7%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![CUDA](https://img.shields.io/badge/CUDA-12.8-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![GitHub Stars](https://img.shields.io/github/stars/wuji-technology/wuji-mjlab?style=social&label=Stars)](https://github.com/wuji-technology/wuji-mjlab/stargazers)

> WUJI Hand 灵巧操作：基于 mjlab 和 PPO，支持 WUJI Hand 1、WUJI Hand 2 的方块手内翻转，以及 WUJI Hand 2 的参考动作跟踪转笔，并提供真机闭环部署。

## 视频展示

<table width="100%">
  <tr>
    <td width="32%" valign="top"><a href="src/wuji_mjlab/tasks/reorient/docs/assets/sim_labeled.gif"><img src="src/wuji_mjlab/tasks/reorient/docs/assets/sim_labeled.gif" width="100%" align="top" alt="WUJI Hand 1 转方块仿真" /></a><br /><a href="src/wuji_mjlab/tasks/reorient/docs/assets/real_labeled.gif"><img src="src/wuji_mjlab/tasks/reorient/docs/assets/real_labeled.gif" width="100%" align="top" alt="WUJI Hand 1 转方块真机" /></a></td>
    <td width="32%" valign="top"><a href="src/wuji_mjlab/tasks/reorient/docs/assets/sim_hand2_labeled.gif"><img src="src/wuji_mjlab/tasks/reorient/docs/assets/sim_hand2_labeled.gif" width="100%" align="top" alt="WUJI Hand 2 转方块仿真" /></a><br /><a href="src/wuji_mjlab/tasks/reorient/docs/assets/real_hand2_labeled.gif"><img src="src/wuji_mjlab/tasks/reorient/docs/assets/real_hand2_labeled.gif" width="100%" align="top" alt="WUJI Hand 2 转方块真机" /></a></td>
    <td width="36%" valign="top"><a href="src/wuji_mjlab/tasks/pen_spin/docs/assets/clip3_labeled.gif"><img src="src/wuji_mjlab/tasks/pen_spin/docs/assets/clip3_labeled.gif" width="100%" align="top" alt="WUJI Hand 2 转笔真机 · 1X Speed" /></a></td>
  </tr>
</table>

左列：**WUJI Hand 1 转方块**。中列：**WUJI Hand 2 转方块**。两列均为**上方仿真、下方真机**。右列：**WUJI Hand 2 转笔**。五段视频均以 **1X Speed** 独立循环播放；点击各自画面可放大。

## 环境要求

- Linux x86_64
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

`pixi install` 创建训练与回放共用的 `default` 环境。转方块与转笔使用的 WUJI Hand 2 手套模型（`mjcf/right_with_glove.xml`）来自 `pixi install` 安装的 PyPI 包 [wuji-hand2-2-description 2026.11.26](https://pypi.org/project/wuji-hand2-2-description/2026.11.26/)。WUJI Hand 1 的模型在 [wuji-description 子模块](src/wuji_mjlab/assets/robots/wuji-description)里，默认不拉取；训练、部署或测试 WUJI Hand 1 之前先执行：

```bash
git submodule update --init src/wuji_mjlab/assets/robots/wuji-description
```

各任务加载时的修改见[资源说明](src/wuji_mjlab/assets/README.md)。

## 开发

```bash
pixi run pre-commit-install
```

每个克隆执行一次：从 `.pre-commit-config.yaml` 注册本地 git hook（lint、lockfile 同步检查）。所有 hook 都在一个独立的轻量环境里通过 `pixi run -e lint ...` 执行——不从网络拉取任何 hook 仓库，安装过程也不需要训练用的重量级环境。

## 任务

[v2026.12.8 发布页](https://github.com/wuji-technology/wuji-mjlab/releases/tag/v2026.12.8) · [下载合并资源包](https://github.com/wuji-technology/wuji-mjlab/releases/download/v2026.12.8/wuji-mjlab-v2026.12.8-assets.zip)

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

## 贡献者

- [Jielin Wu](https://github.com/AIRJASON50)
- [Shenzhe Yao](https://github.com/LeopoldYao)
- [Han Yang](https://github.com/yanghan-a)
- [Xiangrui Jiang](https://github.com/XiangruiJiang)
- [Wentao Zhang](https://github.com/zhangwt20011015)
- [Chengmeng Li](https://github.com/AsahelLee)
- [Lijie Sheng](https://github.com/2384447291)
- [Yayan Li](https://github.com/yayan-li)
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
