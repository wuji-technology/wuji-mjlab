# wuji-mjlab

[Chinese version](README_zh.md)

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Release](https://img.shields.io/github/v/release/wuji-technology/wuji-mjlab)](https://github.com/wuji-technology/wuji-mjlab/releases) [![Docs](https://img.shields.io/badge/docs-docs.wuji.tech-blue.svg)](https://docs.wuji.tech)
[![Python](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.7%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![CUDA](https://img.shields.io/badge/CUDA-12.8-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![GitHub Stars](https://img.shields.io/github/stars/wuji-technology/wuji-mjlab?style=social&label=Stars)](https://github.com/wuji-technology/wuji-mjlab/stargazers)

> Dexterous manipulation with WUJI Hand: mjlab and PPO for in-hand cube reorientation on both hand generations and reference-tracking pen spinning on WUJI Hand 2, with closed-loop deployment on the physical hand.

## Demos

<table width="100%">
  <tr>
    <td width="50%" align="center" valign="top">
      <a href="src/wuji_mjlab/tasks/reorient/docs/assets/hand2_reorient_sim_real.gif"><img src="src/wuji_mjlab/tasks/reorient/docs/assets/hand2_reorient_sim_real.gif" width="100%" alt="WUJI Hand 2 · In-Hand Cube Reorientation (SIM vs REAL, 1x)" /></a>
      <br />
      <sub><b>WUJI Hand 2 · In-Hand Cube Reorientation</b> (SIM vs REAL, 1×)</sub>
    </td>
    <td width="50%" align="center" valign="top">
      <a href="src/wuji_mjlab/tasks/pen_spin/docs/assets/hand2_penspin_sim_real.gif"><img src="src/wuji_mjlab/tasks/pen_spin/docs/assets/hand2_penspin_sim_real.gif" width="100%" alt="WUJI Hand 2 · Reference-Tracking Pen Spinning (SIM vs REAL, 1x)" /></a>
      <br />
      <sub><b>WUJI Hand 2 · Reference-Tracking Pen Spinning</b> (SIM vs REAL, 1×)</sub>
    </td>
  </tr>
</table>

Closed-loop 50 Hz RL policies trained in mjlab and deployed on the physical 20-DoF **WUJI Hand 2** at 1× real-time speed. Click either card to enlarge.

<details>
<summary><b>WUJI Hand 1 · In-Hand Cube Reorientation (SIM &amp; REAL)</b></summary>
<br />
<table width="100%">
  <tr>
    <td width="50%" align="center" valign="top">
      <a href="src/wuji_mjlab/tasks/reorient/docs/assets/sim_labeled.gif"><img src="src/wuji_mjlab/tasks/reorient/docs/assets/sim_labeled.gif" width="100%" alt="WUJI Hand 1 · Cube · SIM" /></a>
      <br />
      <sub><b>WUJI Hand 1 · Cube Reorient (SIM, 1×)</b></sub>
    </td>
    <td width="50%" align="center" valign="top">
      <a href="src/wuji_mjlab/tasks/reorient/docs/assets/real_labeled.gif"><img src="src/wuji_mjlab/tasks/reorient/docs/assets/real_labeled.gif" width="100%" alt="WUJI Hand 1 · Cube · REAL" /></a>
      <br />
      <sub><b>WUJI Hand 1 · Cube Reorient (REAL, 1×)</b></sub>
    </td>
  </tr>
</table>
</details>

## Requirements

- Linux x86_64 (glibc ≥ 2.34, e.g. Ubuntu 22.04+)
- NVIDIA GPU, CUDA 12.8 (Blackwell sm_120 / RTX 50-series supported)
- [pixi](https://pixi.sh) ≥ 0.72 — **the only supported installer**

> ⚠️ **CAUTION**: this repo is **pixi-only**. `conda + pip install -e .` is not tested and not supported.

## Installation

```bash
# 1. Install pixi (one-time)
curl -fsSL https://pixi.sh/install.sh | bash
export PATH="$HOME/.pixi/bin:$PATH"

# 2. Clone the repository and install the training environment
git clone https://github.com/wuji-technology/wuji-mjlab
cd wuji-mjlab
pixi install

# 3. Verify installation and list registered tasks
pixi run list-envs
```

`pixi install` creates the `default` environment for training and playback. The WUJI Hand 2 glove model used by Reorient and PenSpin (`mjcf/right_with_glove.xml`) comes from the PyPI package [wuji-hand2-2-description 2026.12.21](https://pypi.org/project/wuji-hand2-2-description/2026.12.21/), installed by `pixi install`. The WUJI Hand 1 model lives in the [wuji-description submodule](src/wuji_mjlab/assets/robots/wuji-description), which is not fetched by default. Before training, deploying or testing WUJI Hand 1, run:

```bash
git submodule update --init src/wuji_mjlab/assets/robots/wuji-description
```

See [asset loading](src/wuji_mjlab/assets/README.md).

## Quickstart (Simulation — No Hardware Required)

Download and unpack the `v2026.12.25` asset bundle (using either GitHub CLI or login-free `curl`):

```bash
# Option A: GitHub CLI
gh release download v2026.12.25 --repo wuji-technology/wuji-mjlab --pattern 'wuji-mjlab-v2026.12.25-assets.zip'

# Option B: curl (no GitHub login required)
curl -fLO https://github.com/wuji-technology/wuji-mjlab/releases/download/v2026.12.25/wuji-mjlab-v2026.12.25-assets.zip

unzip wuji-mjlab-v2026.12.25-assets.zip
if [ -e release-assets ]; then mv release-assets "release-assets.bak-$(date +%Y%m%d%H%M%S)"; fi
mv -T wuji-mjlab-v2026.12.25-assets release-assets
```

Play the pretrained WUJI Hand 2 checkpoints in simulation (add `--viewer viser` on remote SSH servers without a desktop display, or `--video True` to record rollout videos):

```bash
# Cube Reorient (WUJI Hand 2)
pixi run play --task WujiHand2_Reorient \
  --checkpoint-file release-assets/reorient/checkpoints/hand2/model.pt

# PenSpin (WUJI Hand 2)
pixi run play --task WujiHand2_PenSpin \
  --checkpoint-file release-assets/pen_spin/checkpoints/03_continuous_multi_axis/model.pt \
  env.commands.motion.clips_root=release-assets/pen_spin/data/rawdata/clips
```

Run a headless 100-trial CPU MuJoCo ONNX evaluation for `WujiHand2_Reorient`:

```bash
pixi run python -m wuji_mjlab.tasks.reorient.scripts.eval_success_rate \
  release-assets/reorient/checkpoints/hand2/policy.onnx \
  --num-trials 100 --no-viewer --json-output logs/eval/hand2_reorient/result.json
```

Train from scratch (logs to TensorBoard by default; lower `env.scene.num_envs=<N>` to fit smaller GPU memory):

```bash
pixi run train --task WujiHand2_Reorient
pixi run train --task WujiHand2_PenSpin \
  env.commands.motion.clips_root=release-assets/pen_spin/data/rawdata/clips
```

## Tasks

[v2026.12.25 release](https://github.com/wuji-technology/wuji-mjlab/releases/tag/v2026.12.25) · [Download asset bundle](https://github.com/wuji-technology/wuji-mjlab/releases/download/v2026.12.25/wuji-mjlab-v2026.12.25-assets.zip)

Paths below are relative to the unzipped asset bundle.

| Bundle path | Contents |
|---|---|
| `hardware/hand1/`, `hardware/hand2/` | Mounting jigs; Hand 2 is shared by Reorient and PenSpin |
| `reorient/checkpoints/`, `pen_spin/checkpoints/` | `model.pt`, `policy.onnx` and `config.json` per hand for Reorient; the WUJI Hand 2 policies also carry `params/` (training configuration and gain record) |
| `reorient/hardware/` | Cube STEP, 3MF, OBJ, MTL and PNG files |
| `pen_spin/hardware/` | Pen STEP and 3MF files; `tags/` contains tag assets |
| `pen_spin/data/rawdata/clips/`, `pen_spin/data/recipe/` | PenSpin motion data |

| Task | Supported hand | Setup | Train | Deploy |
|---|---|---|---|---|
| [Cube Reorient](src/wuji_mjlab/tasks/reorient/README.md) | WUJI Hand 1 · right / WUJI Hand 2 · right | [Setup](src/wuji_mjlab/tasks/reorient/docs/setup.md) | [Train](src/wuji_mjlab/tasks/reorient/docs/train.md) | [Deploy](src/wuji_mjlab/tasks/reorient/docs/deploy.md) |
| [PenSpin](src/wuji_mjlab/tasks/pen_spin/README.md) | WUJI Hand 2 · right | [Setup](src/wuji_mjlab/tasks/pen_spin/docs/setup.md) | [Train](src/wuji_mjlab/tasks/pen_spin/docs/train.md) | [Deploy](src/wuji_mjlab/tasks/pen_spin/docs/deploy.md) |

### Released Checkpoints

| Task ID | Hand | Control / Physics | Default `num_envs` | Bundle Checkpoint | Notes |
|---|---|---|---|---|---|
| `WujiHand2_Reorient` | WUJI Hand 2 · right | 50 Hz / 200 Hz | `8192` | `reorient/checkpoints/hand2/` | — |
| `WujiHand_Reorient` | WUJI Hand 1 · right | 20 Hz / 100 Hz | `8192` | `reorient/checkpoints/hand1/` | Requires `wuji-description` submodule |
| `WujiHand2_PenSpin` | WUJI Hand 2 · right | 50 Hz / 200 Hz | `16384` | `pen_spin/checkpoints/03_continuous_multi_axis/` | Default recipe: `03_continuous_multi_axis` |

Override `env.scene.num_envs` to scale training memory to your GPU.

## Development

```bash
pixi run -e lint pre-commit-install
```

Run once per clone: registers the local git hooks in `.pre-commit-config.yaml`
(lint, lockfile sync). Every hook runs
`pixi run -e lint ...` against a small dedicated environment -- no hook repo is
fetched from the internet, and installing them never requires the heavy
training environment.

## Contributors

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

## Citation

If you find this project useful, please consider citing:

```bibtex
@software{wuji2026mjlab,
  title={WUJI-MJLab: RL Training for WUJI Hand Dexterous Manipulation},
  author={{Wuji Technology}},
  year={2026},
  url={https://github.com/wuji-technology/wuji-mjlab}
}
```

## License

Apache 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE) for third-party attribution.
