# 方块翻转 · 训练

[English](train.md) · [任务首页](../README_zh.md) · [硬件搭建](setup_zh.md) · [训练](train_zh.md) · [部署](deploy_zh.md)

## 环境与任务选择

先完成[环境安装](../../../../../README_zh.md#安装)。以下所有命令均在**仓库根目录**运行。

| 任务 ID | 手型 / 控制频率 |
|---|---|
| `WujiHand_Reorient` | WUJI Hand 1，右手，20 Hz |
| `WujiHand2_Reorient` | WUJI Hand 2（已发布手套模型），右手，50 Hz |

WUJI Hand 2 使用 PyPI 包 [wuji-hand2-2-description](https://pypi.org/project/wuji-hand2-2-description/2026.12.21/) 中的已发布手套 MJCF `mjcf/right_with_glove.xml`，
与转笔相同。
上游底座是实体根节点，工装与腕部标签附着在该节点；
`palm_rot_6d` 观测读取手掌 body，而不是实体根节点。详见[资源加载说明](../../../assets/README.md)。

## 开始训练

`WujiHand2_Reorient` 的默认配置：8,192 个环境、
200 Hz 物理仿真（`sim_dt=0.005`、`decimation=4`，50 Hz 控制）、
每环境 50 步、PPO 4 个 epoch、32 个 mini-batch、固定学习率 `1.5e-4`、
扰动 ramp-up `0.6`、4,000 次迭代、256x1 GRU actor 加 MLP head、MLP critic、
policy history length 1，以及 EMA alpha `0.3`。`WujiHand2_Reorient` 与
`WujiHand_Reorient` 默认均写入 TensorBoard。

如需使用 W&B，请传入 `--agent.logger wandb`，通过 `WANDB_PROJECT`（优先）或
`--agent.wandb-project` 指定项目名，并配合 `WANDB_API_KEY`、本机 `wandb login`
或 `WANDB_MODE=offline`：

```bash
export WANDB_PROJECT=your-wandb-project
# 或传入 --agent.wandb-project your-wandb-project
# 认证可使用 WANDB_API_KEY、本机 `wandb login` 或 WANDB_MODE=offline
read -rsp "W&B API key: " WANDB_API_KEY
export WANDB_API_KEY
pixi run train --task WujiHand2_Reorient --agent.logger wandb --agent.upload-model False
```

`--agent.upload-model False` 表示 checkpoint 只保存在本地。去掉该参数，最后一次迭代的
checkpoint 会作为模型文件上传到 W&B；无论是否上传，本地 `.pt` 都会照常周期性写入。
模型检查点与日志保存在 `logs/rsl_rl/<experiment_name>/<timestamp>_<run_name>/` 下。

将 `--task` 改为上表中的 ID 即可训练另一手型。通过点号参数覆盖任务默认值，例如：

```bash
pixi run train --task WujiHand2_Reorient \
  env.scene.num_envs=<num_envs> agent.max_iterations=<iterations>
```

可通过 `--config your.yaml` 复用任务与参数配置，格式见 `wuji_mjlab.utils.train_config_utils`。

## 回放

回放时使用与训练一致的任务 ID。下面以 WUJI Hand 2 50 Hz 为例：

以下示例中的尖括号路径必须替换为本地真实文件；checkpoint 应保留同目录下的 `params/agent.yaml` 与 `params/env.yaml`。

```bash
pixi run play --task WujiHand2_Reorient --checkpoint-file "<path-to-ckpt.pt>"
```

## 导出 ONNX

WUJI Hand 2 导出要求 checkpoint 来自手套任务 `WujiHand2_Reorient`。

```bash
# 统一导出入口：自动识别 Reorient 运行并导出 policy.onnx（含 wuji_policy_identity 元数据）与配套 config.json
pixi run export-onnx "<path-to-ckpt.pt>"
```

`--filename` 可指定导出 ONNX 的相对文件名。配置写在 ONNX 旁边：文件名为 `policy.onnx` 时是 `config.json`，其他文件名则是 `<文件名>.config.json`（例如 `policy_hand2_right.onnx.config.json`），所以多份策略可以放在同一目录。保留与策略一起导出的配置。

WUJI Hand 2 的导出还会往 `config.json` 写入三个增益字段，部署时以 MIT_V2 模式把它们写入手：

| 键 | 单位 |
|---|---|
| `kp_nm_per_rad` | N·m/rad |
| `kd_nm_s_per_rad` | N·m·s/rad |
| `torque_limit_nm` | N·m |

每个键是 20 个数的列表，顺序与该文件的 `joint_order` 一致。它们不是由代码现算的：训练开始时把仿真模型的增益记入 `params/actuator_gains.yaml`，导出直接从该文件取值，所以训练之后代码里的增益再改，也不会改变已导出的策略。记录里的 `joint_order` 必须与策略的关节顺序逐项一致，不一致或记录损坏时导出会中止。
没有该记录的运行（例如本版本之前训练的 checkpoint）无法导出：请使用本版本资源包里的策略，或用本版本的代码重新训练。请把 `params/` 与 checkpoint 一起保留。部署会拒绝缺少这些字段的 WUJI Hand 2 策略；请使用本 release 资源包中的策略，或用本 release 的代码训练并导出你自己的策略。

独立导出器支持 MLP 和现代 `RNNModel` GRU actor checkpoint，无需创建训练环境。
GRU 导出需要运行目录中的 `params/agent.yaml`，用它恢复 actor 结构、观测归一化和
输出分布，并严格加载完整 actor state。也要保留 `params/env.yaml`：导出器
从中读取 `history_len`、控制参数及写入 ONNX metadata 的 Hand 2 策略身份。
统一入口 `pixi run export-onnx`（`wuji_mjlab.rl.onnx_export`）会自动识别
Reorient 运行并转发到 Reorient 导出器，写入 `wuji_policy_identity` 与 Hand 2
执行器增益。

actor-only Hand 2 GRU 运行的图接口均为 float32：输入 `obs [1,69]`、
`h_in [1,1,256]`，输出 `actions [1,20]`、`h_out [1,1,256]`。
`config.json` 从环境记录 `history_len: 1`，并新增：

```json
"recurrent": {
  "rnn_type": "gru",
  "hidden_size": 256,
  "num_layers": 1,
  "input_name": "h_in",
  "output_name": "h_out"
}
```

GRU 配置还包含顶层 `episode_length_s`，从 `params/env.yaml` 原值读取
（这些运行是 `50.0`）。该值必须是正有限数；缺失或无效时会在导出图之前明确拒绝。

其他正整数隐藏维度和层数使用 `[num_layers,1,hidden_size]`。调用方必须将本次
`h_out` 传入下一控制周期的 `h_in`；episode reset、手动重启或达到
`episode_length_s` 对应的训练 episode 超时时清零。成功切换目标和单目标超时
都不清零；单目标超时不是 episode 超时。导出后的验证会提供全部输入，打印所有
图输入/输出及动作向量。MLP 导出仍只有 `obs` 输入，配置不含 `recurrent` 或
`episode_length_s`。LSTM 和旧版 `memory_a`/`memory_s` checkpoint 会被明确
拒绝，不会按 MLP 静默导出。


## 评测

无桌面/无显示器服务器请加 `--no-viewer`（参考紧邻的无窗口命令）。省略 `--hand`、`--success-hold-steps` 或 `--goal-switch-delay` 时，脚本会从配套 `config.json` 自动推断（WUJI Hand 2 为 `hand2` / `13` / `50`；WUJI Hand 1 为 `hand1` / `5` / `20`）。`--seed` 默认为 `0` 以保证目标序列可复现（传 `--seed none` 可关闭固定种子）。

```bash
# 交互式评测（从 config.json 自动推断 hand2 / hold=13 / delay=50）
pixi run python -m wuji_mjlab.tasks.reorient.scripts.eval_success_rate "<path-to-policy.onnx>"

# 无窗口评测并保存 JSON 结果
pixi run python -m wuji_mjlab.tasks.reorient.scripts.eval_success_rate "<path-to-policy.onnx>" \
  --hand hand2 --success-hold-steps 13 --goal-switch-delay 50 --seed 0 \
  --num-trials 100 --no-viewer --json-output "artifacts/eval/<run>/result.json"
```

将 `<run>` 替换为本次评测的运行名。`--json-output` 指定结构化 JSON 的路径；`cube_motion_log.csv` 和 `eval_results.json` 也写入同一父目录，目录会自动创建。未传 `--json-output` 时，伴生文件会写入系统临时目录下的独立子目录（`<tempdir>/wuji-reorient-eval/...`），不会污染模型目录。不同评测运行请使用不同目录。

## 开发参考

目标朝向使用腕部 AprilTag 坐标系；相关 site 见 `mdp/observations.py` 的 `*_wrist_tag` 定义。

```bash
pixi run list-envs
pixi run python -m wuji_mjlab.tasks.reorient.scripts.view_task WujiHand2_Reorient
```

### 目录结构

- `mdp/` — 任务项。
  - `cage.py` — 掌心相对的 抓握约束空间几何。
  - `command_visualization.py` — 目标可视化。
  - `commands.py` — SO(3) 目标命令。
  - `event_impl/` — 事件实现。
  - `_env_utils.py` — 环境 ID 辅助函数。
  - `runtime_state.py` — 逐环境状态。
  - `actions.py` / `observations.py` / `rewards.py` / `terminations.py`
    / `curriculums.py` / `metrics.py` — mjlab 任务项。
  - `events.py` — 事件导出。
  - `types.py` — 课程报告类型。
- `reorient_terms.py` — 任务项构造器。
- `reorient_env_cfg.py` — 环境配置。
- `reorient_constants.py` — 任务位姿常量。
- `config/wuji_hand/` — WUJI Hand 1 配置。
  - `env_cfgs.py` — 环境配置。
  - `rsl_rl/ppo.py` — PPO 训练器配置。
  - `__init__.py` — 任务注册。
- `config/wuji_hand2/` — WUJI Hand 2 配置。
  - `env_cfgs.py` — 环境与回放配置。
  - `hand2_constants.py` — link1–link3 碰撞胶囊表、执行器增益与力限表及机器人/方块初始位姿常量。
  - `hand2_overrides.py` — 装置模型注入、物理参数、执行器增益与力限应用、软外壳碰撞覆盖与手掌外壳凸包。
  - `rsl_rl/ppo.py` — PPO 训练器配置。
  - `__init__.py` — 任务注册。
- `tooling/` — 评测与导出工具。
  - `cage_pose_check.py` — 抓握约束空间位姿检查。
  - `eval_core.py` — Python 策略评测。
  - `eval_display.py` — 评测显示。
  - `scene_builder.py` — 评测场景构建。
  - `onnx_export_core.py` — ONNX 策略导出。
  - `validate_obs_vs_sim.py` — 仿真与部署比较。
  - `capsule_overlay_check.py` — 交互检查碰撞胶囊与碰撞网格 的实际凸包。
  - `hand2_check_scene.py` — 交互场景辅助函数。
- `scripts/` — 命令行入口。

### 对外接口

**环境配置**:
- `make_reorient_env_cfg()` → `ManagerBasedRlEnvCfg`（与机器人无关的基线）
- `wuji_hand_reorient_env_cfg(play: bool = False)` → WUJI Hand 硬件配置覆盖
- `wuji_hand2_reorient_env_cfg()` → WUJI Hand 2 硬件配置覆盖

**强化学习配置**:
- `wuji_hand_reorient_ppo_runner_cfg()` → RSL-RL PPO 训练器配置
- `wuji_hand2_reorient_ppo_runner_cfg()` → RSL-RL PPO 训练器配置

绕过 runner 手动创建训练模式环境时，在首次 step 前设置 `env.max_common_steps = agent_cfg.max_iterations * agent_cfg.num_steps_per_env`。标准训练入口、`view_task` 和 `play_runner` 已处理各自所需配置。

**通过程序调用评测**:
- `from wuji_mjlab.tasks.reorient.tooling.eval_core import EvalConfig, EvalResult, run_eval`
- 把填好的 `EvalConfig` 传给 `run_eval()`，读回结构化的 `EvalResult`（success_rate、drop_rate、各次试验结果等）
- `run_eval()` 返回 `EvalResult`；若要写出单独的结构化 JSON 文件，调用者需自行保存 `result.to_json()`。

**已注册的任务 ID**（见 `config/wuji_hand/__init__.py` 与
`config/wuji_hand2/__init__.py`）：
- `WujiHand_Reorient` — WUJI Hand 1，右手，20 Hz
- `WujiHand2_Reorient` — WUJI Hand 2（已发布手套模型），右手，200 Hz
  物理 / 50 Hz 控制部署配方（`decimation=4`）

**通过程序调用评测**（无需命令行，适合批量评测）：

```python
from pathlib import Path
from wuji_mjlab.tasks.reorient.tooling.eval_core import EvalConfig, run_eval

result = run_eval(
  EvalConfig(
    onnx_path=Path("logs/rsl_rl/wuji_reorient_hand2/<run>/policy.onnx"),
    hand="hand2",
    success_hold_steps=13,
    goal_switch_delay=50,
    seed=0,
    num_trials=50,
    no_viewer=True,
  )
)
print(f"success_rate = {result.success_rate:.2%}")
print(f"mean min ori error = {result.mean_min_ori_error_rad:.3f} rad")

# 使用每次试验的数据进行自定义分析
for trial in result.trials:
  if trial.status == "success":
    print(f"trial {trial.trial_idx}: t_first_succ={trial.time_to_first_success_s:.2f}s")
```

下一步：按 [部署](deploy_zh.md) 导出或选取策略并部署到真机。
