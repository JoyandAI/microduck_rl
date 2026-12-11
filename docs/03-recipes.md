# OpenMicroDuck V2 任务配方与测试

第一次训练请先完成 [OpenMD V2 训练与仿真推理](02-训练与仿真推理.md)。本册用于查配方和验收项。分步训练见[第四册《其他模型训练教程》](04-其他模型训练教程.md)。训练、导出和测试在工程根目录的 Linux Bash 中运行。图形回放请用 Linux 桌面或 Windows 桌面，环境准备见[第一册](01-linux.md)，两端回放命令见[第二册](02-训练与仿真推理.md)第 7 节。

## 01　先选任务、场景和训练起点

任务 ID 的写法是 `Mjlab-任务简名-OpenMD-V2`。训练、PT 回放、导出时使用同一个 ID。下表的轮数按 PPO 更新计，供 4096 个并行环境参考。独立 MuJoCo 回放同样传入 `--task`，由任务装配场景 XML 和该动作需要的接触对。

| 目标 | 任务简名 | XML 族 | 参考轮数 |
|---|---|---|---:|
| Walk 行走教师 | `Velocity-Flat-Backlash` | `walk_backlash` | 15,000 |
| StandUp 起身教师 | `StandUp-Flat` | `stand` | 15,000 |
| VelStand 行走、站立与恢复 | `VelStand-Flat-Backlash` | `allcollisions_backlash` | 见第 04 节 |
| 坐下再站起 | `SitStand-Flat` | `stand` | 8,000 |
| 嘴尖够地再回站 | `GroundPick-Flat` | `stand` | 12,000 |
| 右脚踢球 | `BallKick-Flat-Right` | `stand` | 4,000 |
| 前翻滚训练基线 | `Roulade-Flat` | `stand` | 6,000 |

**日常走停和跌倒恢复只需一份 VelStand。** 在 `walk` 槽加载 `OpenMD_v2_walk.onnx`，设置 `stand = "none"`。松杆站立、倒地起身和继续走都由同一份策略完成。两位教师的 PT 用于训练，教师 ONNX 供单项回放和评估。坐站单独使用 SitStand。[推理权重](../policies/)

**按接触部位选 XML。** Walk 要测足底支撑与齿隙。倒地后头壳、下颌和机身都会触地，VelStand 同时需要全身碰撞和齿隙。`stand` 也包含外壳碰撞。踢球时训练环境还会放置球体。单独打开机器人 XML 只能检查机身几何。[任务与场景映射](../src/mjlab_microduck/tasks/openmd_v2_env_cfg.py) · [MJCF 生成器](../src/mjlab_microduck/robot/openmd_v2/build_models.py)

## 开训前验证地面支撑与头脚自碰撞

倒地收腿时，脚板可能先于脚底软垫顶住下颌。轮滑起身时，刀架也可能先于轮胎碰到头壳。只看机器人是否穿过地板，无法判断这些部位是否真的会互相挡住。

| 动作 | 训练与回放需要验证的接触 |
|---|---|
| 平足 StandUp、VelStand、前翻滚（含 QuietHead） | 左右脚各自的软垫和硬脚板 × 5 个头部表面，共 20 对。直立时由两块软垫接地；收腿时硬脚板也能推开头部。 |
| 轮滑起身 | 4 个轮子和左右各一个刀架 × 5 个头部表面，共 30 对。返回站姿时确认四轮接地。 |
| 走路、踢球等 | 依据该任务的脚型和动作检查足底、球或其他目标物。新增动作若会把脚带到头边，再在该动作下验证头脚接触。 |

在工程根目录执行以下命令，将 `task` 换成目标任务的完整 ID。两种模式的 `head_foot_pair_count` 应与上表相符，`lost_on_entity_build` 应为空。前者统计求解器已配置的头脚接触对，后者核对装配时是否丢了几何体。两条结果的 `robot_contact_sha256` 也应一致。下方的测试再用左右收腿姿态读取实际接触力。

```bash
source .venv/bin/activate
uv pip install --python .venv/bin/python pytest
task=Mjlab-StandUp-Flat-OpenMD-V2
python scripts/check_openmd_v2_training.py --task "$task" --mode both
python -m pytest -q tests/test_v2_recovery_contact_models.py
```

**怎样判断起身成功。** 用同一初态比较训练场景、PT 回放与独立 MuJoCo。先看脚收向头部时哪两个表面接触、是否有法向力。随后单独看双脚对地承重和头壳对地卸载；脚顶着下颌产生的内力不能计为地面支撑。改变碰撞网格后重做这两项检查。[任务配置](../src/mjlab_microduck/tasks/openmd_v2_env_cfg.py) · [接触对定义](../src/mjlab_microduck/robot/toe_contact.py)

## 02　读出当前配方，再改一个奖励

以右踢为例。先打印任务工厂实际生成的配置。奖励表显示训练开始时的权重，课程中的阶段设置还会调整权重或采样范围。

```bash
source .venv/bin/activate
python - <<'PY'
from mjlab_microduck.tasks.openmd_v2_env_cfg import TASKS
t = next(t for t in TASKS if t.name == "BallKick-Flat-Right")
env, agent = t.env_cfg(False), t.rl_cfg()
print(t.task_id, t.family.value, env.actions["joint_pos"].scale)
print("steps", agent.num_steps_per_env, "lr", agent.algorithm.learning_rate)
for name, term in env.rewards.items():
    if term is not None:
        print(name, term.weight)
print("curriculum", list(env.curriculum))
PY
```

**右踢奖励。** `ball_forward_velocity` 权重 12，鼓励把球向前踢。`ball_speed_overshoot` 权重 −4，限制超出目标的球速。`support_foot_grounded` 权重 2，鼓励左脚承重。[踢球配方](../src/mjlab_microduck/tasks/microduck_ball_kick_env_cfg.py) · [奖励函数](../src/mjlab_microduck/tasks/mdp.py)

1. 使用默认配置训练，固定种子和球位。记录首次触球的脚、球的前向与侧向速度、支撑脚接触时间和踢后站稳时间。
2. 若球速达标但经常跌倒，先确认左脚接触信号有效，再单独提高支撑奖励。惩罚函数若返回正成本，用负权重。若返回负数，用正权重。看板上惩罚项的加权值应小于或等于零。
3. 换实验名，先跑 64 环境 × 5 轮。正式训练后，用同一球位与两侧偏移球位复测。再按 0.5 秒交给 VelStand，观察它接住动作的第一步。

## 03　怎样训练其余平足动作

下面以右踢从零开始。先做碰撞审计，再冒烟。记下本次 PT 路径，用桌面回放确认训练场景后再开始正式训练。换项目时同时替换任务名、实验名和预算。

```bash
set -euo pipefail
source .venv/bin/activate
export CUDA_VISIBLE_DEVICES=0 MICRODUCK_WARM_START=0
export MICRODUCK_TASK_NAMED_RUNS=0
unset MICRODUCK_RUN_DIR_NAME
task=Mjlab-BallKick-Flat-Right-OpenMD-V2
exp=logs/rsl_rl/openmd_v2_ballkick_flat_right
tag="kick-check-$(python -c 'import uuid; print(uuid.uuid4().hex)')"
python scripts/check_openmd_v2_training.py --task "$task" --mode both
train "$task" --gpu-ids '[0]' --env.scene.num-envs 64 \
  --agent.max-iterations 5 --agent.save-interval 5 \
  --agent.logger tensorboard --agent.run-name "$tag"
shopt -s nullglob
runs=("$exp"/*_"$tag")
[[ ${#runs[@]} == 1 ]]
pt="${runs[0]}/model_4.pt"
test -s "$pt"
printf '%s\n' "$pt"
```

在有桌面的 Linux 机器打开这一份 PT。若另开终端或下载到另一台机器，请激活相同版本的工程环境，重新设置 `task` 和 `pt`。Windows 桌面使用第二册第 7 节的回放入口。看到球和机器人正常加载后，再回原训练终端运行正式训练命令。

```bash
play "$task" --checkpoint-file "$pt" --num-envs 1 --device cpu --viewer native
```

```bash
train "$task" --gpu-ids '[0]' --env.scene.num-envs 4096 \
  --agent.max-iterations 4000 --agent.logger tensorboard \
  --agent.run-name kick-base
```

**SitStand。** 速度指令区填 `[1,0,0]` 请求坐下，填零请求站起。目标姿态逐渐过渡，腿姿、高度、下降速度共同约束落座。连测坐下、坐住、站起、站住，观察坐下是否过猛，以及头颈是否持续顶限。[坐站配方](../src/mjlab_microduck/tasks/microduck_sitstand_env_cfg.py)

**GroundPick。** 速度指令区编码周期相位。4 秒周期内先奖励嘴尖靠近地面和竖直朝下，再奖励腿、颈回到站姿。分别在 2.8 秒和 4 秒交接，测嘴尖最低净空、头壳触地力和回站倾角。夹物成功还需验证嘴巴闭合及物体离地。[拾取配方](../src/mjlab_microduck/tasks/microduck_ground_pick_env_cfg.py)

**Roulade。** 奖励带支撑的前向转动进度，过头后检查落地姿态。逐帧看侧翻、头颈目标角和实测角、足底接管。发布的前翻滚用于回放对照，其原始训练 XML 和奖励快照尚待核实。若要减小落地后的甩头，可另选 `Roulade-QuietHead-Flat` 冷启动 10,000 轮。[翻滚配方](../src/mjlab_microduck/tasks/microduck_roulade_env_cfg.py) · [头颈收势配方](../src/mjlab_microduck/tasks/openmd_v2_quiet_roulade.py)

## 04　VelStand 怎样兼顾行走和起身

**开发者配方。** PPO 根据任务奖励更新学生。行为克隆再让学生向教师给出的关节动作靠近。直立时以 Walk 为参照，倒地时以 StandUp 为参照。推理只需学生 ONNX。

| 阶段 | 输入与操作 |
|---|---|
| 训练两位教师 | Walk 和 StandUp 各训练 8,000 轮，再各续到 15,000。Walk 要测零速和转向。StandUp 奖励高度、直立与腿姿，要分俯卧、仰卧和侧卧测成功率。 |
| `base` 训练 15,000 轮 | 设置 `OPENMD_V2_WALK_TEACHER` 和 `OPENMD_V2_STAND_TEACHER` 指向两份教师 PT。用 Walk PT 初始化学生，首次跨任务加载设 `MICRODUCK_WARM_START=1` 重置课程计数。 |
| `recovery` 追加 5,000 轮 | 移除热启动变量，从学生 PT 恢复累计轮数。倒姿中将一半原俯卧样本改成仰卧，并允许 ±20° 滚转。继续使用两位教师。 |
| `supine` 追加 10,000 轮 | 启用贴地重置和教师成功示范。每 2,000 轮对照走停、倒地恢复和续走。 |

**最后一段怎样使用示范？** 在全部重置中，15% 为静止贴地仰卧，5% 为静止贴地俯卧。在识别为仰卧的帧，起身教师可见完整的关节状态和上一拍动作，速度指令仍置零。每个模仿小批次约 20% 取自教师成功起身轨迹。这样即便学生反复卡在地上，也能学到翻身到撑起之间的动作。

按仰卧帧看 `expert_bc_supine_rmse`，按示范样本看 `expert_bc_demo_mse`。误差下降后，仍需测实际承重与步速。[起身奖励](../src/mjlab_microduck/tasks/microduck_standup_env_cfg.py) · [联合奖励](../src/mjlab_microduck/tasks/microduck_velstand_env_cfg.py) · [贴地重置](../src/mjlab_microduck/tasks/velstand_contact_recovery.py) · [教师输入与模仿损失](../src/mjlab_microduck/tasks/distill.py)

## 05　用两份自训 PT 训练学生

在同一个 Bash 终端分段运行。输入两位教师的 PT 路径。先检查起身教师能否在 VelStand 场景中从九种仰卧姿态恢复，并生成示范。示范生成器会把机器人实际接触配置的指纹写入同名 JSON。换教师或改变接触配置后，重新采集九种姿态，再进入示范训练阶段。[示范生成器](../scripts/build_v2_supine_demos.py) · [三阶段入口](../scripts/train_velstand.py)

```bash
set -euo pipefail
source .venv/bin/activate
read -r -p 'Walk teacher PT: ' OPENMD_V2_WALK_TEACHER
read -r -p 'StandUp teacher PT: ' OPENMD_V2_STAND_TEACHER
export OPENMD_V2_WALK_TEACHER OPENMD_V2_STAND_TEACHER
teachers=(--walk "$OPENMD_V2_WALK_TEACHER" --stand "$OPENMD_V2_STAND_TEACHER")
mkdir -p logs
root=$(mktemp -d -p logs velstand-XXXXXXXX)
demo="$root/demos.npz"
script=scripts/train_velstand.py
python scripts/build_v2_supine_demos.py \
  --stand "$OPENMD_V2_STAND_TEACHER" --output "$demo"
python "$script" base "${teachers[@]}" --total 5 --num-envs 64 --out "$root/check"
```

冒烟通过后从教师正式起跑。每段结束，输入该段最后一个 `model_*.pt` 的路径。运行目录必须新建。每 250 轮保存一次，段末也保存。

```bash
python "$script" base "${teachers[@]}" --out "$root/base"
read -r -p 'Completed base PT path: ' a
python "$script" recovery "${teachers[@]}" --student "$a" --out "$root/recovery"
read -r -p 'Completed recovery PT path: ' b
python "$script" supine "${teachers[@]}" --student "$b" --demos "$demo" \
  --out "$root/supine"
```

三段依次完成第 04 节列出的训练量。手动设置 `--total` 时填写学生的累计目标。中断时沿用原阶段，`--student` 指向最新完整 PT，`--out` 换新目录。入口按保存的采样步数扣除已完成更新。PT 回放和导出沿用本窗口的教师变量，任务选 `Mjlab-VelStand-Flat-Backlash-OpenMD-V2`。

## 06　怎样验证走停、恢复与动作交接

**先用 CPU 复测发布模型。** VelStand 已通过项目实机测试。下列命令只用独立 MuJoCo，写入机身倾角、高度、接触力、速度和模型指纹。它采用标称动力学、50 Hz 控制和倍率 1.0。[评估入口](../scripts/evaluate_v2_behavior.py)

```bash
source .venv/bin/activate
python scripts/evaluate_v2_behavior.py velstand \
  policies/OpenMD_v2_walk.onnx --out logs/velstand.json
python - <<'PY'
import json
from pathlib import Path
r = json.loads(Path("logs/velstand.json").read_text())
for key in ("stable_poses", "walk_release_push_walk"):
    print(key, r[key])
PY
```

| 测试 | 怎样读结果 |
|---|---|
| 仰卧和俯卧各测 0、±1、±5、±10、±20° 滚转 | 每组运行 6 秒。按 `poses` 中每个姿态的 `stable_at_end` 分别统计仰卧和俯卧成功数。 |
| 前进 → 松杆 → 推倒 → 再前进 | 对比推前与恢复后的实速；检查松杆阶段是否停稳、推倒后能否重新承重。 |

**站稳判据。** 最后连续 0.5 秒内，基座距站姿高度不超过 15 mm，倾角 ≤15°，双足对地合力 >1 N，头部对地合力 ≤0.5 N。恢复能力和速度跟踪分别记录。[判据实现](../scripts/compare_v2_standup_replay.py)

**拾取交接测试。** 定量脚本使用 Walk 教师接回。查看结果中 `cycles` 两个结束相位，再在图形回放中换用 VelStand 学生观察交接。

```bash
python scripts/evaluate_v2_behavior.py ground-pick \
  policies/OpenMD_v2_ground_pick.onnx \
  --walk policies/OpenMD_v2_walk_teacher.onnx --out logs/pick.json
```

## 07　按改动选择测试

**先检配置，再看动作。** 另开 Bash 终端，回到工程根目录，以默认教师配置运行测试。配置测试核对关节、传感器、奖励输入和初始化条件。行为评估把策略放进场景，检验它完成动作的效果。修改共享资产后，两项都做。

| 修改内容 | 优先运行的测试 | 接着观察 |
|---|---|---|
| URDF、关节方向、碰撞形状 | [物理资产](../tests/test_openmd_v2_assets.py)和[任务配置](../tests/test_openmd_v2_tasks.py) | 训练与回放审计中 `lost_on_entity_build` 为空，HOME 两足承重，14 个主动轴顺序一致 |
| 坐站、拾取、踢球的命令或接触 | [任务配置](../tests/test_openmd_v2_tasks.py) | 坐站是否平稳，头壳和下颌接触是否可见，球在最近出生点是否与脚趾分离 |
| VelStand 倒姿、教师输入或成功示范 | [贴地姿态](../tests/test_v2_contact_recovery.py)和[示范学习](../tests/test_velstand_supine_distill.py) | 18 种倒姿、推倒后续走，并单测左右侧倒 |

```bash
source .venv/bin/activate
unset OPENMD_V2_WALK_TEACHER OPENMD_V2_STAND_TEACHER
uv pip install --python .venv/bin/python pytest
python -m pytest -q tests/test_openmd_v2_tasks.py
python -m pytest -q tests/test_v2_contact_recovery.py \
  tests/test_velstand_supine_distill.py
```

**策略导出后再测一次。** 取一帧有速度指令、身体倾斜和关节偏差的 61 维输入，同时送入 PT 和原始 ONNX。比较 14 路输出，再核对限幅版的目标角。保留各自哈希。板端倍率、滤波、HOME、舵机顺序都要和选定策略对应。记录最小关节余量、贴近边界的持续时间和动作结束后的姿态。

**更新教师示范时。** 第 05 节生成的 NPZ 保存 61 维观测与 14 维动作。同名 JSON 记录示范、起身教师、XML 和机器人接触配置的指纹。变更起身教师或场景后，需要重新采样示范。运行[阶段配置测试](../tests/test_velstand_stages.py)检查教师选择、重置比例和指纹校验。

## 附录　FastRun 前向快跑

FastRun 采用平足全碰撞齿隙场景，独立冷启动。目标是按前向指令提速并平稳交回走站策略。侧向速度和偏航指令只在很小范围内采样。[快跑任务与课程](../src/mjlab_microduck/tasks/openmd_v2_fast_run.py) · [快跑测试](../tests/test_v2_fast_run.py)

| 开始轮次 | 前向指令范围 | 观察重点 |
|---:|---|---|
| 0 | 0.10–0.30 m/s | 单腿支撑、另一腿能否向前摆 |
| 2,000 | 0.18–0.38 m/s | 实速是否随指令提高 |
| 4,000 | 0.28–0.44 m/s | 是否拖脚、腾空或偏航 |
| 6,000 | 0.38–0.48 m/s | 髋偏航余量、减速和切回走站 |

线速度跟踪权重 4，髋膝摆动权重 2。摆动奖励随实际前向速度调整。离地时间项鼓励交替迈步，双脚持续腾空受到惩罚。

```bash
source .venv/bin/activate
task=Mjlab-FastRun-Flat-OpenMD-V2
python -m pytest -q tests/test_v2_fast_run.py
python scripts/infer_policy.py --task "$task" \
  --walking policies/OpenMD_v2_walk.onnx --walking-label VelStand \
  --walking-b policies/OpenMD_v2_fast_run.onnx --walking-b-label FastRun \
  --action-scale 1.0 --new-cmd-obs
```

在 Linux 或 Windows 的 MuJoCo 窗口按 W/S 调整速度，C 切换策略，空格清零速度。先试低速切换，再逐步加速。发布模型回放中曾观察到两侧髋偏航实际角度接近止点。逐轴记录目标角和实测角，复核止点余量及持续时间后再评估实机使用。

要自行训练，按第 03 节替换为本页任务 ID，重新审计和冒烟。正式预算 8,000 轮，在 4,000 和 8,000 轮附近取检查点，用相同速度序列对照。
