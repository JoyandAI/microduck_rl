# OpenMicroDuck V1 PPO 训练教程

本教程以 HD‑1910 平地行走为例，说明如何判断问题来自机械模型、奖励设置还是回放接口。首次安装见 [AutoDL 起立训练指南](autodl_standup_retrain_guide.md)，完整的行走训练命令见[训练与仿真推理](02-训练与仿真推理.md)。以下命令均在已激活虚拟环境的 `v1/` 目录运行。

## 1. 从 CAD 交付到可训练的物理模型

沿用原装配时，训练直接加载[预制 MJCF](../cad/openmd_v1/)。更换打印件、轴承、传动或脚底后，先保留原装配作为对照，核实以下四组数据。

| 核对对象 | 怎样核对 |
|---|---|
| 结构和网格 | 以实机装配为准，把固定在一起的螺丝、轴承座等归入对应运动连杆。用[相对路径 URDF](../cad/openmd_v1/urdf/openmicroduck_relative_path.urdf)和[各零件 STL](../cad/openmd_v1/meshes/stl/)检查父子关系、局部原点、缩放和左右方向。整机合并网格不能保留关节运动关系。 |
| 质量和惯量 | 记录电池、打印填充率和轴承数量。按相同装配状态称重。将固定子件并入所属刚体，先把惯量变换到同一坐标系和同一质心，再逐连杆比较。质量用 kg，长度用 m，kg·mm² 换算为 kg·m² 时乘 10⁻⁶。检查主惯量为正且满足三角不等式。 |
| 零位与行程 | 按[主动轴映射](../cad/openmd_v1/control_layout.json)逐轴施加小正角位移，观察摆动方向。对照 [HOME](../src/mjlab_microduck/robot/openmd_constants.py) 和关键帧，检查双脚是否平放、坐下时是否穿插、IMU 安装方向是否一致。分别记录模型行程、机械限位和控制板保护。 |
| 触地与传动 | 打开碰撞显示，检查足底厚度、轮廓与支撑面。走路重点看两脚，起身与翻滚还要看膝部、躯干和头壳。记录同一供电条件下的往返目标角与实测角，核对零偏、延迟和反向空行程。 |

### 核对原始模型与训练场景

[源场景](../cad/openmd_v1/openmicroduck_flat_scene.xml)引用[源机器人](../cad/openmd_v1/openmicroduck.xml)。检查 `INIT`、`STAND`、`SIT`、`FOLD` 四个关键帧。源模型每帧有 21 个位置量，包括浮动基座的 7 个量和 14 个关节角。带齿隙的模型还包含被动轴，动作维数仍为 14。

训练和回放直接读取 [V1 模型目录](../cad/openmd_v1/) 中的五套机器人与场景。按[任务表](03-recipes.md)选择对应文件。URDF 供核对装配使用，修改 URDF 不会更新训练模型。

下面的命令只读编译两份行走场景。先看整机质量、关节数量和关键帧，再逐项比较刚体质量、质心、主惯量与惯性主轴方向。若另选含球场景，场景总质量还会包括球。

```bash
python - <<'PY'
from pathlib import Path
import mujoco as mj

root = Path("cad/openmd_v1")
for name in ("scene_walk.xml", "scene_walk_backlash.xml"):
    model = mj.MjModel.from_xml_path(str(root / name))
    print(name, "kg", model.body_mass.sum(), "nq/nv/nu", model.nq, model.nv, model.nu)
    print("keys", [model.key(i).name for i in range(model.nkey)])
    for i in range(1, model.nbody):
        print(model.body(i).name, model.body_mass[i], model.body_ipos[i],
              model.body_inertia[i], model.body_iquat[i])
PY
```

这两份场景的 `nq/nv/nu` 应分别为 `21/20/14` 和 `35/34/14`。被动轴穿插在主动轴之间，比较关节数据时按名称对齐。编译成功后再做静置、落脚和倒地回放，记录接触几何体、承重、穿透和倾角。单看躯干高度容易把趴倒误判为站稳。

## 2. 核实 HD‑1910 和齿隙反馈

```bash
python scripts/check_openmd_training.py
```

核对 `HD-1910 m6 OK` 和 `Mjlab-Velocity-Flat-Backlash-OpenMD` 对应的 `get_openmd_walk_backlash_spec`。[执行器配置](../src/mjlab_microduck/robot/microduck_constants.py)选用 `hd1910`、`m6`、`kp_fw=5`，训练供电范围为 7.1～7.9 V。[标定文件](../vendor/bam/bam/params/hd1910/m6.json)内的 `sts3215` 指控制律。修改该字段会改变拟合含义，`kp_fw` 也不能直接当作板端增益。

- 连杆质量和惯量写入刚体。转子折算惯量、负载摩擦及电压限制需结合 [BAM 实现](../vendor/bam/bam/mjlab.py)核对，避免把同一项在 XML 和执行器里算两次。
- [带齿隙 Walk](../cad/openmd_v1/robot_walk_backlash.xml)的标称峰峰值为 2°。排查观测差异时，在静止状态保持主动轴不变，单独给左踝被动轴增加 0.010 rad 和 0.10 rad/s。关闭噪声并对齐延迟后，对应编码器的位置和速度应分别增加相同的量。对照[训练观测](../src/mjlab_microduck/tasks/backlash.py)和[独立回放](../src/mjlab_microduck/replay_scene.py)。
- 比较两种执行器模型时，先固定同一 ONNX、场景、HOME、倍率和指令，只换执行器。若要判断重新训练是否更好，再固定奖励、种子和采样预算分别训练。两次实验回答的问题不同。

## 3. 用一次对照实验调整奖励

PPO 的 Actor 根据观测给出动作，Critic 估计未来回报。先用默认配方得到基线，再一次只改一个因素。以行走为例，可从[环境工厂](../src/mjlab_microduck/tasks/openmd_env_cfg.py)和[速度配方](../src/mjlab_microduck/tasks/microduck_velocity_env_cfg.py)查到任务实际使用的奖励与课程。

| 现象 | 先排查 | 同时记录 |
|---|---|---|
| 拖脚或抬腿过高 | 核对 `foot_height_scan` 在新脚底上的零点。检查 `foot_clearance`、`foot_swing_height` 各自的目标高度和生效条件。 | 足尖净空、滑移、实际速度。站住也能减少部分运动代价。 |
| 原地踏步或左右步态不对称 | 分别统计两脚触地和离地时刻，区分直行、转弯和零指令。若引入交替奖励，检查原地踏步能否得分。 | 同时看两脚支撑时间、前进距离、偏航和转向误差。 |
| 停车后抖动 | 检查是否采到了精确零指令，查看 `standing_leg_vel` 生效条件，分开回放行走和站立策略。 | 停稳时间、再次起步、受扰恢复，以及切换瞬间的目标角。 |
| 高分但走不远 | 分开看线速度跟踪贡献、速度误差、回合长度和跌倒终止。 | 对所有候选使用同一段指令，连同提前跌倒的试验一起统计。 |

**示例实验。** 先确认足底高度测量正确，再判断是否有必要调整抬脚高度。配方里 `foot_clearance` 和 `foot_swing_height` 的目标均为 0.02 m。试验组只改变 `cfg.rewards["foot_clearance"].params["target_height"]`，另一项和 PPO 参数保持不变。用相同地面、配对种子和训练预算比较结果。若拖脚减少但前进速度也下降，应重新审视两项奖励的配合。

**核对权重方向。** [奖励函数](../src/mjlab_microduck/tasks/mdp.py)中，`neck_joint_vel_deadband_l2` 返回非负代价，配负权重。`head_droop_penalty` 自身返回非正值，配正权重。用一组满足要求和一组违规的状态验证带权结果，违规不能得到更高分。

**核对课程时点。** 每次 PPO 更新采样 24 步，课程步数按每个环境累计。行走的 `action_rate_l2` 权重从 −0.1 分阶段降至 −1.0。曲线在切换点突然下降时，对照 `action_rate_weight` 和速度误差，检查是否过早压制迈步。调整课程项时同步核对阶段表，运行时的阶段值会覆盖初始权重。

## 4. 从短训到独立回放

按[行走训练流程](02-训练与仿真推理.md)先用单卡、64 个环境完成 5 次更新，确认无非有限数值并能导出，再跑正式训练。保留同一运行的多个 PT。结合 `Train/mean_episode_length`、`Episode_Reward/track_linear_velocity`、`Metrics/twist/error_vel_xy` 和跌倒次数选候选。总回报持续上升时，仍需核对实际位移和停车表现。

比较 PT 与 ONNX 时，先向包含归一化的 PyTorch Actor 和[导出器](../scripts/export.py)生成的 ONNX 输入同一批原始 61 维观测。逐关节记录动作差和最大绝对误差。若首帧已经不同，检查输入顺序、单位、归一化和 HOME。若前几帧一致后逐步分叉，再查接触、执行器、反馈延迟与积分步长。

以下示例用随附行走策略，向前给定 0.3 m/s，按 50 Hz 回放 250 步。这里的速度是目标值。`--save-csv` 保存输入观测和原始动作，独立查看实际位移时仍需观察场景或记录基座轨迹。

```bash
mkdir -p exports
python scripts/infer_policy.py \
  --scene cad/openmd_v1/scene_walk_backlash.xml \
  --walking policies/OpenMD_walk.onnx --action-scale 0.7 \
  --lin-vel-x 0.3 --headless-steps 250 \
  --save-csv "exports/walk_$(date +%Y%m%d_%H%M%S).csv"
```

比较闭环行为时依次测试静止、直行、转向和停车，固定初态与观察时长。记录跌倒前的有效时长，避免把很短的轨迹当成偏航较小。更换机械结构后，先固定同一策略复测，再决定是否改奖励或重新训练。设备侧核对见[实机部署参考](OpenMicroDuck_retrain_guide.md#实机部署参考)。
