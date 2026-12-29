# OpenMD V1 任务配方与测试

选动作时看完整任务 ID，选训练文件时再看实验目录。多个任务会共用目录，尤其是带齿隙与普通行走。训练、PT 回放和导出三步要传入完全相同的 ID。

## 1　14 个训练任务

[任务注册表](../src/mjlab_microduck/tasks/__init__.py)给出可用 ID。[环境工厂](../src/mjlab_microduck/tasks/openmd_env_cfg.py)将任务与机器人、强化学习配置和实验目录关联起来。下表的 XML 位于 [cad/openmd_v1](../cad/openmd_v1/)，实验目录位于 `logs/rsl_rl/`。

| 动作 | 完整任务 ID | 机器人 XML | 实验目录 |
|---|---|---|---|
| 平地行走 | `Mjlab-Velocity-Flat-OpenMD` | `robot_walk.xml` | `openmd_velocity` |
| 平地行走，带齿隙 | `Mjlab-Velocity-Flat-Backlash-OpenMD` | `robot_walk_backlash.xml` | `openmd_velocity` |
| 独立起立 | `Mjlab-StandUp-Flat-OpenMD` | `robot_stand.xml` | `openmd_stand` |
| 平地走站与恢复 | `Mjlab-VelStand-Flat-OpenMD` | `robot_allcollisions.xml` | `openmd_velstand` |
| 崎岖走站与恢复 | `Mjlab-VelStand-Rough-OpenMD` | `robot_allcollisions.xml` | `openmd_velstand` |
| 平地走站，带齿隙 | `Mjlab-VelStand-Flat-Backlash-OpenMD` | `robot_allcollisions_backlash.xml` | `openmd_velstand` |
| 崎岖走站，带齿隙 | `Mjlab-VelStand-Rough-Backlash-OpenMD` | `robot_allcollisions_backlash.xml` | `openmd_velstand` |
| 平地坐站 | `Mjlab-SitStand-Flat-OpenMD` | `robot_stand.xml` | `openmd_sitstand` |
| 崎岖地形坐站 | `Mjlab-SitStand-Rough-OpenMD` | `robot_stand.xml` | `openmd_sitstand` |
| 平地低头够地 | `Mjlab-GroundPick-Flat-OpenMD` | `robot_stand.xml` | `openmd_ground_pick` |
| 崎岖地形低头够地 | `Mjlab-GroundPick-Rough-OpenMD` | `robot_stand.xml` | `openmd_ground_pick` |
| 右脚踢球 | `Mjlab-BallKick-Flat-OpenMD-Right` | `robot_stand.xml` | `openmd_ball_kick_right` |
| 左脚踢球 | `Mjlab-BallKick-Flat-OpenMD-Left` | `robot_stand.xml` | `openmd_ball_kick_left` |
| 前翻滚 | `Mjlab-Roulade-Flat-OpenMD` | `robot_stand.xml` | `openmd_roulade` |

`Flat` 和 `Rough` 选择地形。`Backlash` 引入被动齿隙关节，策略仍只控制 14 个主动轴。行走场景以脚底接触地面，所有联合走站任务还要模拟倒地恢复时的全身接触。同一机器人 XML 可以派生多个任务，例如 GroundPick 添加喙尖定位点，BallKick 另加球和左右脚的初始球位。

## 2　六份示例 ONNX

[策略清单](../policies/manifest.json)保存每个文件的来源、哈希和参考配置。若 `task_id` 为空，只按动作系列对照，训练地形和齿隙变体需要额外的训练记录确认。

| 文件 | 如何使用 |
|---|---|
| [OpenMD_walk.onnx](../policies/OpenMD_walk.onnx) | 平地带齿隙行走。示例运行时倍率 `0.7`。 |
| [OpenMD_stand.onnx](../policies/OpenMD_stand.onnx) | VelStand 站立与恢复。示例配置在零速度时切入此槽，倍率 `1.0`。独立起立请另训 StandUp。 |
| [OpenMD_sitstand.onnx](../policies/OpenMD_sitstand.onnx) | 用同一个模型在坐下和站起之间切换。 |
| [OpenMD_ground_pick.onnx](../policies/OpenMD_ground_pick.onnx) | 低头够地再回站。踝部增益 `0.37` 已在图内，外部不要重复乘。 |
| [OpenMD_kick_right.onnx](../policies/OpenMD_kick_right.onnx) | 右脚踢球。需要左踢时选表中独立的左脚任务。 |
| [OpenMD_roulade.onnx](../policies/OpenMD_roulade.onnx) | 前翻滚。观察翻转轴、触地顺序和落地姿态。 |

在已配置的 Linux 机器上，从仓库上一级执行。先按[校验清单](../policies/SHA256SUMS)验证文件，再用 CPU 检查六份策略的输入输出。

```bash
cd microduck_rl/v1
source .venv/bin/activate
(cd policies && sha256sum -c SHA256SUMS)
for model in policies/OpenMD_*.onnx; do
  python scripts/check_openmd_training.py --onnx "$model" || break
done
```

每个文件都应通过校验，输出 61 维观测到 14 维动作及各自哈希。相同的输入输出维数只说明接口形状一致，任务的命令语义、训练场景和关节顺序仍需分别核对。

## 3　从结构到训练的核对顺序

1. **结构与路径。** [原始 URDF](../cad/openmd_v1/urdf/openmicroduck.urdf) 通过 `package://ros_description/` 查找网格，ROS 环境需要能解析该包名。普通文件查看器使用[相对路径版](../cad/openmd_v1/urdf/openmicroduck_relative_path.urdf)和[配套 STL](../cad/openmd_v1/meshes/stl/)。训练直接读取表中的 XML。[原始 MJCF](../cad/openmd_v1/openmicroduck.xml)和[场景](../cad/openmd_v1/openmicroduck_flat_scene.xml)供对照装配与初态。修改 URDF 不会更新训练模型。
2. **主动轴与零位。** 对照[关节映射](../cad/openmd_v1/control_layout.json)和[训练 HOME](../src/mjlab_microduck/robot/openmd_constants.py)。策略依次输出左腿 5 轴、头颈 4 轴、右腿 5 轴。设备的 `home_deg` 还包含嘴部，按名称匹配，避免右腿错位。
3. **观测与执行器。** 61 维输入由 48 维自身状态和 13 维命令组成，命令依次为速度 3 维、头部姿态 4 维、身体姿态 6 维。按任务核对命令用途，并检查 [BAM m6](../vendor/bam/bam/params/hd1910/m6.json)。示例运行时头部与腿部低通参数分别为 `0.5` 和 `0.7`，与训练执行器参数分开记录。
4. **动作验证。** 按[训练与仿真推理](02-训练与仿真推理.md)完成短训和导出，比较多个 PT 在同一组指令下的表现。回放检查时保留初始姿态、场景、倍率和指令。文件校验及仿真结果不能替代实机验收。
