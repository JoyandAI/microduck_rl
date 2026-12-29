# OpenMicroDuck V1 任务、物理模型与策略

## 训练哪一个任务

准备在云端首次训练时，从 [AutoDL 起立训练指南](autodl_standup_retrain_guide.md)开始。若已经有 V1 的训练环境，直接查[14 个任务的 ID、机器人 XML 与实验目录](03-recipes.md)。所有命令均从已激活虚拟环境的 `v1/` 目录运行。

| 目标 | 选择依据 | 入口 |
|---|---|---|
| 平地行走 | 实测有传动空行程时，优先比较带齿隙与普通模型。保持相同指令和地面。 | [行走训练与导出](02-训练与仿真推理.md) |
| 从坐姿、俯卧或仰卧起身 | 使用独立的 `Mjlab-StandUp-Flat-OpenMD`，逐个初态检查双脚能否承重。 | [起立训练与回放](04-其他模型训练教程.md) |
| 行走、停车和跌倒恢复 | 选择 VelStand 的地形及齿隙版本。先准备两份教师 PT。 | [联合走站配方](../src/mjlab_microduck/tasks/microduck_velstand_env_cfg.py) |
| 坐站、低头够地、踢球或前翻滚 | 先核对命令含义、支撑面和结束姿态。左右踢分别训练，球位随踢球脚改变。 | [其他动作的训练与评估](04-其他模型训练教程.md) |
| 更换脚底、舵机或结构件 | 复查质量分布、足底碰撞、关节零位和执行器反馈，再选择已有策略或重新训练。 | [PPO 训练与物理核对](OpenMicroDuck_PPO训练教程.md) |

训练、PT 回放和 ONNX 导出都使用同一个完整 ID。`Flat` 与 `Rough` 表示地形，`Backlash` 表示包含被动齿隙关节。多个变体可共用实验目录，文件名相同的检查点未必使用相同模型。用[任务注册表](../src/mjlab_microduck/tasks/__init__.py)和[环境工厂](../src/mjlab_microduck/tasks/openmd_env_cfg.py)核对任务。

## 实机部署参考

[六份示例 ONNX](../policies/)用于推理和动作对照。[策略清单](../policies/manifest.json)的 `models` 给出文件与 SHA‑256，`policy_reference` 列出运行参数。先按[校验清单](../policies/SHA256SUMS)确认文件，再核对控制器实际选择的槽位。

```bash
(cd policies && sha256sum -c SHA256SUMS)
python scripts/check_openmd_training.py --onnx policies/OpenMD_stand.onnx
```

- **分清走与站。** 参考配置在非零速度时使用 `OpenMD_walk.onnx`，在零速度时切换到 `OpenMD_stand.onnx`。后者属于 VelStand。若只训练了独立 StandUp，就不能据此判断行走到站立的切换效果。
- **核对动作和零位。** 按[主动轴映射](../cad/openmd_v1/control_layout.json)核对控制器的 14 路动作。`home_deg` 含嘴部，策略只输出左腿、头颈、右腿的动作。按关节名匹配，并检查角度与弧度换算、IMU 方向和 50 Hz 控制周期。
- **分开核对倍率和滤波。** 分别读取 `action_scale`、`standing_action_scale`、`head_lowpass` 与 `legs_lowpass`。训练执行器的拟合增益、策略动作倍率和控制板滤波各自生效。低头够地策略已包含踝部增益，外部重复缩放会改变目标角。
- **核对切换。** 记录控制器版本、原配置和实际加载的模型哈希。先在仿真中分别测试两个策略，再观察非零指令、清零、再次起步时的关节目标变化。接口检查只能确认形状和数值，动作仍需逐项验收。

## 续训与教师文件

继续 PPO 训练需要兼容的 `.pt`。保留完整任务 ID、随机种子、源码版本、运行目录下的 `params/env.yaml`、`params/agent.yaml`、选中的 PT 和导出的 ONNX。若清单只标注了任务系列，就不能从文件名推断具体地形、齿隙版本或训练轮次。

VelStand 默认启用专家行为克隆。[教师配置](../src/mjlab_microduck/tasks/distill.py)中的 `checkpoint_path` 指向本地起立教师，`anchor_checkpoint_path` 指向本地行走教师。两份均需 PT。留空时默认的外部教师可能与 V1 结构或训练条件不匹配。先各自回放并确认观测、动作顺序和归一化统计，再训练联合策略。教师、学生初始化权重和同任务续训检查点是三个不同用途。
