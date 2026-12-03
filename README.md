# OpenMicroDuck · OpenMD V2 强化学习

在 Linux 上训练平足 Walk、导出 ONNX 并向 Linux 控制板交付策略；MuJoCo 回放可选 Linux 或 Windows。首次使用按顺序跟练前两册，从示例策略、5 轮冒烟到正式训练。第三册用于查配方和测试，第四册讲起身、联合走站、轮滑等其他动作。

| 教程 | 在线阅读 | 下载阅读 |
| --- | --- | --- |
| 训练环境配置（Linux） | [Markdown](docs/01-linux.md) | [PDF](docs/01-linux.pdf) |
| OpenMD V2 训练与仿真推理 | [Markdown](docs/02-训练与仿真推理.md) | [PDF](docs/02-训练与仿真推理.pdf) |
| 任务配方和测试 | [Markdown](docs/03-recipes.md) | [PDF](docs/03-recipes.pdf) |
| 其他模型训练教程 | [Markdown](docs/04-其他模型训练教程.md) | [PDF](docs/04-其他模型训练教程.pdf) |

## 示例策略

[推理模型](policies/)包含基础行走和起身教师，以及走站恢复、坐站、低头够地、踢球、前翻滚和快跑。核对[文件清单与参考参数](policies/manifest.json)和[校验值](policies/SHA256SUMS)。清单中的文件名相对 policies 目录解析。参考参数用于对照仿真和控制器，安装前按设备核实 HOME、行程和滤波。前翻滚的逐轴输出保护需单独核实。

**真机走停与跌倒恢复只需一份 VelStand 策略。** 将 `walk` 槽指向 [OpenMD_v2_walk.onnx](policies/OpenMD_v2_walk.onnx) 在设备上的路径，设置 `stand = "none"`、`action_scale = 1.0`。松杆时仍由 VelStand 站立，跌倒后由同一策略起身。

**训练与仿真。** `Mjlab-VelStand-Flat-Backlash-OpenMD-V2` 是任务 ID，用于选择场景和训练配置。两份教师 ONNX 可用于单项回放。只看基础行走时，选 `OpenMD_v2_walk_teacher.onnx`，任务 ID 为 `Mjlab-Velocity-Flat-Backlash-OpenMD-V2`。自行训练 VelStand 时，准备 Walk 和 StandUp 两位教师的 PT 检查点。

## 开发入口

[机械资产与关节映射](cad/openmd_v2/) · [MJCF 与生成器](src/mjlab_microduck/robot/openmd_v2/) · [HD-1910 m6](vendor/bam/bam/params/hd1910/m6.json) · [V2 任务表](src/mjlab_microduck/tasks/openmd_v2_env_cfg.py) · [测试](tests/)

本项目基于 Pollen Robotics 的 Microduck RL、mjlab 和 BAM。详见[许可证](LICENSE)、[上游模型声明](LICENSE-MODELS.md)和 [BAM 许可证](vendor/bam/LICENSE)。
