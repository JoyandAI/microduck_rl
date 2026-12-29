# OpenMicroDuck V1 · 强化学习与仿真

这套工程用于飞特 HD-1910 舵机的平足 V1。下载后从 `v1/` 目录运行命令，使用本目录的虚拟环境。任务名包含 `OpenMD`，例如平地行走的 `Mjlab-Velocity-Flat-Backlash-OpenMD`。

## 查看机械模型

本地查看首选 [相对路径 URDF](cad/openmd_v1/urdf/openmicroduck_relative_path.urdf)。请保留整个 [openmd_v1 目录](cad/openmd_v1)，让 `urdf/` 和 [meshes/stl/](cad/openmd_v1/meshes/stl) 保持原有层级。使用 [ROS 路径版](cad/openmd_v1/urdf/openmicroduck.urdf) 时，将 `package://ros_description/` 映射到 `cad/openmd_v1/`。两份文件只在网格路径写法上有区别。

[关节对照表](cad/openmd_v1/control_layout.json) 按策略输出顺序列出 14 个转轴。URDF 中的转矩和速度上限均填为零，仅用于结构参考。训练直接加载 [MuJoCo 机器人和场景](cad/openmd_v1) 与 [HD-1910 m6 参数](vendor/bam/bam/params/hd1910/m6.json)。行走、起立和全身接触任务有各自的碰撞设置。

[原始 MJCF 场景](cad/openmd_v1/openmicroduck_flat_scene.xml)引用[原始机器人](cad/openmd_v1/openmicroduck.xml)，用于查看装配和初始姿态。训练与回放直接读取[任务表](docs/03-recipes.md)对应的 `robot_*.xml` 和 `scene_*.xml`。

## 开始训练与回放

在云端训练起立请从 [AutoDL 起立训练指南](docs/autodl_standup_retrain_guide.md) 开始。另见 [PPO 调参与物理核对](docs/OpenMicroDuck_PPO训练教程.md) 和 [任务、物理模型与公开策略](docs/OpenMicroDuck_retrain_guide.md)。

| 教程 | 在线阅读 | 下载 |
| --- | --- | --- |
| 01　Linux 环境安装与预检 | [Markdown](docs/01-linux.md) | [PDF](docs/01-linux.pdf) |
| 02　行走训练、导出与回放 | [Markdown](docs/02-训练与仿真推理.md) | [PDF](docs/02-训练与仿真推理.pdf) |
| 03　14 个任务与模型选择 | [Markdown](docs/03-recipes.md) | [PDF](docs/03-recipes.pdf) |
| 04　其他动作训练 | [Markdown](docs/04-其他模型训练教程.md) | [PDF](docs/04-其他模型训练教程.pdf) |

[示例策略](policies) 包含行走、站立与跌倒恢复、坐站、触地拾取、右踢和前翻滚。先查 [文件及参考参数](policies/manifest.json)，再用 [SHA-256 清单](policies/SHA256SUMS) 核对下载。公开的 `OpenMD_stand.onnx` 属于 VelStand，单独训练起立请选 `Mjlab-StandUp-Flat-OpenMD`。

[任务注册](src/mjlab_microduck/tasks/__init__.py) · [训练配置](src/mjlab_microduck/tasks/openmd_env_cfg.py) · [模型预检](scripts/check_openmd_training.py) · [测试](tests) · [许可证](LICENSE) · [上游模型声明](LICENSE-MODELS.md) · [BAM 许可证](vendor/bam/LICENSE)
