# OpenMD V1 训练环境配置（Linux）

这套工程面向使用飞特 HD‑1910 舵机的 OpenMicroDuck V1。在 Linux x86_64 上用一张 NVIDIA GPU 训练，在有图形桌面的机器上用 MuJoCo 查看动作。只检查 URDF 或运行已有 ONNX 时可以使用 CPU。

## 1　取得 V1 工程

在持久存储目录打开 Bash。通过 Git 获取时，执行下面两条命令。若已收到压缩包，解压到 `microduck_rl` 目录下，确认目录结构为 `microduck_rl/v1/`，再执行第二条。

```bash
git clone -b openmd-training --single-branch \
  https://github.com/JoyandAI/microduck_rl.git
cd microduck_rl/v1
```

**后续命令都从 `microduck_rl/v1` 执行。** 这里有独立的 [依赖清单](../pyproject.toml)、[版本锁](../uv.lock) 和 [任务注册表](../src/mjlab_microduck/tasks/__init__.py)。确认当前目录与模型文件。

```bash
pwd
ls pyproject.toml uv.lock scripts/check_openmd_training.py
ls cad/openmd_v1/urdf/*.urdf
ls cad/openmd_v1/{robot_walk_backlash,robot_stand}.xml
```

## 2　安装 Python 3.12 和依赖

准备好 [uv](https://docs.astral.sh/uv/getting-started/installation/) 后，在上一步的 `v1` 目录运行以下命令。`uv` 会在这里创建 `.venv`，按锁文件安装工程和随附的 BAM 执行器模型。

```bash
uv --version
uv sync --locked --python 3.12
source .venv/bin/activate
python - <<'PY'
import sys
from pathlib import Path
import bam, mjlab_microduck

for module, folder in [(bam, "vendor/bam"), (mjlab_microduck, "src")]:
    path = Path(module.__file__).resolve()
    print(path)
    assert path.is_relative_to(Path(folder).resolve())
print(sys.executable)
PY
```

两条导入路径应分别包含 `v1/vendor/bam` 和 `v1/src`。新开终端时，先 `cd microduck_rl/v1`，再 `source .venv/bin/activate`。若路径指向其他工程，请退出那个虚拟环境，返回本目录重新同步并激活。

## 3　检查模型、执行器和示例策略

```bash
python scripts/check_openmd_training.py
python scripts/check_openmd_training.py \
  --registered-task Mjlab-Velocity-Flat-Backlash-OpenMD
python scripts/check_openmd_training.py --onnx policies/OpenMD_walk.onnx
```

第一条检查 [HD‑1910 m6 参数](../vendor/bam/bam/params/hd1910/m6.json)、任务注册和物理模型。看到 `HD-1910 m6 OK` 和代表任务的模型函数名后，继续检查行走任务与示例策略。最后一条用 CPU 输入零观测和扰动观测，正常输出包含 `[1,61] -> [1,14] OK` 及文件的 SHA‑256。

如果只想检查装配，请打开[相对路径 URDF](../cad/openmd_v1/urdf/openmicroduck_relative_path.urdf)。复制到其他机器时保留 [openmd_v1](../cad/openmd_v1/) 整个目录，确保 `urdf/` 与 `meshes/stl/` 的相对位置不变。训练直接读取[预制 MJCF](../cad/openmd_v1/)，无需重新生成。

## 4　验证训练机

```bash
nvidia-smi
python - <<'PY'
import torch
import warp as wp

assert torch.cuda.is_available(), "PyTorch cannot access CUDA"
print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))
print(torch.ones(1, device="cuda:0").item())
wp.init()
print(wp.get_device("cuda:0"))
PY
```

确认能看到显卡型号、计算结果 `1.0` 和 Warp 的 CUDA 设备。若驱动可见而 Python 未找到 GPU，检查容器的 GPU 挂载、`CUDA_VISIBLE_DEVICES` 和虚拟环境。无图形桌面的训练机可以无头训练，并用 Viser 回放 PT。运行独立 MuJoCo 窗口时需桌面会话和可用的 OpenGL。

下一步进入[训练与仿真推理](02-训练与仿真推理.md)，用 64 个环境做 5 次更新。
