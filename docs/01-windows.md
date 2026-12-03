# OpenMD V2 训练环境配置（Windows）

搭建环境后，可以在 Windows 上观看 MuJoCo 仿真，也可以用 NVIDIA 显卡训练平足 Walk。以两项检查为准。**回放**要能加载机器人和策略，**训练**还要让 PyTorch 和 Warp 都能在显卡上计算。

## 1　选择设备，获取工程

下表是给首次安装者的建议起点。并行环境越多，显存占用越高。驱动、场景和其他程序也会影响可用显存。

| 用途 | 建议配置 |
|---|---|
| 单机器人 ONNX 回放 | Windows 11 x64，16 GB 内存，50 GB 可用 SSD，支持 OpenGL 的显卡驱动。策略可用 CPU 推理 |
| 在 Windows 尝试训练 | 32 GB 内存，80 GB 可用 SSD，12 GB 及以上显存的 NVIDIA 显卡，建议使用支持 CUDA 12.9 或更新版本的驱动 |
| 长时间并行训练 | 建议 24 GB 或更大显存的 NVIDIA 显卡。可选 AutoDL 等平台的 Linux 单卡实例，参见第 4 节 |

**安装工具。** 打开 PowerShell，逐行运行。Git 用来下载代码，uv 负责安装 Python 和工程依赖。已有对应工具可跳过安装。

```powershell
winget install --id Git.Git -e
winget install --id astral-sh.uv -e
```

重新打开 PowerShell。进入存放工程的父目录，从仓库页面的「克隆」按钮复制 HTTPS 地址。粘贴到提示行，回车下载。

```powershell
git --version
uv --version
$url = Read-Host '仓库 HTTPS 克隆地址'
$branch = Read-Host '输入仓库页面当前选中的 V2 分支名'
git clone -b $branch --single-branch $url microduck_rl
cd microduck_rl
git branch --show-current
```

核对分支名与仓库页面一致。已有工程时，进入含 `pyproject.toml`、`uv.lock` 和 `cad/openmd_v2/` 的目录即可。下文称它为**工程根目录**。

## 2　在 Windows 安装依赖

**所有用户先执行。** uv 按仓库锁文件安装依赖，在工程内创建隔离环境 `.venv`。下文用 `$py` 指向其中的 Python，无需更改 PowerShell 的脚本执行策略。

```powershell
uv python install 3.12
uv sync --locked --python 3.12
$py = '.\.venv\Scripts\python.exe'
& $py -V
& $py -c "import torch; print(torch.__version__, torch.version.cuda)"
```

Windows 默认安装的 PyTorch 可能显示 `2.9.1+cpu None`。**只做 ONNX 回放**可直接进入第 3 节。**准备训练**时，先检查显卡和驱动。

```powershell
nvidia-smi
```

确认表格列出了 NVIDIA 显卡。右上角的 CUDA Version 表示驱动支持的版本。考虑到 Warp 1.12 的内置工具链，本例建议驱动支持 CUDA 12.9 或更高版本，PyTorch 使用 CUDA 12.8 构建。命令无法识别或驱动过旧时，先更新 NVIDIA 驱动并重启。

如果 Python 上一步显示 `None`，将工程里的 PyTorch 换成同版本的 CUDA 构建。其余依赖由锁文件提供。

```powershell
$index = 'https://download.pytorch.org/whl/cu128'
uv pip install --python $py --index-url $index --no-deps `
  'torch==2.9.1+cu128'
```

**后续启动方法。** 使用 `.\.venv\Scripts\` 下的可执行文件，或使用 `uv run --no-sync`。再次同步锁文件可能重装 CPU 版 PyTorch。新开终端后先回到工程根目录并重新设置 `$py`。

[uv 安装说明](https://docs.astral.sh/uv/getting-started/installation/) · [PyTorch CUDA 12.8 安装包](https://download.pytorch.org/whl/cu128/torch/)

## 3　检查 Walk 场景与 GPU

**所有用户执行。** 在工程根目录打开 PowerShell。先确认当前 Python 加载的是本工程的任务和电机模型，再检查训练与 PT 回放使用的物理配置。

```powershell
$py = '.\.venv\Scripts\python.exe'
$task = 'Mjlab-Velocity-Flat-Backlash-OpenMD-V2'
& $py -c "import mjlab_microduck as m; print(m.__file__)"
& $py -c "import bam.model as b, onnxruntime as ort; print(b.__file__, ort.__version__)"
& $py scripts/check_openmd_v2_training.py --task $task --mode both
```

前两条检查应显示当前工程内的 `src`、`vendor/bam` 和 ONNX Runtime 版本。最后一条会输出 `train` 与 `play` 两组结果，逐项对照。

| 检查项 | 预期值 |
|---|---|
| `family` / `actuator_count` | `walk_backlash` / `14` |
| `nq_robot` | `35`，包括浮动基座、14 个主动轴和 14 个被动齿隙轴 |
| `lost_on_entity_build` | `[]`，预期的碰撞体都已装入 |
| `home_contacts` | 同时包含左、右脚底 |

**GPU 训练用户再执行。** 以下多行命令整段复制，包括首尾的引号标记。

```powershell
@'
import torch, warp as wp
assert torch.cuda.is_available(), "PyTorch cannot use CUDA"
x = torch.ones(2, device="cuda:0")
print(torch.cuda.get_device_name(0), x.sum().item())
wp.init()
print(wp.from_torch(x).device)
'@ | & $py -
```

看到显卡名、求和结果 `2.0` 和 `cuda:0` 后，按[训练与仿真推理](02-训练与仿真推理.md)做 64 环境、5 次更新的冒烟实验。只看成品动作时，直接使用该篇末尾的 ONNX 回放命令。

## 4　可选方案　在云端建立训练环境

训练机选择 Linux x86_64、NVIDIA GPU 和持久化数据盘。基础系统需提供显卡驱动、Git、curl，能够访问仓库和 Python 包源。在数据盘下载同一分支，并在工程根目录打开 Bash。

```bash
nvidia-smi
installer=$(mktemp)
curl -LsSf https://astral.sh/uv/install.sh -o "$installer" && sh "$installer"
rm -f "$installer"
export PATH="$HOME/.local/bin:$PATH"
uv sync --locked --python 3.12
source .venv/bin/activate
python - <<'PY'
import torch, warp as wp
assert torch.cuda.is_available()
x = torch.ones(2, device="cuda:0")
print(torch.cuda.get_device_name(0), x.sum().item())
wp.init()
print(wp.from_torch(x).device)
PY
TASK=Mjlab-Velocity-Flat-Backlash-OpenMD-V2
python scripts/check_openmd_v2_training.py --task "$TASK" --mode both
```

已有 uv 时跳过下载安装步骤。Linux x86_64 按锁文件安装 PyTorch 的 CUDA 依赖，以上面的张量测试和第 3 节的物理检查结果为准。

训练时在持久终端中运行，例如 `tmux`。新开终端需重新进入工程并执行 `source .venv/bin/activate`。激活后直接用 `train`、`play`、`tensorboard` 和 `python`。在 Bash 中，多行命令用反斜杠续行。

**下载较慢时。** 在 Ubuntu 上可通过所在网络的 Ubuntu 软件源镜像安装 apt 软件包。选择与实例发行版代号相同的源，保留签名校验。AutoDL 实例若提供 `/etc/network_turbo`，可在克隆 GitHub 前用 `source /etc/network_turbo` 启用平台的学术资源加速。随后重新打开干净终端执行 uv 安装。重复使用同一块数据盘时，可把 `UV_CACHE_DIR` 设在盘上以复用已下载的包。保留项目的 `uv.lock`，同一虚拟环境的安装命令一次运行一条。

## 5　云端训练后怎样打开真实回放

从第二册导出步骤取得同一轮的 PT 和 ONNX。以下两条路线任选一种。

**回 Windows 桌面看动作。** 从实例文件管理器下载选中的 `model_*.pt`、同轮导出的 ONNX 和训练参数。在 Windows 打开相同版本的工程。按[训练与仿真推理](02-训练与仿真推理.md)第 7 节，把 `--checkpoint-file` 和 `--walking` 分别指向这两份文件。先看 PT，再在独立 MuJoCo 窗口用 W、空格比较提速与停下的过程。训练曲线另下载对应的 TensorBoard 事件文件。

**留在无桌面的 Linux 实例。** 在有 apt 安装权限的 Ubuntu 终端安装虚拟显示器、键盘控制工具和软件渲染驱动。普通账户在两条 apt 命令前加 `sudo`。

```bash
apt-get update
apt-get install -y xvfb xauth x11-xkb-utils xkb-data xdotool \
  libgl1-mesa-dri libglx-mesa0 libglfw3 libstdc++6
```

在工程根目录的 Bash 中执行。粘贴训练产物的实际路径，每次用新输出目录。两次回放分别启动私有虚拟显示器，均采用软件 OpenGL 成像。PT 的策略计算可继续用 GPU。在 Ubuntu x86_64 上，下面的命令会检查系统 C++ 库，仅在回放子进程中将它优先加载，使 Mesa 使用匹配的库。原有预加载项仍然生效。

```bash
source .venv/bin/activate
read -r -p '已选中的 PT 路径：' PT
read -r -p '从同一 PT 导出的 ONNX 路径：' ONNX
OUT="logs/walk-replay-$(date +%Y%m%d-%H%M%S)"
replay_env=()
lib=/usr/lib/x86_64-linux-gnu/libstdc++.so.6
if [[ -r "$lib" ]]; then
  replay_env=("LD_PRELOAD=$lib${LD_PRELOAD:+:$LD_PRELOAD}")
fi
env "${replay_env[@]}" python scripts/check_walk_replay.py \
  --pt "$PT" --onnx "$ONNX" --out "$OUT"
```

成功后打开 `$OUT/result.json`。下载 `pt/` 和 `onnx/` 中的 PNG 可看到两个原生窗口。`onnx/control.csv` 逐拍记录 61 维观测与 14 维动作。确认 `obs_48` 中的速度指令经历 0 → 0.05 → 0.10 → 0 m/s。截图和指令验证了回放链路，步态仍需按第二册第 8 节验收。[验收脚本](../scripts/check_walk_replay.py)

**遇到黑窗或进程提前退出。** 查看 `pt/viewer.log`、`onnx/viewer.log` 和对应的 `xvfb.log`。若出现 `swrast`、`GLIBCXX` 错误，先核对本节的 Mesa 包与系统 C++ 库路径，再用新的输出目录重试。

## 6　依赖清单与故障定位

安装依赖时使用[工程声明 pyproject.toml](../pyproject.toml)和[版本锁文件 uv.lock](../uv.lock)。给 AI 或技术支持排查时，可附上这两份文件及下面的清单。锁文件记录完整的版本、平台条件和下载校验值。

| 作用 | 本教程使用的依赖 |
|---|---|
| 解释器、训练环境和 PPO | Python 3.12 x64、mjlab 1.3.0、rsl-rl-lib 5.0.1 |
| GPU 计算 | PyTorch 2.9.1、warp-lang 1.12.0。Windows GPU 示例选 `2.9.1+cu128` |
| 物理仿真 | mujoco 3.10.0、mujoco-warp 3.8.1、仓库内 BAM 和 [HD-1910 m6 参数](../vendor/bam/bam/params/hd1910/m6.json) |
| 导出、推理和看板 | onnx、onnxscript、onnxruntime、tensorboard |
| 开发者测试 | pytest。需要时运行 `uv pip install --python $py pytest`，再按[任务配方和测试](03-recipes.md)选测试文件 |

**可复制给 AI 的排查要求**

> 我正在安装 OpenMD V2。请先确认我需要 CPU 回放还是 GPU 训练。按工程的 pyproject.toml 和 uv.lock 检查 Python、显卡驱动、PyTorch CUDA 构建、Warp 和项目安装位置。根据最早出现的报错，每次只调整一个问题，并给出验证命令。安装完成后检查 Walk 的 train、play 配置和 14 路执行器。

| 现象 | 先检查什么 |
|---|---|
| 找不到 V2 任务或 m6 | 检查分支、工程根目录和第 3 节打印的导入位置 |
| 显卡可见，PyTorch 无法用 CUDA | 对照 `torch.version.cuda` 与驱动版本。输出 `None` 时按第 2 节安装 GPU 构建 |
| 报找不到网格或哈希不一致 | 重新获取同一版本的完整 CAD、网格和 XML，保持相对路径 |
| 冒烟通过，大规模训练显存不足 | 减少并行环境数再试，记录显存峰值，或转用更大显存的云实例 |
