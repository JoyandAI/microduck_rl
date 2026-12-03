# OpenMD V2 训练环境配置（Linux）

在 Linux 上完成 PPO 训练、导出 ONNX，并把验收过的策略交给机器鸭的 Linux 控制器。MuJoCo 可在 Linux 或 Windows 桌面观看；无桌面的云机也能打开虚拟窗口，保存实际画面和按键记录。

## 1　选择训练机并取得工程

| 用途 | 环境与建议配置 |
|---|---|
| 训练和导出 | Ubuntu 22.04 x86_64、NVIDIA GPU。建议 32 GB 内存、80 GB 可用 SSD、12 GB 或以上显存。4096 个并行环境建议从 24 GB 显存起试 |
| 云机训练 | 可用 AutoDL 等 Linux GPU 实例。将工程、虚拟环境和训练日志放在持久化数据盘，预留检查点空间 |
| 桌面仿真 | Linux 或 Windows x64、有 OpenGL 驱动和图形会话。单机器人 ONNX 可用 CPU 推理 |
| 真机部署 | 能运行适配 OpenMD V2 控制程序的 Linux 板。训练用 GPU 和 Python 环境留在训练机 |

在训练机的 Bash 中执行。Ubuntu 普通账户在 `apt-get` 前加 `sudo`，云机 root 账户直接执行。

```bash
apt-get update
apt-get install -y git curl ca-certificates
nvidia-smi
```

表格应列出训练用显卡。驱动建议支持 CUDA 12.9 或更高；`nvidia-smi` 右上角显示的是驱动支持的 CUDA 版本。

进入准备存放工程的父目录，下载公开训练分支。使用其他远端时，填写其仓库页面上的 HTTPS 地址和对应训练分支。

```bash
git clone --branch openmd-training --single-branch \
  https://github.com/JoyandAI/microduck_rl.git microduck_rl
cd microduck_rl
git branch --show-current
git rev-parse --short HEAD
```

本教程的**工程根目录**含有 `pyproject.toml`、`uv.lock`、`cad/openmd_v2/`。保留提交号，方便在另一台电脑取得同一版场景和回放脚本。AutoDL 若提供 `/etc/network_turbo`，可在克隆前用 `source /etc/network_turbo` 启用平台加速。

## 2　在 Linux 安装锁定依赖

从工程根目录运行。先检查 `uv --version`；已安装 uv 可直接运行第二段。在刚启用过网络加速的实例中，可另开一个终端进行安装。

```bash
installer=$(mktemp)
curl -LsSf https://astral.sh/uv/install.sh -o "$installer" && sh "$installer"
rm -f "$installer"
export PATH="$HOME/.local/bin:$PATH"
uv --version
```

```bash
uv sync --locked --python 3.12
source .venv/bin/activate
python -V
python -c "import sys; print(sys.executable)"
python -c "import mjlab_microduck as m; print(m.__file__)"
python -c "import bam.model as b; print(b.__file__)"
```

`uv sync` 会获取兼容的 Python 3.12，按锁文件安装工程及其依赖。前三个路径应分别指向当前工程内的 `.venv/`、`src/`、`vendor/bam/`。同一虚拟环境的安装命令一次运行一条。

**新开一个 Bash 后**，重新进入工程目录并执行 `source .venv/bin/activate`。激活后可直接运行 `train`、`play`、`tensorboard` 与 `python`。长时间训练可放在 `tmux` 会话，SSH 断开后能重新连接。[uv 安装说明](https://docs.astral.sh/uv/getting-started/installation/)

## 3　检查 GPU 和 Walk 物理配置

先确认 PyTorch 真能在 GPU 上计算，再把这个 GPU 张量交给 Warp。复制完整代码块到已激活的 Bash。

```bash
python - <<'PY'
import torch
import warp as wp
assert torch.cuda.is_available(), "PyTorch cannot use CUDA"
x = torch.ones(2, device="cuda:0")
print(torch.__version__, torch.version.cuda)
print(torch.cuda.get_device_name(0), x.sum().item())
wp.init()
print(wp.from_torch(x).device)
PY
```

看到 CUDA 构建、显卡名、求和结果 `2.0` 和 `cuda:0` 后，核对 Walk 训练和 PT 回放的机器人。

```bash
task=Mjlab-Velocity-Flat-Backlash-OpenMD-V2
python scripts/check_openmd_v2_training.py --task "$task" --mode both
```

| 输出项 | `train` 和 `play` 都应满足 |
|---|---|
| `family`、`actuator_count` | `walk_backlash`、14 路主动轴 |
| `nq_robot` | 35，含浮动基座、14 个主动轴及 14 个被动齿隙轴 |
| `lost_on_entity_build` | 空列表，预期的碰撞体均已装入 |
| `home_contacts` | 同时包含左、右脚底 |

接下来完成第 4 节的系统图形依赖，然后跟随[训练与仿真推理](02-训练与仿真推理.md)第 4 节运行 64 环境 × 5 次更新，导出同一份检查点，并验收两端回放。

## 4　配置 Linux 的 MuJoCo 窗口

**Linux 桌面。** 在已登录图形会话的终端中执行。Ubuntu 普通账户在包管理命令前加 `sudo`。安装后，按[第二册](02-训练与仿真推理.md)第 7 节启动原生窗口；可从实例下载同一轮的 PT 和 ONNX 到 Linux 桌面观看。

```bash
apt-get install -y libglfw3 libgl1-mesa-dri libglx-mesa0 libstdc++6
```

**自动验收或无桌面的 Linux 实例。** 无需配置远程桌面。安装以下软件包后，第二册第 4 节的冒烟命令会用 Xvfb 依次打开 PT 原生窗口和独立 ONNX 窗口。即使训练机有桌面，要运行这项自动验收也需安装全套。

```bash
apt-get update
apt-get install -y xvfb xauth x11-xkb-utils xkb-data xdotool \
  libgl1-mesa-dri libglx-mesa0 libglfw3 libstdc++6
```

验收结果放在当次训练目录的 `replay/`。打开 `result.json` 看两个进程载入的文件、哈希与截图。打开 `onnx/control.csv` 检查 61 维观测、14 维动作以及 `obs_48` 的指令顺序 0 → 0.05 → 0.10 → 0 m/s。[回放验收脚本](../scripts/check_walk_replay.py)

若出现黑窗或 `swrast`、`GLIBCXX` 错误，先检查上述包，再看 `pt/viewer.log`、`onnx/viewer.log` 和相邻的 `xvfb.log`。第二册的无桌面命令会在 Ubuntu x86_64 上仅向回放子进程提供系统 C++ 运行库。

## 5　可选　配置 Windows 桌面仿真

如果在 Linux 训练、在 Windows 观察动作，先安装 Git 和 uv。打开 PowerShell 执行两条命令，安装后重新打开终端。

```powershell
winget install --id Git.Git -e
winget install --id astral-sh.uv -e
```

获取与训练机相同的代码。两端使用相同的仓库地址与分支，在提示处填入训练机第 1 节输出的提交号，然后安装本地回放依赖。

```powershell
git clone --single-branch --branch openmd-training `
  https://github.com/JoyandAI/microduck_rl.git microduck_rl
cd microduck_rl
$rev = Read-Host '训练机的 Git 提交号'
git checkout --detach $rev
uv sync --locked --python 3.12
$py = ".\.venv\Scripts\python.exe"
& $py -c "import mujoco, onnxruntime; print(mujoco.__version__)"
```

已有相同版本的工程时可从安装依赖开始。显卡驱动需支持 OpenGL。只做独立 ONNX 回放时可使用 CPU 版 PyTorch；PT 桌面回放也可指定 `--device cpu`。

把 Linux 实例中选定的 `model_*.pt` 和从它导出的 ONNX 一起下载，保留原检查点名。在[第二册](02-训练与仿真推理.md)第 7 节选 Windows 命令，将两个路径分别交给 `--checkpoint-file` 与 `--walking`。先看库内示例时可直接使用仓库的[Walk 教师权重](../policies/OpenMD_v2_walk_teacher.onnx)。

## 6　将验收过的策略交给 Linux 控制板

策略由板上已安装、适配本机的控制程序载入。公开的成品走停与跌倒恢复使用一份 VelStand 文件 `OpenMD_v2_walk.onnx`；基础 Walk 教师用于单项回放。先在 Linux 工程根目录核对随仓库发布的 ONNX。[策略和参数清单](../policies/manifest.json) · [SHA-256 校验表](../policies/SHA256SUMS)

```bash
(cd policies && sha256sum -c SHA256SUMS)
```

各项显示 `OK` 后，下面的命令将成品 VelStand 送到目标板临时目录并校验内容。输入目标板的 SSH 登录名与主机，例如 `user@hostname`。使用自训策略时，把 `model` 替换为已完成仿真验收的 ONNX 路径，并按该策略实际训练的行为配置槽位。

```bash
(
set -euo pipefail
read -r -p '目标 Linux 控制板的 SSH 登录地址: ' target
model=policies/OpenMD_v2_walk.onnx
hash=$(sha256sum "$model" | cut -d' ' -f1)
stage=$(ssh "$target" 'mktemp -d /tmp/openmd-policy.XXXXXXXX')
scp "$model" "$target:$stage/policy.onnx"
printf '%s  policy.onnx\n' "$hash" |
  ssh "$target" "cd '$stage' && sha256sum -c -"
printf 'Verified on board: %s/policy.onnx\nSHA-256: %s\n' "$stage" "$hash"
)
```

只将已经通过桌面仿真和目标机行程检查的策略用于实机。自训的 5 轮冒烟产物用于验收训练与回放。下面以成品平足 VelStand 和已有的 `robotd` 服务为例。

## 6.1　在控制板确认配置并备份

登录**目标板**。以下步骤在同一个 Bash 中完成。先读设备身份、实际启动参数和当前槽位。使用基于 `daemon-v0.23.1` 的 OpenMD 固件时可运行：

```bash
hostname
robotctl version
systemctl show robotd -p ExecStart -p MainPID
robotctl health --json
robotctl policy list --json
```

确认是目标平足机器，并保存当前 Walk、Stand 和其他槽位。先看本机 `robotctl --help` 核对版本能力。根据启动参数与固件选择配置文件：

| 本机配置方式 | 要编辑哪一份 |
|---|---|
| 已知只读单层配置的旧版固件 | 使用启动参数指定的文件，默认 `/etc/robot/robotd.toml` |
| 支持双层配置，使用默认路径 | `/etc/robot/robotd.toml` 是基础配置。`/var/lib/robot/robotd.toml` 按键覆盖基础配置，在这一层写本机修改。首次修改时此文件可以尚未生成 |
| 这一版通过 `--params` 指定其他路径 | 只读取指定文件。按该文件实际位置备份、修改、恢复 |

**文件是否存在不能单独证明固件支持双层配置。** 不确定时先核对本机版本与启动配置。请有权限的操作者在板上打开 root Bash（普通账户可执行 `sudo -i`），再逐段执行。按上表输入实际需要修改的绝对路径。

```bash
set -euo pipefail
read -r -p '要编辑的配置文件绝对路径: ' cfg
[[ "$cfg" = /* ]]
[[ -f "$cfg" || "$cfg" == /var/lib/robot/robotd.toml ]]
backup=$(mktemp -d /var/backups/openmd-policy.XXXXXXXX)
for file in /etc/robot/robotd.toml /var/lib/robot/robotd.toml; do
  if [[ -f "$file" ]]; then cp -a --parents "$file" "$backup"; fi
done
if [[ -f "$cfg" ]]; then cp -pL "$cfg" "$backup/before.toml"; fi
printf '%s\n' "$cfg" > "$backup/target"
printf 'Backup: %s\n' "$backup"
```

记下输出的备份目录。保留旧 ONNX，回滚时原配置仍会指向它。

## 6.2　安装并选择平足走站策略

在**板上的同一 root Bash** 粘贴第 6 节输出的临时文件路径与 SHA-256。每次安装创建新的持久目录，原策略保留原位。

```bash
read -r -p '刚才在板端校验过的文件绝对路径: ' src
read -r -p '训练机输出的 SHA-256: ' expected
printf '%s  %s\n' "$expected" "$src" | sha256sum -c -
dir=/opt/robot/policies/openmd-v2
install -d -m 0755 "$dir"
release=$(mktemp -d "$dir/walk.XXXXXXXX")
chmod 0755 "$release"
dst="$release/OpenMD_v2_walk.onnx"
install -m 0644 "$src" "$dst"
printf '%s  %s\n' "$expected" "$dst" | sha256sum -c -
printf '[policy]\nwalk = "%s"\nstand = "none"\naction_scale = 1.0\n' "$dst"
```

用 `vi "$cfg"` 打开选好的文件。在已有 `[policy]` 下逐项更新终端打印的三个键，缺少的键再补入；文件中没有该节时才新建 `[policy]`。Walk 槽必须是上面打印的持久化绝对路径。保留其他策略槽、HOME、限位、滤波和 IMU 标定。此配置对应已发布的 VelStand。

**待操作者托稳鸭子、停止手柄操作后**，卸力并重启服务。以下命令适用于上节确认支持它们的固件；旧版使用其随附的卸力程序。操作者保持支撑至读回完成。

```bash
robotctl robot relax --yes
systemctl restart robotd
systemctl is-active robotd
```

服务就绪后，执行以下只读回查。若启动期间套接字尚未就绪，稍等后重试本段。

```bash
robotctl policy list --json
robotctl health --json
journalctl -b -u robotd -n 40 --no-pager
```

逐槽对照备份前的结果。`walk` 的 `path` 应指向新文件，`stand` 的 `path` 为空，两槽的 `error` 为空；其他槽应与原来相同。健康回报与启动日志用于核对 IMU、控制循环及模型加载。倍率在有效配置的 `[policy].action_scale` 核对，槽位清单只报告模型路径和加载状态。保持卸力完成核对，再由操作者安排动作测试。

## 6.3　回到安装前的配置

若出现加载失败、路径回落到默认文件，或健康状态异常，保持支撑并停止动作测试。回到板上 root Bash；若刚才的终端已关闭，重新填入第 6.1 节记录的完整备份目录。恢复前确认从备份起只有本次三项策略修改；其他人已更改配置时，应从备份中只恢复这三项。

```bash
set -euo pipefail
read -r -p '第 6.1 节的备份目录: ' backup
cfg=$(cat "$backup/target")
robotctl robot relax --yes
if [[ -f "$backup/before.toml" ]]; then
  cp -p "$backup/before.toml" "$cfg"
elif [[ "$cfg" == /var/lib/robot/robotd.toml && -f "$cfg" ]]; then
  mv "$cfg" "$backup/owner.after.toml"
else
  printf '请按原配置路径核对备份: %s\n' "$cfg" >&2
  exit 1
fi
systemctl restart robotd
robotctl policy list --json
robotctl health --json
```

对于刚创建的用户覆盖文件，回滚将其保存在备份目录，随后服务重新读取原基础配置。确认 Walk 与 Stand 回到安装前的槽位、其他技能和 IMU 正常。旧固件缺少相应 `robotctl` 子命令时，使用本机文档规定的卸力与回读方式。

## 7　依赖清单与故障定位

| 用途 | 工具或工程文件 |
|---|---|
| Python 与训练框架 | Python 3.12、mjlab 1.3.0、rsl-rl-lib 5.0.1 |
| GPU 计算 | PyTorch 2.9.1、warp-lang 1.12.0、NVIDIA 驱动 |
| 物理仿真 | mujoco 3.10.0、mujoco-warp 3.8.1、仓库中的 BAM 与 [HD-1910 m6 参数](../vendor/bam/bam/params/hd1910/m6.json) |
| 导出、回放和监控 | ONNX、ONNX Runtime、TensorBoard，Linux 系统图形包见第 4 节 |
| 开发者测试 | pytest。激活环境后用 `uv pip install --python .venv/bin/python pytest` 安装，按[任务配方和测试](03-recipes.md)选择测试 |

给技术支持或 AI 排查时，附上[工程声明](../pyproject.toml)、[版本锁文件](../uv.lock)、Git 提交号及首条错误，说明是 GPU 训练、桌面回放还是云机回放。

| 现象 | 先核对 |
|---|---|
| 系统能看到显卡，Python 找不到 CUDA | 第 3 节张量测试、PyTorch CUDA 构建、显卡驱动和当前 Python 路径 |
| 找不到 V2 任务、网格或 m6 | 工程提交号、可编辑安装指向的位置，以及第 3 节的碰撞审计 |
| 并行训练显存不足 | 先减小并行环境数，记录当前峰值显存，再决定增加环境数 |
| 云机成功训练但回放无窗口 | 按第 4 节安装 Xvfb、Mesa、xauth 和 xdotool，并查看本次回放的日志 |
