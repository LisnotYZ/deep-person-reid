# Windows 环境搭建与 EXE 构建

## 1. 适用范围与前置条件

- 准备 Windows 10 或 Windows 11 64 位、Git 以及 Python 3.10 x64。使用 Conda 方式时，安装 Miniconda 或 Anaconda 即可，由 Conda 创建 Python 3.10 环境。
- 仓库随分支提供 `model/best.onnx` 和 `model/osnet_x0_25_msmt17.onnx`。常规源码运行和 EXE 构建无需安装 PyTorch、CUDA、Ultralytics 或 C++ 编译工具链，也无需外部 YOLOv5 源码树。
- CPU 可直接用于推理。如需使用 Intel 核显加速，建议安装适用于该机型的最新 Intel Graphics 驱动，并用下文的设备自检命令确认 OpenVINO 能识别 GPU。

以下命令在 PowerShell 执行。进入仓库后，除非命令中另有说明，均从仓库根目录执行。

## 2. 克隆 Windows 推理分支

在准备存放项目的目录执行。使用镜像仓库时，将 `$repoUrl` 改为实际仓库地址。

```powershell
$repoUrl = 'https://github.com/LisnotYZ/deep-person-reid.git'
git clone -b Windows推理 $repoUrl deep-person-reid
Set-Location .\deep-person-reid
git branch --show-current
Get-Item -LiteralPath '.\model\best.onnx', '.\model\osnet_x0_25_msmt17.onnx'
```

在跨用户或共享盘目录中，如果 Git 提示 `detected dubious ownership`，先确认当前目录是你信任的工作副本，再将该目录加入当前用户的白名单。

```powershell
git config --global --add safe.directory (Get-Location).Path
```

## 3. 创建独立 Python 环境

从 A、B 两种方式中选择一种。后续命令使用这里设置的 `$python`。如果重新打开 PowerShell，进入仓库后重新设置它即可。

### 方式 A：Conda 独立目录

适合把环境和 Conda 包缓存放在非系统盘。示例使用 `F:`，没有该盘符时请替换为本机可写路径。默认源找不到 Python 3.10 时，可使用示例中的 `-c conda-forge`。

```powershell
$env:CONDA_PKGS_DIRS = 'F:\envs\conda-pkgs'
$env:PIP_CACHE_DIR = 'F:\envs\pip-cache'
conda create --prefix F:\envs\reid-win-ov python=3.10 -c conda-forge -y
$python = 'F:\envs\reid-win-ov\python.exe'
& $python -m pip install -r .\tools\live_tracking\requirements.txt
```

### 方式 B：Python 3.10 x64 与仓库内的 .venv

安装带有 `py` 启动器的 Python 3.10 x64 后执行。可直接使用虚拟环境的解释器，无需 Conda 或运行激活脚本。

```powershell
py -3.10 -m venv .venv
$python = (Resolve-Path -LiteralPath '.\.venv\Scripts\python.exe').Path
& .\.venv\Scripts\python.exe -m pip install -r .\tools\live_tracking\requirements.txt
```

两种方式都使用本项目的 [requirements.txt](requirements.txt) 固定依赖版本。请将这些依赖安装到所选独立环境，运行、测试和构建时都使用同一个解释器。训练或权重导出环境单独维护。

| 依赖 | 固定版本 | 用途 |
| --- | --- | --- |
| `openvino` | `2026.4.1` | 本地 ONNX 推理 |
| `PySide6` | `6.8.3` | Qt 界面和摄像头采集 |
| `opencv-python-headless` | `4.11.0.86` | 图像预处理和 JPEG 编解码 |
| `numpy` | `2.2.6` | 图像与推理数组 |
| `scipy` | `1.15.3` | 跟踪匹配 |
| `PyYAML` | `6.0.2` | 配置文件读写 |
| `pyinstaller` | `6.14.2` | 生成 Windows 便携包 |

## 4. 环境自检

```powershell
& $python -c "import struct, sys; print(sys.executable); print(sys.version); print(struct.calcsize('P') * 8)"
& $python -m pip check
& $python -c "import openvino as ov; c=ov.Core(); print([(d, c.get_property(d, 'FULL_DEVICE_NAME')) for d in c.available_devices])"
```

第一条应显示所选环境的解释器、Python 3.10 和 `64`。第二条应输出 `No broken requirements found.`。设备列表中应有 `CPU`。列表只有 CPU 时仍可运行和构建，启用核显推理前需确认列表中出现 `GPU` 或对应的设备编号。

## 5. 源码运行与单元测试

启动窗口，选择摄像头和采集格式后点击「开始运行」。

```powershell
& $python -B .\tools\live_tracking\viewer.py
```

运行上位机测试，以及跟踪、OpenVINO 推理测试。测试可在无摄像头、无 GPU 的环境运行。

```powershell
& $python -B -m unittest discover -s .\tools\live_tracking -v
Push-Location .\tools\video_tracking
try {
    & $python -B -m unittest -v test_tracker test_inference_ov
} finally {
    Pop-Location
}
```

## 6. 构建与分发 Windows 便携包

先关闭正在运行的 `ReIDViewer.exe`，包括之前发布目录里的实例。构建成功时会替换旧的发布目录。如需保留修改过的配置，先将其备份到发布目录外。

```powershell
& $python .\tools\live_tracking\build.py
Get-Item -LiteralPath '.\dist\ReIDViewer\ReIDViewer.exe'
```

脚本会检查两份 ONNX，编译检查 Python 源码并运行测试，随后调用 PyInstaller。生成的 `dist\ReIDViewer\` 约 482 MiB，包含 EXE、OpenVINO 和 Qt 运行库、模型、默认配置及使用说明，并自动剔除 NPU 插件。

分发时压缩整个目录，将 ZIP 发到目标 Windows 10/11 64 位电脑。收件人完整解压后，在 `ReIDViewer` 目录中双击 `ReIDViewer.exe`，即可运行，无需另外安装 Python。

```powershell
Compress-Archive -LiteralPath '.\dist\ReIDViewer' -DestinationPath '.\dist\ReIDViewer.zip'
```

## 7. 可选：更换权重后重新导出 ONNX

仅在替换 `model/best.pt` 或 OSNet `.pth` 权重时需要此步骤。另建导出环境，安装 PyTorch、ONNX、Ultralytics、PyYAML 和与训练权重兼容的本地 YOLOv5 源码树所需依赖。使用可信来源的权重，并在 `tools/video_tracking/config.yaml` 中设置 `detection.weights` 和 `reid.weights`。

将下面两个路径改为导出环境的 Python 和 YOLOv5 源码目录。YOLOv5 目录应包含 `models/yolo.py`。

```powershell
$exportPython = 'F:\envs\reid-onnx-export\python.exe'
$yoloSource = 'F:\source\yolov5'
& $exportPython -B .\tools\video_tracking\export_onnx.py `
    --config .\tools\video_tracking\config.yaml `
    --yolo-source $yoloSource --opset 17
```

脚本会重新导出两份模型并替换 `model/best.onnx` 和 `model/osnet_x0_25_msmt17.onnx`。导出后用运行环境的 `$python` 运行测试和构建。

## 8. 常见问题

- **Conda 默认源找不到 Python 3.10。** 使用方式 A 的 `-c conda-forge` 重新执行创建命令。若组织的渠道策略仍导致解析失败，请使用方式 B。
- **构建提示发布目录被占用。** 先关闭 Viewer，再用 `Get-Process -Name ReIDViewer -ErrorAction SilentlyContinue` 检查是否还有进程。关闭占用发布目录的其他程序后重新执行构建。
- **请求 GPU 后界面显示 CPU。** 显式选择检测设备 `GPU` 时，如果 GPU 插件加载或检测模型编译失败，检测会回退到 CPU。检查驱动和 OpenVINO 设备列表，也可直接在面板选择 CPU。显式指定 ReID 设备为 GPU 时，编译失败会报告错误，请将 ReID 设备改回 CPU 后重启推理。
- **清理 OpenVINO 磁盘缓存。** 默认目录为 `%LOCALAPPDATA%\ReIDViewer\ov_cache`。先退出 Viewer，然后在 PowerShell 执行以下命令。如果 `config.yaml` 指定了自定义 `cache_dir`，请清理该配置对应的目录。缓存清理后，首次加载模型会重新编译。

```powershell
$cache = Join-Path $env:LOCALAPPDATA 'ReIDViewer\ov_cache'
if (Test-Path -LiteralPath $cache -PathType Container) {
    Remove-Item -LiteralPath $cache -Recurse
}
```
