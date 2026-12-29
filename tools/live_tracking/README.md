# ReID Viewer 实时行人跟踪

## 使用便携包

1. 保持 `ReIDViewer` 文件夹完整，双击 `ReIDViewer.exe`。程序在 Windows 本机通过 OpenVINO 推理，无需 SSH、Linux、CUDA 或单独安装 Python。
2. 在右侧面板选择摄像头和分辨率／帧率，点击「开始运行」。顶部显示实际推理设备，将鼠标悬停在设备名称上可查看完整信息。点击「收起面板」可让画面占用窗口全宽。
3. 「重置 ID」清除跟踪历史，下一帧重新编号。切换摄像头或采集分辨率前先点击「停止运行」。摄像头重新插入后可点击「↻」刷新。
4. 停止或关闭窗口会释放摄像头和本次推理进程。程序只在本机内存和进程管道中传递帧，磁盘缓存用于 OpenVINO 模型编译。

画面左上角 HUD 分色显示推理帧率、跟踪人数、模型耗时、端到端延迟和送推前丢帧。模型耗时包含检测、关联和按需特征提取。端到端延迟从采集帧送达 Qt 计至画面绘制。在途最多两帧，繁忙时保留一张最新待送帧。画面底部可切换 HUD、遮挡标记和特征采样标记。

彩色人体框表示已确认 ID，琥珀色虚线框 `ID?` 表示身份待确认。`OCC` 表示目标被遮挡，`ReID` 表示该目标在当前帧触发了特征提取。

## 配置

「检测与 ReID 阈值」页可调整检测置信度、NMS IoU、身份相似度、离场找回、遮挡暂停、最多跟踪人数、特征采样间隔和离场保留时长。运行中修改后约 100 毫秒发送最新参数，现有跟踪会话继续运行。

「设备与传输」页可切换检测和 ReID 推理设备，也可在运行中直接切换 BGR、JPEG 或调整 JPEG 质量。运行中更改推理设备后，点击「立即重启」可重新加载本地推理进程，摄像头保持采集。

「恢复默认」将面板参数恢复为内置默认值。「保存配置」将设备与传输选项写入 `config.yaml`，阈值写入 `tracking_config` 所指的 YAML。便携包中的相对路径优先从 EXE 同目录解析，其次从 `_internal` 解析。初始配置位于 `_internal` 时，保存会在 EXE 同目录建立覆盖文件。源码运行时，相对路径以仓库根目录为准。

| 字段 | 默认值 | 说明 |
| --- | --- | --- |
| `device` | `CPU` | 检测设备。CPU 使用 FP32，精度高且在验证主机上冷启动更快。可选 `GPU` 或 `AUTO`，大小写不敏感。GPU 需要受 OpenVINO 支持的显卡与驱动。 |
| `reid_device` | `CPU` | OSNet 特征提取设备。可选 `CPU`、`GPU` 或 `AUTO`，省略时使用 CPU。 |
| `detector` | `model/best.onnx` | YOLOv5 检测模型。 |
| `reid` | `model/osnet_x0_25_msmt17.onnx` | OSNet 特征提取模型。 |
| `tracking_config` | `tools/video_tracking/config.yaml` | 跟踪参数、输入尺寸及阈值。 |
| `cache_dir` | `auto` | 留空或使用 `auto` 时，缓存写入 `%LOCALAPPDATA%\ReIDViewer\ov_cache`。也可指定可写目录。 |
| `frame_format` | `raw` | `raw` 通过本机二进制管道直接传送 BGR 像素。选 `jpeg` 可减少传输字节，会增加本机 JPEG 编解码。 |
| `jpeg_quality` | `90` | 仅在 `jpeg` 模式使用。面板范围 50–100，配置文件兼容 1–100。 |

`AUTO` 可能在模型加载期间先使用 CPU，待 GPU 就绪后切换，界面会更新实际设备。显式选择检测设备 `GPU` 时，如果插件加载或模型编译失败，检测会回退到 CPU。

## 开发、测试和打包

首次在 Windows 上克隆项目时，请查看源码仓库中的 [Windows 环境搭建与 EXE 构建](WINDOWS_ENV_SETUP.md)，其中包含 Conda 和 `.venv` 两种方式，以及测试、分发和排查步骤。

在仓库根目录使用 PowerShell。首次准备 Windows 运行与构建环境时执行以下命令：

```powershell
conda create --prefix F:\envs\reid-win-ov python=3.10 -c conda-forge -y
& F:\envs\reid-win-ov\python.exe -m pip install -r tools/live_tracking/requirements.txt
```

运行源码和测试：

```powershell
$python = 'F:\envs\reid-win-ov\python.exe'
& $python -B tools/live_tracking/viewer.py
& $python -B -m unittest discover -s tools/live_tracking -v
Push-Location tools/video_tracking
try {
    & $python -B -m unittest -v test_tracker test_inference_ov
} finally {
    Pop-Location
}
```

已有两份 ONNX 时可直接打包。更换权重时，在含 PyTorch、ONNX、Ultralytics 及本地 YOLOv5 依赖的导出环境中运行以下命令。将示例中的 Python 和 YOLOv5 路径换成实际路径。

```powershell
& C:\Users\Administrator\miniconda3\envs\yolov5\python.exe -B `
    tools/video_tracking/export_onnx.py `
    --config tools/video_tracking/config.yaml `
    --yolo-source //10.1.1.10/project/yolov/yolov5 --opset 17
```

导出默认写入 `model/best.onnx` 和 `model/osnet_x0_25_msmt17.onnx`。便携包运行和构建都直接使用这两份 ONNX。

```powershell
& F:\envs\reid-win-ov\python.exe tools/live_tracking/build.py
```

构建会先编译源码并运行测试，然后在 `dist\ReIDViewer` 发布完整便携目录。构建成功时会替换旧目录，包括其中的配置文件。重新打包前请在发布目录外保留自定义配置。
