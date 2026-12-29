# ReID Viewer 实时行人跟踪

## 使用便携包

1. 保持 `ReIDViewer` 文件夹完整，双击 `ReIDViewer.exe`。程序在 Windows 本机通过 OpenVINO 推理，无需 SSH、Linux、CUDA 或单独安装 Python。
2. 选择摄像头和采集格式，点击「开始运行」。顶部显示实际推理设备，模型预热完毕后显示跟踪结果。
3. 「重置 ID」清除跟踪历史，下一帧重新编号。切换设备或格式前先点击「停止」；摄像头重新插入后可以点击「刷新设备」。
4. 停止或关闭窗口会释放摄像头和本次推理进程。程序只在本机内存和进程管道中传递帧，磁盘缓存用于 OpenVINO 模型编译。

彩色人体框表示已确认 ID，黄色 `ID?` 表示身份待确认。勾选「显示遮挡」后，`OCC` 表示目标被遮挡；`ReID` 表示该目标在当前帧触发了特征提取。底栏的「模型耗时」统计检测、关联与按需特征提取，「总延迟」从采集帧送达 Qt 计至画面绘制。在途最多两帧，繁忙时保留一张最新待送帧。

## 配置

关闭软件后编辑 EXE 同目录的 `config.yaml`，保存后重新启动。便携包中的相对路径优先从 EXE 同目录解析，其次从 `_internal` 解析。源码运行时，相对路径以仓库根目录为准。

| 字段 | 默认值 | 说明 |
| --- | --- | --- |
| `device` | `CPU` | 检测设备。CPU 使用 FP32，精度高且在验证主机上冷启动更快。可选 `GPU` 或 `AUTO`，大小写不敏感。GPU 需要受 OpenVINO 支持的显卡与驱动。 |
| `reid_device` | `CPU` | OSNet 特征提取设备。可选 `CPU`、`GPU` 或 `AUTO`，省略时使用 CPU。 |
| `detector` | `model/best.onnx` | YOLOv5 检测模型。 |
| `reid` | `model/osnet_x0_25_msmt17.onnx` | OSNet 特征提取模型。 |
| `tracking_config` | `tools/video_tracking/config.yaml` | 跟踪参数、输入尺寸及阈值。 |
| `cache_dir` | `auto` | 留空或使用 `auto` 时，缓存写入 `%LOCALAPPDATA%\ReIDViewer\ov_cache`。也可指定可写目录。 |
| `frame_format` | `raw` | `raw` 通过本机二进制管道直接传送 BGR 像素。选 `jpeg` 可减少传输字节，会增加本机 JPEG 编解码。 |
| `jpeg_quality` | `90` | JPEG 质量，范围 1–100，仅在 `jpeg` 模式下使用。 |

`AUTO` 可能在模型加载期间先使用 CPU，待 GPU 就绪后切换，界面会更新实际设备。显式选择检测设备 `GPU` 时，如果插件加载或模型编译失败，检测会回退到 CPU。

## 开发、测试和打包

在仓库根目录使用 PowerShell。首次准备 Windows 运行与构建环境时执行以下命令：

```powershell
conda create --prefix F:\envs\reid-win-ov python=3.10 -y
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
