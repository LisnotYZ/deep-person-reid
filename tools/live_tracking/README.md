# ReID Viewer 实时行人跟踪

## 使用

1. 保持便携文件夹完整，双击 `ReIDViewer.exe`。Windows 端使用系统的 OpenSSH 和当前用户的密钥及 `known_hosts`。模型和 CUDA 环境部署在 Linux 端。
2. 在右侧「采集与控制」选择摄像头、分辨率和帧率。默认优先 1920 × 1080、30 fps、NV12。设备重新插入后可点击「↻」刷新。
3. 点击「开始运行」。上位机通过 SSH 连接 Linux 并预热模型，然后将采集帧编码为 JPEG 发送。程序不保存视频、照片或特征文件。顶部胶囊显示连接状态和设备，悬停可查看完整主机及 GPU 信息。「收起面板」可扩大画布。
4. 「重置 ID」清空当前跟踪历史，下一帧重新开始编号。点击「停止运行」或关闭窗口会释放摄像头并结束 SSH 推理。连接中断后最多自动重试三次，重连会重新编号。

## 画布与指标

- 彩色框表示已确认的 ID，琥珀色虚线和 `ID?` 表示身份待确认。同一个 ID 的颜色可能随目标出入而变化。
- 「显示遮挡 OCC」标记达到遮挡阈值并暂停更新历史特征的目标。「显示特征 ReID」标记本帧触发了特征提取的目标。
- 左上角 HUD 使用五种颜色显示推理 FPS、当前跟踪人数和人数上限、模型与检测耗时、端到端延迟和送推前丢帧。推理 FPS 下方同时显示驱动、采集和显示帧率，可通过「显示指标 HUD」开关。
- 模型耗时包含检测、关联及按需提取特征，检测耗时单独列出。端到端延迟从 Qt 收到原始帧计至绘制完成，包含 JPEG 编码、排队和 SSH 往返。耗时采用最近最多 30 帧的平均值。
- 最多同时发送两帧等待结果。忙时只保留最新待发送帧，被替换的待发送帧计入丢帧。人体框始终绘制在对应的本地原帧上。

## 参数与连接

- 「检测与 ReID 阈值」有五个阈值滑块和三个数值框，可调整检测置信度、NMS IoU、ReID 相似度、离场找回、遮挡暂停、最多跟踪人数、特征采样间隔和离场保留时长。调整停顿约 100 ms 后发送给支持实时调参的 Linux 进程，保留现有跟踪 ID。
- 「连接与传输」可选择 `cuda:0` 或 `cuda:1`，编辑 SSH 主机，以及即时修改 JPEG 质量。主机或 CUDA 设备改变后可点击「立即重启」，摄像头继续采集，SSH 推理重新连接。
- JPEG 滑块范围为 50～100，配置文件可使用 1～100。配置文件也可指定其他 CUDA 序号，如 `cuda:2`。面板会保留这些配置值，直到你修改对应选项。
- 「恢复默认」恢复阈值、`cuda:0` 和 JPEG 90，保留主机、工程目录和 Python 路径。「保存配置」将连接选项和阈值写入对应的 YAML 文件。

| 字段 | 含义 |
| --- | --- |
| `host` | SSH 用户及主机，如 `xie@10.1.1.10` |
| `project` | Linux deep-person-reid 工程绝对路径 |
| `python` | Linux 推理环境的 Python 解释器绝对路径 |
| `device` | CUDA 设备，默认 `cuda:0` |
| `jpeg_quality` | JPEG 质量，默认 90 |
| `tracking_config` | Windows 端阈值文件，默认 `tools/video_tracking/config.yaml` |

便携包优先读取 EXE 同目录下的 `config.yaml` 和阈值配置，找不到时从 `_internal` 读取。保存时，来自 `_internal` 的配置会在 EXE 同目录创建覆盖文件。源码运行时，相对路径以仓库根目录为基准。Windows 保存的阈值在连接支持实时调参的远端时下发，Linux 侧的 YAML 文件由 Linux 工程独立维护。

遇到连接失败，可在 PowerShell 中运行
`ssh -o BatchMode=yes -o StrictHostKeyChecking=yes xie@10.1.1.10 nvidia-smi`
检查 SSH 登录与 GPU。使用其他主机时替换示例中的主机地址。

## Linux 端部署

上位机连接时从 `project` 启动 `tools/live_tracking/worker.py`。Linux 工程须保留 `model/` 权重、相对工程目录的 `../../yolov/yolov5` 源码和 PyTorch/CUDA 推理环境。

若要启用实时调参，请在 Linux 的 `project` 同步 `tools/video_tracking/config_loader.py`、`tools/live_tracking/worker.py` 与 `tools/live_tracking/protocol.py`，然后重启推理。连接旧版 worker 时，画面可照常运行，并在阈值页显示「远端未升级」。修改 Linux 端算法或权重后重启推理即可加载新版本。

## 构建 Windows 便携包

在仓库根目录使用 Windows Python 3.10 x64。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r tools/live_tracking/requirements.txt
.\.venv\Scripts\python.exe tools/live_tracking/build.py
```

构建会编译检查源码、运行无界面测试，并替换 `dist/ReIDViewer/`。该目录由 Git 忽略。随包包含 `ReIDViewer.exe`、`_internal/`、`config.yaml`、`使用说明.md` 和 `tools/video_tracking/config.yaml`。重建前请将需要保留的配置复制到源码配置或包外。

开发运行和单独执行测试可使用以下命令。

```powershell
.\.venv\Scripts\python.exe tools/live_tracking/viewer.py
$env:QT_QPA_PLATFORM = 'offscreen'
.\.venv\Scripts\python.exe -B -m unittest discover -s tools/live_tracking -v
Remove-Item Env:QT_QPA_PLATFORM
```
