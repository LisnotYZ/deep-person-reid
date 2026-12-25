# ReID Viewer 实时行人跟踪

## 使用

1. 保持便携文件夹完整，双击 `ReIDViewer.exe`。程序使用本机 Windows OpenSSH 和当前用户的 SSH 登录配置，无需在 Windows 安装 CUDA、Python 或模型权重。
2. 选择设备及格式。默认优先 1920 × 1080、30 fps、NV12。如果画面异常或设备被占用，关闭其他相机程序，尝试 JPEG 或降低分辨率。
3. 点击「开始运行」。软件自动连接配置指定的主机并预热模型，首次加载需几秒。运行中，摄像头帧经 JPEG 编码后通过 SSH 发往该主机，程序不保存视频、照片或特征文件。
4. 「重置 ID」清除全部跟踪历史，下一帧重新编号。切换设备或格式前先点击「停止」。设备重新插入后可点击「刷新设备」。
5. 停止或关闭窗口会释放摄像头和本次 SSH 推理进程。连接中断会清空画面，最多重试三次。重连后 ID 从头开始。

## 怎么读画面

- 彩色人体框表示已确认 ID，黄色 `ID?` 表示身份待确认。同一个 ID 的颜色可能因目标出入发生变化。默认最多同时跟踪 5 人。
- 勾选「显示遮挡」后，`OCC` 表示交叠面积达到较小人体框面积的 40%，暂停更新历史特征。「显示特征提取」的 `ReID` 表示本帧该目标调用了 OSNet，不保证历史特征已更新。
- 稳定目标通常每 10 个推理帧复核一次，交叠等场景会加密复核。目标离场后历史特征保留 5 秒，找回依赖匹配分数及候选区分度。
- 驱动、采集、推理和显示分别统计设备送达 Qt 的帧、按所选帧率采样的帧、收到的有效结果和真正重绘的新画面。部分驱动的实际送帧速度高于所选帧率。
- 模型耗时包含检测、关联及按需特征提取。总延迟从 Qt 收到原始帧计至程序绘制完成，包含 JPEG、排队和 SSH 往返，不含传感器曝光、驱动内部缓冲及显示器刷新。耗时为最近最多 30 帧的平均值。
- 在途最多两帧。忙时只保留一张最新待送帧，「送推前丢帧」累计统计被替换的待送帧，不计主动限帧及窗口未重绘的帧。框只绘制到产生它的本地原图上。

## 连接和配置

退出软件后编辑 EXE 旁的 `config.yaml`，保存后重新启动。

| 字段 | 含义 |
| --- | --- |
| host | SSH 用户及主机，默认 xie@10.1.1.10 |
| project | Linux 现有 deep-person-reid 工程绝对路径 |
| python | Linux 的 torchreid-video 环境中 Python 解释器的绝对路径 |
| device | 默认 cuda:0，使用第二张卡时填 cuda:1 |
| jpeg_quality | 1～100，默认 90。提高质量通常增加带宽，压缩可能改变检测或 ID 结果 |

连接使用系统已有的 SSH 凭据和主机校验。遇到连接失败，可先在 PowerShell 执行
`ssh -o BatchMode=yes -o StrictHostKeyChecking=yes xie@10.1.1.10 nvidia-smi`。
若校验失败，先核对主机身份和当前账户的 SSH 配置。请仅连接可信主机和使用可信权重。

Linux 端需保留工程的 `model/` 权重、相对工程目录的 `../../yolov/yolov5` 源码及现有视频推理环境。不要单独复制 EXE 或删除 `_internal`。

## 更新推理算法

上位机每次开始运行都通过 SSH 在 `project` 下启动 `tools/live_tracking/worker.py`，不上传代码，也不需要常驻服务。首次部署或更换主机时，确保该入口和同目录的 `protocol.py` 已同步到 Linux 工程。

在 Linux 工程的 `tools/video_tracking/` 更新 `tracker.py`、`inference.py`、`config.yaml` 或替换模型权重后，点击「停止」再点击「开始运行」即可生效，无需重新打包。「重置 ID」只清空跟踪历史。仅修改 Windows 工作树不会同步到 Linux。

实时入口复用 `main.py` 的配置加载函数，直接调用 `Models.detect/extract` 和 `Tracker.step`。如果调整这些接口，请一并适配 Linux 端的 `worker.py`。仅修改离线视频处理循环不会改变实时流程。修改通信协议时需保持两端兼容。

## 从当前工作树构建

在仓库根目录用 Windows Python 3.10 x64 运行。打包操作会覆盖 `dist/ReIDViewer` 内的旧产物，包括其配置文件。需要保留自定义连接参数时先同步至源码的配置文件。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r tools/live_tracking/requirements.txt
.\.venv\Scripts\python.exe tools/live_tracking/build.py
```

开发运行使用 `.\.venv\Scripts\python.exe tools/live_tracking/viewer.py`。单元测试使用
`.\.venv\Scripts\python.exe -m unittest discover -s tools/live_tracking -v`。
Windows 便携包只包含客户端、运行依赖、连接配置和说明。修改客户端代码后再构建。
