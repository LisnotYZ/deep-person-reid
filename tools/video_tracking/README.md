# YOLOv5 + OSNet 多人跟踪测试

## 运行视频

登录 Linux 主机，在工程根目录激活已配置的环境。将 `input.mp4` 换成待测视频路径。

conda activate torchreid-video

python tools/video_tracking/main.py \
    --input input.mp4 \
    --output output.mp4 \
    --device cuda:0
```

若终端未初始化 Conda，先执行 `source ~/miniconda3/etc/profile.d/conda.sh`。切回训练环境用 `conda activate torchreid`。

- `--input` 支持 MP4、AVI、MOV、MKV、WebM 等格式。
- `--output` 输出 H.264 无音频 MP4。输入和输出路径必须不同，运行成功后会覆盖同名输出文件。
- `--device` 默认使用 `cuda:0`，也可指定 `cuda:1` 或 `cpu`。
- `--config` 默认使用 [config.yaml](config.yaml)，可指定其他 YAML 文件。模型权重和 YOLOv5 源码路径相对于工程根目录解析。

## 查看结果

播放输出视频，观察多人交叉、遮挡和离场返回时的 ID 变化。默认同时跟踪最多 5 人，离场目标的历史特征保留 5 秒。

彩色框显示已确认的数字 ID。黄色框和 `ID?` 表示身份待确认，连续 3 帧匹配可靠后恢复数字 ID。

稳定跟踪时默认每 10 帧提取一次特征。人体框交叠时逐帧复核，遮挡比例达到 0.40 时暂停更新历史特征。

若原特征持续失配，待确认达到 `tracking.uncertain_timeout`（默认 2 秒）后，允许保留原 ID 并重建历史特征。最近 `tracking.rebuild_confirm_frames`（默认 5）帧须连续、无遮挡、IoU 关联唯一，且特征两两余弦相似度均达到 `reid.rebuild_similarity`（默认 0.80）。重建使用归一化均值。与其他活动或离场 ID、同帧其他采样目标冲突时暂停重建。原特征重新匹配时仍按原流程确认。

## 运行回归测试

在上述环境和工程根目录执行，无需 GPU 或模型权重。

```bash
python -m unittest discover -s tools/video_tracking -v
```
