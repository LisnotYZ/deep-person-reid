"""Windows camera viewer for local OpenVINO tracking."""
import sys
import time
from collections import deque

from PySide6.QtCore import QTimer, Slot
from PySide6.QtGui import QFont
from PySide6.QtMultimedia import QMediaDevices
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QHBoxLayout,
                               QLabel, QMessageBox, QPushButton, QVBoxLayout,
                               QWidget)

from camera import Camera, devices, formats
from canvas import Canvas
from transport import Link, load_config

STYLE = """
QWidget {background:#f1f5f9; color:#172c44; font-size:14px}
QLabel#title {font-size:19px; font-weight:700}
QLabel#state {font-weight:600; color:#006f63}
QLabel#stats {font-size:14px; font-weight:600; color:#244663}
QComboBox,QPushButton {background:white; border:1px solid #c5d1dd;
    border-radius:5px; padding:7px 12px; min-height:19px}
QComboBox {padding-right:22px}
QPushButton:hover,QComboBox:hover {border-color:#138073}
QPushButton#start {background:#007769; color:white; border-color:#007769}
QPushButton#start:hover {background:#006157}
QPushButton:disabled,QPushButton#start:disabled,QComboBox:disabled {
    color:#8596aa; background:#e6edf3; border-color:#d1dce6}
QCheckBox {spacing:7px}
QToolTip {background:white;color:#172c44;border:1px solid #c5d1dd}
"""


class Viewer(QWidget):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.setWindowTitle('ReID Viewer  ·  实时行人跟踪')
        self.resize(1200, 830)
        self.setMinimumWidth(960)
        self.setStyleSheet(STYLE)
        self.camera = self.link = None
        self.online = False
        self.retries = 0
        self.retired = []
        self.layout_main = QVBoxLayout(self)
        self.layout_main.setContentsMargins(18, 14, 18, 14)
        self.layout_main.setSpacing(12)
        title = QLabel('ReID   /   实时行人跟踪')
        title.setObjectName('title')
        self.state = QLabel('●  待机')
        self.state.setObjectName('state')
        self.device_info = QLabel('本地 OpenVINO · ' + cfg['device'])
        self.row(title, None, self.device_info, self.state)
        self.sources = QComboBox()
        self.sources.setMinimumWidth(220)
        self.sources.setSizeAdjustPolicy(
            QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.modes = QComboBox()
        self.modes.setMinimumWidth(276)
        self.refresh_btn = QPushButton('刷新设备')
        self.start_btn = QPushButton('开始运行')
        self.start_btn.setObjectName('start')
        self.stop_btn = QPushButton('停止')
        self.reset_btn = QPushButton('重置 ID')
        self.row(self.sources, self.modes, self.refresh_btn, None,
                 self.start_btn, self.stop_btn, self.reset_btn)
        self.canvas = Canvas()
        self.layout_main.addWidget(self.canvas, 1)
        self.size_label = QLabel('尚未采集')
        self.occ = QCheckBox('显示遮挡 OCC')
        self.reid = QCheckBox('显示特征提取 ReID')
        frame_format = ('原始 BGR' if cfg['frame_format'] == 'raw'
                        else f"JPEG  {cfg['jpeg_quality']}")
        self.row(self.size_label, QLabel(frame_format), None, self.occ,
                 self.reid)
        self.stats = QLabel()
        self.stats.setWordWrap(True)
        self.stats.setObjectName('stats')
        self.layout_main.addWidget(self.stats)
        self.sources.currentIndexChanged.connect(self.update_modes)
        self.refresh_btn.clicked.connect(self.refresh)
        self.start_btn.clicked.connect(self.start)
        self.stop_btn.clicked.connect(self.stop)
        self.reset_btn.clicked.connect(self.reset)
        self.occ.toggled.connect(self.options)
        self.reid.toggled.connect(self.options)
        self.canvas.displayed.connect(self.painted)
        self.media = QMediaDevices(self)
        self.media.videoInputsChanged.connect(self.hotplug)
        self.retry = QTimer(self)
        self.retry.setSingleShot(True)
        self.retry.timeout.connect(self.start_worker)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(1000)
        self.refresh()
        self.clear_stats()

    def row(self, *items):
        row = QHBoxLayout()
        row.setSpacing(10)
        for item in items:
            if item is None:
                row.addStretch()
            else:
                row.addWidget(item)
        self.layout_main.addLayout(row)

    def options(self):
        self.canvas.occ = self.occ.isChecked()
        self.canvas.reid = self.reid.isChecked()
        self.canvas.update()

    def controls(self):
        busy = bool(self.camera)
        for w in (self.sources, self.modes, self.refresh_btn):
            w.setEnabled(not busy)
        self.start_btn.setEnabled(not busy and self.sources.count() > 0)
        self.stop_btn.setEnabled(busy)
        self.reset_btn.setEnabled(self.online)

    def refresh(self):
        old = self.sources.currentData()
        self.inputs = devices()
        self.sources.blockSignals(True)
        self.sources.clear()
        for i, (key, dev) in enumerate(self.inputs.items()):
            self.sources.addItem(f'{i + 1}   {dev.description()}', key)
            if old == key:
                self.sources.setCurrentIndex(i)
        self.sources.blockSignals(False)
        self.update_modes()
        self.controls()
        self.canvas.clear('选择摄像头后，点击「开始运行」' if self.inputs else
                          '未检测到摄像头，请连接摄像头并刷新设备')

    def update_modes(self):
        previous = self.modes.currentText()
        self.modes.clear()
        if self.sources.count():
            dev = self.inputs[self.sources.currentData()]
            for name, fmt in formats(dev):
                self.modes.addItem(name, fmt)
            if previous and self.modes.findText(previous) >= 0:
                self.modes.setCurrentText(previous)

    def hotplug(self):
        if self.camera and self.camera.device_id not in devices():
            self.stop()
            self.refresh()
            self.canvas.clear('摄像头已断开，请重新选择设备')
        elif not self.camera:
            self.refresh()

    def clear_stats(self):
        self.captured = self.shown = self.tracks = 0
        self.baseline = (0, 0, 0)
        self.raw = self.camera.delivered if self.camera else 0
        self.interval = time.perf_counter()
        self.latencies = deque(maxlen=30)
        self.models = deque(maxlen=30)
        self.stats.setText('驱动  —    /    采集  —    /    推理  —    /    显示  —'
                           '        跟踪  —        模型耗时  —        总延迟  —')

    def start(self):
        device = devices().get(self.sources.currentData())
        if device is None:
            self.refresh()
            return
        self.camera = Camera(device, self.modes.currentData())
        self.camera.failed.connect(self.camera_failed)
        self.camera.image.connect(self.capture)
        self.retries = 0
        self.controls()
        self.last_capture = time.perf_counter()
        self.camera.camera.start()
        if self.camera:
            self.start_worker()

    def start_worker(self):
        self.clear_stats()
        self.connect_time = time.perf_counter()
        self.state.setText('●  加载模型')
        self.device_info.setText('本地 OpenVINO · ' + self.cfg['device'])
        self.canvas.clear('正在启动本地 OpenVINO 并预热跟踪模型…')
        self.link = Link(self.cfg)
        self.link.ready.connect(self.connected)
        self.link.device_changed.connect(self.update_device)
        self.link.failed.connect(self.disconnected)
        self.link.received.connect(self.result)
        self.link.thread.start()

    @Slot(str)
    def connected(self, device):
        if not self.link or self.sender() is not self.link:
            return
        self.update_device(device)
        self.state.setText('●  推理就绪')
        self.online = True
        self.clear_stats()
        self.last_result = time.perf_counter()
        self.canvas.clear('等待第一帧推理结果…')
        self.controls()

    @Slot(str)
    def update_device(self, device):
        if self.link and self.sender() is self.link:
            self.device_info.setText('本地 OpenVINO · ' + device)

    def retire(self):
        if self.link:
            self.link.stop()
            self.retired.append(self.link)
            self.link = None
        self.online = False
        self.controls()

    @Slot(str)
    def disconnected(self, message):
        if self.link and self.sender() is self.link:
            self.reconnect(message)

    def reconnect(self, message):
        self.retire()
        self.clear_stats()
        self.retries += 1
        if self.retries > 3:
            self.stop()
            self.state.setText('●  推理启动失败')
            self.canvas.clear('请检查模型文件、缓存目录和推理设备\n' + message)
        else:
            self.state.setText(f'●  重启 {self.retries} / 3')
            self.canvas.clear('本地推理中断，即将重启…\n' + message)
            self.retry.start(2000 * self.retries)

    def camera_failed(self, message):
        if self.sender() is self.camera:
            self.stop()
            self.canvas.clear('摄像头无法采集，请检查占用及权限\n' + message)

    def capture(self, image, now):
        if self.sender() is not self.camera:
            return
        self.last_capture = now
        if not self.captured:
            self.size_label.setText(f'实际输入  {image.width()} × {image.height()}')
        self.captured += 1
        if self.online:
            self.link.offer(image, now)

    @Slot()
    def result(self):
        if not self.link or self.sender() is not self.link:
            return
        item = self.link.pop()
        if item:
            self.retries = 0
            self.last_result = time.perf_counter()
            self.tracks = len(item[2]['tracks'])
            self.models.append(item[2]['model_ms'])
            self.canvas.present(item)

    def painted(self, delay):
        self.shown += 1
        self.latencies.append(delay)

    def reset(self):
        self.link.reset()
        self.tracks = 0
        self.canvas.clear('已清空跟踪历史，等待下一帧…')

    def tick(self):
        self.retired = [link for link in self.retired if link.thread.is_alive()]
        now = time.perf_counter()
        if not self.camera:
            return
        if now - self.last_capture > 6:
            self.stop()
            self.canvas.clear('摄像头没有输出，请检查占用或尝试其他格式')
            return
        if not self.online:
            if self.link and now - self.connect_time > 60:
                self.reconnect('加载模型超时')
            return
        if now - self.last_result > 5:
            self.reconnect('等待推理结果超时')
            return
        if now - self.last_result > 1:
            self.canvas.clear('等待推理结果…')
        counts = (self.captured, self.link.completed, self.shown)
        dt = now - self.interval
        a, b, c = [(x - y) / dt for x, y in zip(counts, self.baseline)]
        driver = (self.camera.delivered - self.raw) / dt
        self.raw = self.camera.delivered
        self.interval, self.baseline = now, counts
        model = sum(self.models) / max(1, len(self.models))
        delay = sum(self.latencies) / max(1, len(self.latencies))
        drops = self.link.frames.dropped
        self.stats.setText(f'驱动  {driver:.1f}    /    采集  {a:.1f}    /    '
                           f'推理  {b:.1f}    /    '
                           f'显示  {c:.1f}  FPS      跟踪  {self.tracks} 人'
                           f'      模型耗时  {model:.1f} ms      '
                           f'总延迟  {delay:.0f} ms      送推前丢帧  {drops}')

    def stop(self):
        self.retry.stop()
        if self.camera:
            camera, self.camera = self.camera, None
            camera.close()
        self.retire()
        self.clear_stats()
        self.size_label.setText('尚未采集')
        self.device_info.setText('本地 OpenVINO · ' + self.cfg['device'])
        self.state.setText('●  待机')
        self.canvas.clear('已停止，点击「开始运行」再次启动')
        if set(devices()) != set(self.inputs):
            self.refresh()

    def closeEvent(self, event):
        self.stop()
        for link in self.retired:
            link.thread.join(timeout=2)
        event.accept()


def main():
    if len(sys.argv) > 1 and sys.argv[1] == '--worker':
        from worker import run_cli

        return run_cli(sys.argv[2:])
    app = QApplication(sys.argv)
    app.setFont(QFont('Microsoft YaHei UI', 10))
    try:
        window = Viewer(load_config())
    except Exception as exc:
        QMessageBox.critical(None, '启动失败', str(exc))
        return 1
    window.show()
    return app.exec()


if __name__ == '__main__':
    sys.exit(main())
