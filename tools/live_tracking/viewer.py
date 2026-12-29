"""Windows camera viewer for Linux SSH tracking."""
import sys
import time
from collections import deque

from PySide6.QtCore import Qt, QTimer, Slot
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QPixmap
from PySide6.QtMultimedia import QMediaDevices
from PySide6.QtWidgets import (
    QApplication, QButtonGroup, QCheckBox, QComboBox, QDoubleSpinBox,
    QFrame, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPushButton, QScrollArea,
    QSizePolicy, QSlider, QSpinBox, QStackedWidget, QVBoxLayout, QWidget,
)

from camera import Camera, devices, formats
from canvas import Canvas
from transport import (LIVE_DEFAULTS, Link, load_config, load_tracking_config,
                       save_configs, valid_host)

STYLE = """
QWidget {color:#1F1E1C; font-size:13px}
QWidget#viewer {background:#FAF9F5}
QWidget#sidebar, QScrollArea {background:#F4F2EA; border:0; border-radius:14px}
QScrollArea > QWidget > QWidget {background:#F4F2EA}
QFrame#card {background:#FFFFFF; border:1px solid #E6E2D8; border-radius:14px}
QLabel#title {font-size:21px; font-weight:700}
QLabel#subtitle, QLabel#field {color:#6B6860; font-size:12px}
QLabel#heading {font-size:14px; font-weight:700}
QLabel#hint {color:#8C887E; font-size:12px}
QLabel#chip, QLabel#state {background:#EFECE3; color:#67635A;
    border-radius:9px; padding:4px 8px; font-size:11px}
QLabel#state[tone="loading"], QFrame#notice {background:#FAF0DF;
    color:#9A5F14; border-radius:9px}
QFrame#notice QLabel {color:#9A5F14; font-size:11px}
QLabel#state[tone="ready"] {background:#E8F3EC; color:#276B4B}
QLabel#state[tone="error"] {background:#FBEAE8; color:#A6362E}
QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit, QPushButton {
    background:#FFFFFF; border:1px solid #E6E2D8; border-radius:7px;
    padding:4px 8px; min-height:19px}
QComboBox {padding-right:20px}
QComboBox::drop-down {border:0; width:20px}
QPushButton:hover, QComboBox:hover, QSpinBox:hover,
QDoubleSpinBox:hover, QLineEdit:hover {
    border-color:#D5D0C3; background:#FAF9F5}
QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QLineEdit:focus {
    border-color:#C96442}
QPushButton:checked {background:#FAEEE8; color:#934327; border-color:#E9C7BB}
QPushButton#primary {background:#C96442; color:white; border-color:#C96442;
    font-weight:700}
QPushButton#primary:hover {background:#B85636}
QPushButton#primary:pressed {background:#A34A2C}
QPushButton#stop {background:#FBEAE8; color:#A6362E; border-color:#EBC3BE;
    font-weight:700}
QPushButton#stop:hover {background:#F7DCD8}
QPushButton:disabled, QPushButton#primary:disabled, QComboBox:disabled {
    color:#8C887E; background:#F4F2EA; border-color:#E6E2D8}
QPushButton#segment {font-size:11px; padding:3px 5px}
QCheckBox {spacing:5px; font-size:11px; color:#6B6860}
QSlider::groove:horizontal {height:4px; background:#E6E2D8; border-radius:2px}
QSlider::sub-page:horizontal {background:#D99680; border-radius:2px}
QSlider::handle:horizontal {width:12px; margin:-4px 0;
    border-radius:6px; background:#C96442}
QSlider::handle:horizontal:disabled {background:#D5D0C3}
QScrollBar:vertical {background:#F4F2EA; border:0; width:8px}
QScrollBar::handle:vertical {background:#D5D0C3; border-radius:3px;
    min-height:24px; margin:1px}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {height:0}
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {background:none}
QToolTip {background:#FFFFFF; color:#1F1E1C; border:1px solid #E6E2D8}
"""

THRESHOLDS = (
    ('detection', 'confidence', '检测置信度', 5, 95),
    ('detection', 'nms_iou', 'NMS IoU', 10, 90),
    ('reid', 'similarity_threshold', 'ReID 相似度阈值', 30, 95),
    ('reid', 'recovery_threshold', '离场找回阈值', 40, 98),
    ('reid', 'occlusion_threshold', '遮挡暂停阈值', 10, 90),
)
OPTION_DEFAULTS = dict(device='cuda:0', jpeg_quality=90)


def row(*widgets, spacing=7):
    layout = QHBoxLayout()
    layout.setSpacing(spacing)
    for widget in widgets:
        if widget is None:
            layout.addStretch()
        else:
            layout.addWidget(widget)
    return layout


def label(text, style):
    widget = QLabel(text)
    widget.setObjectName(style)
    return widget


def card():
    frame = QFrame()
    frame.setObjectName('card')
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(12, 12, 12, 12)
    layout.setSpacing(7)
    return frame, layout


def brand_icon():
    pix = QPixmap(34, 34)
    pix.fill(Qt.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.Antialiasing)
    p.setPen(Qt.NoPen)
    p.setBrush(QColor('#C96442'))
    p.drawRoundedRect(0, 0, 34, 34, 8, 8)
    pen = QPen(QColor('#FAF9F5'), 1.5)
    pen.setCapStyle(Qt.RoundCap)
    p.setPen(pen)
    for x, dx in ((8, 4), (26, -4)):
        for y, dy in ((8, 4), (26, -4)):
            p.drawLine(x, y, x + dx, y)
            p.drawLine(x, y, x, y + dy)
    p.setPen(Qt.NoPen)
    p.setBrush(QColor('#FAF9F5'))
    p.drawEllipse(15, 11, 5, 5)
    p.drawRoundedRect(12, 19, 10, 4, 2, 2)
    p.end()
    mark = QLabel()
    mark.setPixmap(pix)
    return mark


def segments(parent, choices, callback):
    group = QButtonGroup(parent)
    buttons = {}
    layout = QHBoxLayout()
    layout.setSpacing(4)
    for value, text in choices:
        button = QPushButton(text)
        button.setObjectName('segment')
        button.setCheckable(True)
        button.clicked.connect(lambda checked, key=value: callback(key))
        group.addButton(button)
        buttons[value] = button
        layout.addWidget(button, 1)
    return layout, buttons


class Viewer(QWidget):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.tracking = load_tracking_config(cfg)
        self.setObjectName('viewer')
        self.setWindowTitle('ReID Viewer  ·  实时行人跟踪')
        self.resize(1260, 780)
        self.setMinimumSize(960, 620)
        self.setStyleSheet(STYLE)
        self.camera = self.link = None
        self.worker_options = None
        self.restarting = None
        self.online = False
        self.retries = 0
        self.retired = []

        self.retry = QTimer(self, singleShot=True)
        self.retry.timeout.connect(self.start_worker)
        self.debounce = QTimer(self, singleShot=True, interval=100)
        self.debounce.timeout.connect(self.push_thresholds)
        self.save_timer = QTimer(self, singleShot=True, interval=2000)
        self.save_timer.timeout.connect(self.clear_save_feedback)

        main = QHBoxLayout(self)
        main.setContentsMargins(16, 14, 16, 14)
        main.setSpacing(12)
        main.addLayout(self.make_stage(), 1)
        self.sidebar = self.make_sidebar()
        main.addWidget(self.sidebar)

        self.canvas.displayed.connect(self.painted)
        self.media = QMediaDevices(self)
        self.media.videoInputsChanged.connect(self.hotplug)
        self.timer = QTimer(self, interval=1000)
        self.timer.timeout.connect(self.tick)
        self.timer.start()
        self.refresh()
        self.clear_stats()
        self.set_state('待机')

    def make_stage(self):
        stage = QVBoxLayout()
        stage.setSpacing(10)
        self.state = label('', 'state')
        self.device_info = label('', 'chip')
        self.show_device()
        self.collapse = QPushButton('收起面板')
        self.collapse.clicked.connect(self.toggle_sidebar)
        stage.addLayout(row(brand_icon(), label('ReID Viewer', 'title'),
                            label('实时行人跟踪', 'subtitle'), None,
                            self.device_info, self.state, self.collapse))
        frame, layout = card()
        self.canvas = Canvas()
        layout.addWidget(self.canvas, 1)
        self.size_label = label('尚未采集', 'chip')
        self.format_label = label('', 'chip')
        self.hud = QCheckBox('显示指标 HUD')
        self.hud.setChecked(True)
        self.occ = QCheckBox('显示遮挡 OCC')
        self.reid = QCheckBox('显示特征 ReID')
        for option in (self.hud, self.occ, self.reid):
            option.toggled.connect(self.options)
        layout.addLayout(row(self.size_label, self.format_label, None,
                             self.hud, self.occ, self.reid))
        stage.addWidget(frame, 1)
        return stage

    def make_sidebar(self):
        area = QScrollArea()
        area.setFixedWidth(308)
        area.setWidgetResizable(True)
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        panel = QWidget()
        panel.setObjectName('sidebar')
        area.setWidget(panel)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(9)
        layout.addWidget(self.make_capture_card())
        layout.addWidget(self.make_parameter_card())
        self.save_feedback = label('', 'hint')
        self.save_feedback.setWordWrap(True)
        self.save_feedback.hide()
        layout.addWidget(self.save_feedback)
        self.defaults_btn = QPushButton('恢复默认')
        self.defaults_btn.clicked.connect(self.restore_defaults)
        self.save_btn = QPushButton('保存配置')
        self.save_btn.clicked.connect(self.save)
        layout.addLayout(row(self.defaults_btn, None, self.save_btn))
        layout.addStretch()
        return area

    def make_capture_card(self):
        frame, layout = card()
        layout.addWidget(label('采集与控制', 'heading'))
        self.sources = QComboBox()
        self.modes = QComboBox()
        for combo in (self.sources, self.modes):
            combo.setSizeAdjustPolicy(
                QComboBox.AdjustToMinimumContentsLengthWithIcon)
            combo.currentTextChanged.connect(combo.setToolTip)
        self.refresh_btn = QPushButton('↻')
        self.refresh_btn.setFixedWidth(30)
        self.refresh_btn.setToolTip('刷新摄像头')
        self.refresh_btn.setAccessibleName('刷新摄像头')
        source_row = row(self.sources, self.refresh_btn)
        source_row.setStretch(0, 1)
        layout.addWidget(label('摄像头', 'field'))
        layout.addLayout(source_row)
        layout.addWidget(label('分辨率 / 帧率', 'field'))
        layout.addWidget(self.modes)
        self.run_btn = QPushButton()
        self.reset_btn = QPushButton('重置 ID')
        actions = row(self.run_btn, self.reset_btn)
        actions.setStretch(0, 1)
        layout.addLayout(actions)
        self.sources.currentIndexChanged.connect(self.update_modes)
        self.refresh_btn.clicked.connect(self.refresh)
        self.run_btn.clicked.connect(self.toggle_run)
        self.reset_btn.clicked.connect(self.reset)
        return frame

    def make_parameter_card(self):
        frame, layout = card()
        self.effect = label('实时生效', 'chip')
        layout.addLayout(row(label('推理参数配置', 'heading'), None, self.effect))
        tabs, self.tab_buttons = segments(
            frame, ((0, '检测与 ReID 阈值'), (1, '连接与传输')), self.select_page)
        layout.addLayout(tabs)
        self.pages = QStackedWidget()
        self.pages.addWidget(self.make_threshold_page())
        self.pages.addWidget(self.make_device_page())
        layout.addWidget(self.pages)
        self.restart_notice = QFrame()
        self.restart_notice.setObjectName('notice')
        self.restart_btn = QPushButton('立即重启')
        self.restart_btn.clicked.connect(self.restart_worker)
        notice_text = QLabel('连接或设备变更需重启推理生效')
        notice_text.setWordWrap(True)
        notice = row(notice_text, self.restart_btn, spacing=5)
        notice.setContentsMargins(6, 5, 6, 5)
        self.restart_notice.setLayout(notice)
        layout.addWidget(self.restart_notice)
        self.restart_notice.hide()
        self.select_page(0)
        self.sync_options()
        return frame

    def make_threshold_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 2, 0, 0)
        layout.setSpacing(5)
        self.threshold_controls = {}
        self.threshold_labels = {}
        for section, key, text, low, high in THRESHOLDS:
            value = label('', 'field')
            slider = QSlider(Qt.Horizontal)
            slider.setFixedHeight(15)
            slider.setAccessibleName(text)
            slider.setRange(low, high)
            slider.setSingleStep(1)
            slider.setPageStep(5)
            self.threshold_controls[section, key] = slider
            self.threshold_labels[section, key] = value
            layout.addLayout(row(label(text, 'field'), None, value))
            layout.addWidget(slider)
            slider.valueChanged.connect(
                lambda n, s=section, k=key: self.set_threshold(s, k, n / 100))
        for section, key, text, control, maximum, suffix in (
            ('tracking', 'max_targets', '最多跟踪人数', QSpinBox(), 20, ' 人'),
            ('reid', 'extract_interval', '特征采样间隔', QSpinBox(), 60, ' 帧'),
            ('tracking', 'lost_timeout', '离场保留时长', QDoubleSpinBox(), 30, ' s'),
        ):
            if isinstance(control, QDoubleSpinBox):
                control.setDecimals(1)
                control.setSingleStep(.1)
                control.setRange(0, maximum)
            else:
                control.setRange(1, maximum)
            control.setSuffix(suffix)
            control.setAccessibleName(text)
            layout.addLayout(row(label(text, 'field'), None, control))
            self.threshold_controls[section, key] = control
            control.valueChanged.connect(
                lambda n, s=section, k=key: self.set_threshold(s, k, n))
        self.sync_thresholds()
        return page

    def make_device_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 2, 0, 0)
        layout.setSpacing(7)
        layout.addWidget(label('CUDA 设备', 'field'))
        group, buttons = segments(
            page, tuple((name, name) for name in ('cuda:0', 'cuda:1')),
            lambda value: self.set_option('device', value))
        self.option_buttons = {'device': buttons}
        layout.addLayout(group)
        layout.addWidget(label('SSH 主机', 'field'))
        self.host_edit = QLineEdit(self.cfg['host'])
        self.host_edit.setAccessibleName('SSH 主机')
        self.host_edit.textChanged.connect(self.set_host)
        layout.addWidget(self.host_edit)
        self.quality_label = label('', 'field')
        self.quality = QSlider(Qt.Horizontal)
        self.quality.setAccessibleName('JPEG 质量')
        self.quality.setRange(50, 100)
        self.quality.valueChanged.connect(
            lambda value: self.set_option('jpeg_quality', value))
        self.quality.sliderReleased.connect(self.commit_jpeg_quality)
        layout.addLayout(row(label('JPEG 质量', 'field'), None, self.quality_label))
        layout.addWidget(self.quality)
        layout.addStretch()
        return page

    def sync_thresholds(self):
        for (section, key), control in self.threshold_controls.items():
            value = self.tracking[section][key]
            display = self.threshold_labels.get((section, key))
            control.blockSignals(True)
            control.setValue(round(value * 100) if display else value)
            control.blockSignals(False)
            if display:
                display.setText(f'{value:.2f}')
            control.setToolTip(str(value) if (
                (round(value * 100) if display else value) != control.value()
            ) else '')

    def set_threshold(self, section, key, value):
        self.tracking[section][key] = value
        display = self.threshold_labels.get((section, key))
        if display:
            display.setText(f'{value:.2f}')
        self.threshold_controls[section, key].setToolTip('')
        self.debounce.start()

    def push_thresholds(self):
        if self.link:
            self.link.update_tracking_config({
                section: {key: self.tracking[section][key] for key in keys}
                for section, keys in LIVE_DEFAULTS.items()
            })

    def device_options(self):
        return self.cfg['host'], self.cfg['device']

    def sync_options(self):
        for key, buttons in self.option_buttons.items():
            current = self.cfg.get(key, OPTION_DEFAULTS[key])
            group = next(iter(buttons.values())).group()
            group.setExclusive(False)
            for value, button in buttons.items():
                button.setChecked(value == current)
                button.setToolTip(f'当前配置：{current}' if current not in buttons
                                  else '')
            group.setExclusive(True)
        quality = self.cfg['jpeg_quality']
        self.quality.blockSignals(True)
        self.quality.setValue(quality)
        self.quality.blockSignals(False)
        self.quality_label.setText(str(quality))
        self.quality.setToolTip(f'当前配置：{quality}' if quality < self.quality.minimum()
                                else '')
        self.format_label.setText(f'JPEG {quality}')
        self.restart_notice.setVisible(self.camera is not None
                                       and self.worker_options is not None
                                       and self.device_options() != self.worker_options)

    def commit_jpeg_quality(self):
        if self.quality.value() != self.cfg['jpeg_quality']:
            self.set_option('jpeg_quality', self.quality.value())

    def set_host(self, value):
        host = value.strip()
        valid = valid_host(host)
        self.host_edit.setToolTip('' if valid else
                                  'SSH 主机名无效，请输入主机名或 用户名@主机名')
        if valid:
            self.set_option('host', host)

    def check_host(self, action):
        if valid_host(self.host_edit.text().strip()):
            return True
        self.save_timer.stop()
        self.save_btn.setText('保存配置')
        self.save_feedback.setText(f'{action}失败：{self.host_edit.toolTip()}')
        self.save_feedback.show()
        self.host_edit.setFocus()
        return False

    def set_option(self, key, value):
        self.cfg[key] = value
        self.sync_options()
        if self.link and key == 'jpeg_quality':
            self.link.update_frame_options(value)
        if not self.camera:
            self.show_device()

    def select_page(self, index):
        self.tab_buttons[index].setChecked(True)
        for page in range(self.pages.count()):
            vertical = QSizePolicy.Preferred if page == index else QSizePolicy.Ignored
            self.pages.widget(page).setSizePolicy(QSizePolicy.Preferred, vertical)
        self.pages.setCurrentIndex(index)
        self.update_effect()

    def update_effect(self):
        if self.pages.currentIndex() == 1:
            self.effect.setText('重启生效')
            self.effect.setToolTip('SSH 主机和 CUDA 设备变更需重启，JPEG 质量实时生效')
        elif self.online and not self.link.live_config_supported:
            self.effect.setText('远端未升级')
            self.effect.setToolTip('请更新 Linux 端 worker 和配置加载器以启用实时阈值')
        else:
            self.effect.setText('实时生效')
            self.effect.setToolTip('阈值在支持实时调参的远端运行中生效')

    def toggle_sidebar(self):
        visible = self.sidebar.isHidden()
        self.sidebar.setVisible(visible)
        self.collapse.setText('收起面板' if visible else '展开面板')

    def restore_defaults(self):
        self.cfg.update(OPTION_DEFAULTS)
        for section, defaults in LIVE_DEFAULTS.items():
            self.tracking[section].update(defaults)
        self.sync_thresholds()
        self.set_option('jpeg_quality', self.cfg['jpeg_quality'])
        self.debounce.start()

    def clear_save_feedback(self):
        self.save_feedback.hide()
        self.save_btn.setText('保存配置')

    def save(self):
        if not self.check_host('保存'):
            return
        self.save_timer.stop()
        self.save_btn.setText('保存配置')
        try:
            save_configs(self.cfg, self.tracking)
        except (OSError, ValueError, KeyError) as exc:
            self.save_feedback.setText(f'保存失败：{exc}')
            self.save_feedback.show()
            return
        self.save_feedback.hide()
        self.save_btn.setText('已保存')
        self.save_timer.start()

    def set_state(self, text, tone='idle'):
        self.state.setText(f'●  {text}')
        self.state.setProperty('tone', tone)
        self.state.style().unpolish(self.state)
        self.state.style().polish(self.state)

    def show_device(self, gpu=None):
        host, device = self.worker_options or self.device_options()
        self.device_info.setText(f'{gpu or host} · {device}')
        self.device_info.setToolTip(f'{host} · {device} · {gpu}' if gpu
                                    else f'{host} · {device}')

    def toggle_run(self):
        if self.camera:
            self.stop()
        else:
            self.start()

    def options(self):
        self.canvas.show_hud = self.hud.isChecked()
        self.canvas.occ = self.occ.isChecked()
        self.canvas.reid = self.reid.isChecked()
        self.canvas.update()

    def controls(self):
        busy = bool(self.camera)
        for w in (self.sources, self.modes, self.refresh_btn):
            w.setEnabled(not busy)
        self.run_btn.setText('停止运行' if busy else '开始运行')
        self.run_btn.setObjectName('stop' if busy else 'primary')
        self.run_btn.style().unpolish(self.run_btn)
        self.run_btn.style().polish(self.run_btn)
        self.run_btn.setEnabled(busy or self.sources.count() > 0)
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
        self.canvas.clear(
            '准备采集\n选择摄像头后，点击「开始运行」' if self.inputs else
            '未检测到摄像头\n连接摄像头后，点击「↻」刷新设备')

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
            self.set_state('摄像头断开', 'error')
            self.canvas.clear('摄像头已断开\n请重新选择设备')
        elif not self.camera:
            self.refresh()

    def clear_stats(self):
        self.captured = self.shown = self.tracks = 0
        self.baseline = (0, 0, 0)
        self.raw = self.camera.delivered if self.camera else 0
        self.interval = time.perf_counter()
        self.latencies = deque(maxlen=30)
        self.models = deque(maxlen=30)
        self.detect_times = deque(maxlen=30)
        self.canvas.set_metrics(None)

    def start(self):
        if not self.check_host('启动'):
            return
        self.clear_save_feedback()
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
        if not self.camera:
            return
        if self.restarting and self.restarting.thread.is_alive():
            self.retry.start(60)
            return
        self.restarting = None
        self.clear_stats()
        self.connect_time = time.perf_counter()
        self.set_state('连接 Linux', 'loading')
        self.worker_options = self.device_options()
        self.show_device()
        self.canvas.clear('正在连接 Linux 并加载模型…\n模型预热后开始跟踪')
        self.link = Link(self.cfg)
        self.push_thresholds()
        self.sync_options()
        self.link.ready.connect(self.connected)
        self.link.failed.connect(self.disconnected)
        self.link.received.connect(self.result)
        self.link.thread.start()

    def restart_worker(self):
        if not self.camera or not self.check_host('重启'):
            return
        self.clear_save_feedback()
        self.retry.stop()
        self.restarting = self.link
        self.retire()
        self.retries = 0
        self.worker_options = None
        self.sync_options()
        self.set_state('重启推理', 'loading')
        self.canvas.clear('正在重启推理\n摄像头保持采集')
        self.start_worker()

    @Slot(str)
    def connected(self, device):
        if not self.link or self.sender() is not self.link:
            return
        self.show_device(device)
        self.set_state('推理就绪', 'ready')
        self.online = True
        self.update_effect()
        self.clear_stats()
        self.last_result = time.perf_counter()
        self.canvas.clear('等待第一帧推理结果…')
        self.controls()

    def retire(self):
        if self.link:
            self.link.stop()
            self.retired.append(self.link)
            self.link = None
        self.online = False
        self.update_effect()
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
            self.set_state('推理启动失败', 'error')
            self.canvas.clear('推理启动失败\n请检查 SSH 登录、网络和 Linux GPU。'
                              + message)
        else:
            self.set_state(f'重启 {self.retries} / 3', 'loading')
            self.canvas.clear('SSH 推理连接中断，即将重启\n' + message)
            self.retry.start(2000 * self.retries)

    def camera_failed(self, message):
        if self.sender() is self.camera:
            self.stop()
            self.set_state('采集异常', 'error')
            self.canvas.clear('摄像头无法采集\n请检查占用及权限。' + message)

    def capture(self, image, now):
        if self.sender() is not self.camera:
            return
        self.last_capture = now
        if not self.captured:
            self.size_label.setText(f'输入 {image.width()} × {image.height()}')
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
            self.detect_times.append(item[2]['detect_ms'])
            self.canvas.present(item)

    def painted(self, delay):
        self.shown += 1
        self.latencies.append(delay)

    def reset(self):
        if self.link is None:
            return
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
            self.set_state('采集超时', 'error')
            self.canvas.clear('摄像头没有输出\n请检查占用或尝试其他格式')
            return
        if not self.online:
            if self.link and now - self.connect_time > 60:
                self.reconnect('连接 Linux 或加载模型超时')
            return
        if now - self.last_result > 5:
            self.reconnect('等待推理结果超时')
            return
        if now - self.last_result > 1:
            self.canvas.clear('等待推理结果…')
        counts = (self.captured, self.link.completed, self.shown)
        dt = now - self.interval
        capture, infer, displayed = [(x - y) / dt
                                     for x, y in zip(counts, self.baseline)]
        driver = (self.camera.delivered - self.raw) / dt
        self.raw = self.camera.delivered
        self.interval, self.baseline = now, counts
        self.canvas.set_metrics(dict(
            drv=driver, cap=capture, infer=infer, show=displayed,
            tracks=self.tracks, max_targets=self.tracking['tracking']['max_targets'],
            model=sum(self.models) / max(1, len(self.models)),
            detect=sum(self.detect_times) / max(1, len(self.detect_times)),
            delay=sum(self.latencies) / max(1, len(self.latencies)),
            drops=self.link.frames.dropped))

    def stop(self):
        self.retry.stop()
        self.debounce.stop()
        self.restarting = None
        self.worker_options = None
        if self.camera:
            camera, self.camera = self.camera, None
            camera.close()
        self.retire()
        self.clear_stats()
        self.size_label.setText('尚未采集')
        self.sync_options()
        self.show_device()
        self.set_state('待机')
        self.canvas.clear('采集已停止\n点击「开始运行」再次启动')
        if set(devices()) != set(self.inputs):
            self.refresh()

    def closeEvent(self, event):
        self.stop()
        for link in self.retired:
            link.thread.join(timeout=2)
        event.accept()


def main():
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
