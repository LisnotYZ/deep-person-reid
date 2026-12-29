"""Windows camera viewer for local OpenVINO tracking."""
import sys
import time
from collections import deque

from PySide6.QtCore import Qt, QTimer, Slot
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QPixmap
from PySide6.QtMultimedia import QMediaDevices
from PySide6.QtWidgets import (
    QApplication, QButtonGroup, QCheckBox, QComboBox, QDoubleSpinBox,
    QFrame, QHBoxLayout, QLabel, QMessageBox, QPushButton, QScrollArea,
    QSizePolicy, QSlider, QSpinBox, QStackedWidget, QVBoxLayout, QWidget,
)

from camera import Camera, devices, formats
from canvas import Canvas
from transport import (LIVE_DEFAULTS, Link, load_config, load_tracking_config,
                       save_configs)
from config_loader import OC_SORT_DEFAULTS, live_oc_sort_params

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
QComboBox, QSpinBox, QDoubleSpinBox, QPushButton {
    background:#FFFFFF; border:1px solid #E6E2D8; border-radius:7px;
    padding:4px 8px; min-height:19px}
QComboBox {padding-right:20px}
QComboBox::drop-down {border:0; width:20px}
QPushButton:hover, QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover {
    border-color:#D5D0C3; background:#FAF9F5}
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
OPTION_DEFAULTS = dict(device='CPU', reid_device='CPU', frame_format='raw',
                       jpeg_quality=90)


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
        self.canvas.target_clicked.connect(self.select_target)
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
        self.show_device(self.cfg['device'])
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
            frame, ((0, '检测与 ReID 阈值'), (1, '设备与传输')), self.select_page)
        layout.addLayout(tabs)
        self.pages = QStackedWidget()
        self.pages.addWidget(self.make_threshold_page())
        self.pages.addWidget(self.make_device_page())
        layout.addWidget(self.pages)
        self.restart_notice = QFrame()
        self.restart_notice.setObjectName('notice')
        self.restart_btn = QPushButton('立即重启')
        self.restart_btn.clicked.connect(self.restart_worker)
        notice = row(QLabel('设备变更需重启推理生效'), self.restart_btn, spacing=5)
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
        layout.addWidget(label('跟踪算法', 'field'))
        algorithm, self.algorithm_buttons = segments(
            page, (('reid', 'ReID 多目标'), ('oc_sort', 'OC-SORT')),
            lambda value: self.set_tracking_option('algorithm', value))
        layout.addLayout(algorithm)
        self.box_mode_row = QWidget()
        box_mode = QVBoxLayout(self.box_mode_row)
        box_mode.setContentsMargins(0, 0, 0, 0)
        box_mode.setSpacing(5)
        box_mode.addWidget(label('显示框模式', 'field'))
        segments_row, self.box_mode_buttons = segments(
            self.box_mode_row, (('head', '人头框'), ('body', '全身框')),
            lambda value: self.set_tracking_option('ocsort_box_mode', value))
        box_mode.addLayout(segments_row)
        layout.addWidget(self.box_mode_row)
        self.threshold_controls = {}
        self.threshold_labels = {}
        self.threshold_titles = {}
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
            title = self.threshold_titles[section, key] = label(text, 'field')
            layout.addLayout(row(title, None, value))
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
            title = self.threshold_titles[section, key] = label(text, 'field')
            layout.addLayout(row(title, None, control))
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
        self.option_buttons = {}
        for key, title, choices in (
            ('device', '检测推理设备', tuple((s, s) for s in ('CPU', 'GPU', 'AUTO'))),
            ('reid_device', 'ReID 特征设备', (('CPU', 'CPU'), ('GPU', 'GPU'))),
            ('frame_format', '本机帧传递格式', (('raw', '原始 BGR'), ('jpeg', 'JPEG'))),
        ):
            layout.addWidget(label(title, 'field'))
            group, buttons = segments(
                page, choices, lambda value, name=key: self.set_option(name, value))
            self.option_buttons[key] = buttons
            layout.addLayout(group)
        self.quality_label = label('', 'field')
        self.quality = QSlider(Qt.Horizontal)
        self.quality.setAccessibleName('JPEG 质量')
        self.quality.setRange(50, 100)
        self.quality.valueChanged.connect(
            lambda value: self.set_option('jpeg_quality', value))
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
        self.sync_tracking_options()

    def sync_tracking_options(self):
        tracking = self.tracking['tracking']
        oc_sort = tracking['algorithm'] == 'oc_sort'
        self.algorithm_buttons[tracking['algorithm']].setChecked(True)
        self.box_mode_buttons[tracking['ocsort_box_mode']].setChecked(True)
        self.box_mode_row.setVisible(oc_sort)
        self.box_mode_row.setEnabled(oc_sort)
        self.sync_threshold_tooltips()

    def sync_threshold_tooltips(self):
        oc_sort = self.tracking['tracking']['algorithm'] == 'oc_sort'
        tips = {}
        disabled = {}
        if oc_sort:
            p = live_oc_sort_params(self.tracking)
            ref = OC_SORT_DEFAULTS
            tips = {
                ('detection', 'confidence'):
                    f"高分 {p['high_thresh']:.2f}，低分 {p['low_thresh']:.2f}。"
                    f"CV22 原版 {ref['high_thresh']:.2f} / {ref['low_thresh']:.2f}。",
                ('detection', 'nms_iou'):
                    f"人头和全身分别执行 NMS，IoU {self.tracking['detection']['nms_iou']:.2f}。"
                    'CV22 原版 0.45。',
                ('reid', 'recovery_threshold'):
                    f"找回要求余弦距离 < {p['appearance_thresh']:.4f}。"
                    f"CV22 原版 {ref['appearance_thresh']:.2f}。",
                ('reid', 'occlusion_threshold'):
                    f"重叠人头框 IoU > {p['occlusion_iou_thresh']:.2f} 时计入遮挡判定。"
                    f"CV22 原版 {ref['occlusion_iou_thresh']:.2f}。",
                ('tracking', 'lost_timeout'):
                    f"主目标等待 {p['max_refound_age']} 帧，轨迹保留 {p['max_age']} 帧。"
                    f"CV22 原版 {ref['max_refound_age']} / {ref['max_age']} 帧。",
                ('tracking', 'max_targets'):
                    f"最多显示 {self.tracking['tracking']['max_targets']} 人，主目标优先。"
                    'CV22 原版输出单个主目标。',
            }
            disabled = {
                ('reid', 'similarity_threshold'): 'OC-SORT 使用 IoU 和运动方向关联，离场找回使用独立阈值。',
                ('reid', 'extract_interval'): 'OC-SORT 在主目标可见且匹配到全身框时逐帧提取特征。',
            }
        for field, control in self.threshold_controls.items():
            section, key = field
            value = self.tracking[section][key]
            shown = round(value * 100) if field in self.threshold_labels else value
            fallback = str(value) if shown != control.value() else ''
            tip = tips.get(field, disabled.get(field, fallback))
            control.setToolTip(tip)
            self.threshold_titles[field].setToolTip(tip)
            control.setEnabled(field not in disabled)

    def set_tracking_option(self, key, value):
        if self.tracking['tracking'][key] == value:
            return
        self.tracking['tracking'][key] = value
        self.sync_tracking_options()
        self.apply_tracking_options(reset=key == 'algorithm')

    def apply_tracking_options(self, *, reset):
        self.debounce.stop()
        if self.link:
            self.tracks = 0
            self.canvas.clear('等待切换后的跟踪结果…')
        self.push_thresholds(reset=reset)

    def set_threshold(self, section, key, value):
        self.tracking[section][key] = value
        display = self.threshold_labels.get((section, key))
        if display:
            display.setText(f'{value:.2f}')
        self.sync_threshold_tooltips()
        self.debounce.start()

    def push_thresholds(self, *, reset=False):
        if self.link:
            patch = {
                section: {key: self.tracking[section][key] for key in keys}
                for section, keys in LIVE_DEFAULTS.items()
            }
            self.link.update_tracking_config(patch, reset=reset)

    def device_options(self):
        return self.cfg['device'], self.cfg.get('reid_device', 'CPU')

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
        jpeg = self.cfg['frame_format'] == 'jpeg'
        self.quality.setEnabled(jpeg)
        self.quality_label.setText(str(quality))
        self.format_label.setText(f'JPEG {quality}' if jpeg else '原始 BGR')
        self.restart_notice.setVisible(self.camera is not None
                                       and self.worker_options is not None
                                       and self.device_options() != self.worker_options)

    def set_option(self, key, value):
        self.cfg[key] = value
        self.sync_options()
        if self.link and key in ('frame_format', 'jpeg_quality'):
            self.link.update_frame_options(self.cfg['frame_format'],
                                           self.cfg['jpeg_quality'])
        if not self.camera:
            self.show_device(self.cfg['device'])

    def select_page(self, index):
        self.tab_buttons[index].setChecked(True)
        for page in range(self.pages.count()):
            vertical = QSizePolicy.Preferred if page == index else QSizePolicy.Ignored
            self.pages.widget(page).setSizePolicy(QSizePolicy.Preferred, vertical)
        self.pages.setCurrentIndex(index)
        self.effect.setText('实时生效' if index == 0 else '重启生效')
        self.effect.setToolTip('阈值和帧传递设置运行中生效，设备变更需重启')

    def toggle_sidebar(self):
        visible = self.sidebar.isHidden()
        self.sidebar.setVisible(visible)
        self.collapse.setText('收起面板' if visible else '展开面板')

    def restore_defaults(self):
        self.cfg.update(OPTION_DEFAULTS)
        tracking = self.tracking['tracking']
        reset = tracking['algorithm'] != LIVE_DEFAULTS['tracking']['algorithm']
        for section, defaults in LIVE_DEFAULTS.items():
            self.tracking[section].update(defaults)
        self.sync_thresholds()
        self.set_option('frame_format', self.cfg['frame_format'])
        if reset:
            self.apply_tracking_options(reset=True)
        else:
            self.debounce.start()

    def clear_save_feedback(self):
        self.save_feedback.hide()
        self.save_btn.setText('保存配置')

    def save(self):
        self.save_timer.stop()
        try:
            save_configs(self.cfg, self.tracking)
        except (OSError, ValueError) as exc:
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

    def show_device(self, device):
        parts = device.split(' · ')
        text = f'{parts[0]} · {parts[-1]}' if len(parts) >= 3 else f'OpenVINO · {device}'
        self.device_info.setText(text)
        self.device_info.setToolTip(f'本地 OpenVINO · {device}')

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
        self.set_state('加载模型', 'loading')
        self.show_device(self.cfg['device'])
        self.canvas.clear('正在加载推理模型\n本地 OpenVINO 预热完成后开始跟踪')
        self.link = Link(self.cfg)
        self.worker_options = self.device_options()
        self.push_thresholds()
        self.sync_options()
        self.link.ready.connect(self.connected)
        self.link.device_changed.connect(self.update_device)
        self.link.failed.connect(self.disconnected)
        self.link.received.connect(self.result)
        self.link.thread.start()

    def restart_worker(self):
        if not self.camera:
            return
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
        self.update_device(device)
        self.set_state('推理就绪', 'ready')
        self.online = True
        self.clear_stats()
        self.last_result = time.perf_counter()
        self.canvas.clear('等待第一帧推理结果…')
        self.controls()

    @Slot(str)
    def update_device(self, device):
        if self.link and self.sender() is self.link:
            self.show_device(device)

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
            self.set_state('推理启动失败', 'error')
            self.canvas.clear('推理启动失败\n请检查模型文件、缓存目录和设备。'
                              + message)
        else:
            self.set_state(f'重启 {self.retries} / 3', 'loading')
            self.canvas.clear('本地推理中断，即将重启\n' + message)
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
            result = item[2]
            tracking = self.tracking['tracking']
            if (result['algorithm'] != tracking['algorithm'] or
                    (result['algorithm'] == 'oc_sort'
                     and result['box_mode'] != tracking['ocsort_box_mode'])):
                return
            self.retries = 0
            self.last_result = time.perf_counter()
            self.tracks = len(item[2]['tracks'])
            self.models.append(item[2]['model_ms'])
            self.detect_times.append(item[2]['detect_ms'])
            self.canvas.present(item)

    @Slot(float, float)
    def select_target(self, x, y):
        if self.link and self.tracking['tracking']['algorithm'] == 'oc_sort':
            self.link.select_target(x, y)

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
            self.set_state('采集超时', 'error')
            self.canvas.clear('摄像头没有输出\n请检查占用或尝试其他格式')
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
        self.show_device(self.cfg['device'])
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
