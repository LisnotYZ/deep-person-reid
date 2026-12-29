"""Paint tracked frames, status and metrics in the same viewport."""
import time

from PySide6.QtCore import Qt, QRectF, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QWidget

COLORS = ['#52C488', '#60A5FA', '#E08B5A', '#C084FC', '#38BDF8']


class Canvas(QWidget):
    displayed = Signal(float)
    target_clicked = Signal(float, float)

    def __init__(self):
        super().__init__()
        self.setMinimumSize(320, 260)
        self.item = None
        self.message = '选择摄像头后，点击「开始运行」'
        self.detail = ''
        self.occ = self.reid = False
        self.show_hud = True
        self.metrics = None
        self.fresh = False

    def clear(self, message):
        self.item = None
        self.message, _, self.detail = message.partition('\n')
        self.fresh = False
        self.update()

    def present(self, item):
        self.item = item
        self.fresh = True
        self.update()

    def set_metrics(self, metrics):
        self.metrics = metrics
        self.update()

    def frame_rect(self, image):
        scale = min(self.width() / image.width(), self.height() / image.height())
        w, h = image.width() * scale, image.height() * scale
        rect = QRectF((self.width() - w) / 2, (self.height() - h) / 2, w, h)
        return rect, scale

    def mousePressEvent(self, event):
        if self.item and event.button() == Qt.LeftButton:
            _, image, result = self.item
            frame, scale = self.frame_rect(image)
            point = event.position()
            if (result.get('algorithm') == 'oc_sort' and frame.contains(point)
                    and point.x() < frame.right()
                    and point.y() < frame.bottom()):
                point = (point - frame.topLeft()) / scale
                self.target_clicked.emit(point.x(), point.y())
                event.accept()
                return
        super().mousePressEvent(event)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHints(QPainter.Antialiasing | QPainter.TextAntialiasing)
        viewport = QRectF(self.rect())
        clip = QPainterPath()
        clip.addRoundedRect(viewport, 10, 10)
        p.setClipPath(clip)
        p.fillRect(viewport, QColor('#181715'))
        frame = viewport
        if self.item:
            now, image, result = self.item
            frame, scale = self.frame_rect(image)
            w, h = frame.width(), frame.height()
            p.drawImage(frame, image)
            p.save()
            p.translate(frame.topLeft())
            p.setClipRect(QRectF(0, 0, w, h), Qt.IntersectClip)
            self.draw_tracks(p, result['tracks'], scale, w, h)
            p.restore()
        else:
            self.draw_status(p, viewport)
        if self.show_hud and self.metrics:
            self.draw_hud(p, frame)
        p.end()
        if self.fresh:
            self.fresh = False
            self.displayed.emit(1000 * (time.perf_counter() - now))

    def draw_tracks(self, p, tracks, scale, w, h):
        p.setFont(QFont('Segoe UI', 9, QFont.DemiBold))
        for t in sorted(tracks, key=lambda t: t.get('primary', False)):
            x, y, right, bottom = [value * scale for value in t['box']]
            color = QColor('#E8B858' if t['uncertain'] else
                           COLORS[t['color'] % len(COLORS)])
            label = 'ID?' if t['uncertain'] else f"ID {t['id']}"
            primary = t.get('primary', False)
            if primary:
                label = f'★ 主 {label}'
                color = QColor('#FFD27A')
            if self.occ and t['occluded']:
                label += '  OCC'
            if self.reid and t['sampled']:
                label += '  ReID'
            p.setBrush(Qt.NoBrush)
            style = Qt.DashLine if t['uncertain'] else Qt.SolidLine
            p.setPen(QPen(color, 3 if primary else 2, style))
            p.drawRoundedRect(QRectF(x, y, right - x, bottom - y), 6, 6)
            width = p.fontMetrics().horizontalAdvance(label) + 14
            if width + 2 > w or h < 23:
                continue
            area = QRectF(min(max(1, x), w - width - 1),
                          min(max(1, y - 23), h - 22), width, 21)
            p.setPen(QPen(color, 1))
            p.setBrush(QColor(24, 23, 21, 224))
            p.drawRoundedRect(area, 8, 8)
            p.drawText(area, Qt.AlignCenter, label)

    def draw_status(self, p, viewport):
        x, y = viewport.center().x(), viewport.center().y()
        p.setPen(QPen(QColor('#938E84'), 1.5))
        p.drawRoundedRect(QRectF(x - 16, y - 52, 32, 22), 5, 5)
        p.drawEllipse(QRectF(x - 5, y - 46, 10, 10))
        p.drawLine(int(x - 8), int(y - 55), int(x + 2), int(y - 55))
        p.setPen(QColor('#E4DFD4'))
        p.setFont(QFont('Microsoft YaHei UI', 11))
        p.drawText(QRectF(22, y - 19, viewport.width() - 44, 32),
                   Qt.AlignCenter | Qt.TextWordWrap, self.message)
        if self.detail:
            p.setPen(QColor('#938E84'))
            p.setFont(QFont('Microsoft YaHei UI', 9))
            p.drawText(QRectF(30, y + 16, viewport.width() - 60, y - 25),
                       Qt.AlignHCenter | Qt.TextWordWrap, self.detail)

    def draw_hud(self, p, frame):
        m = self.metrics
        result = self.item[2] if self.item else {}
        algorithm = 'ReID'
        if result.get('algorithm') == 'oc_sort':
            mode = '全身' if result.get('box_mode') == 'body' else '人头'
            algorithm = f'OC-SORT ({mode})'
        lines = [
            ('#6EE7B7', f"推理 {m['infer']:.1f} FPS",
             f"驱动 {m['drv']:.0f} · 采集 {m['cap']:.0f} · 显示 {m['show']:.1f}"),
            ('#F5A97F', f"跟踪 {m['tracks']} / {m['max_targets']} 人", algorithm),
            ('#7DD3FC', f"耗时 {m['model']:.1f} ms",
             f"检测 {m['detect']:.1f} ms"),
            ('#FCD34D', f"延迟 {m['delay']:.0f} ms", ''),
            ('#FCA5A5' if m['drops'] else '#D8B4FE', f"丢帧 {m['drops']}", ''),
        ]
        primary = QFont('Microsoft YaHei UI')
        primary.setPixelSize(11)
        primary.setWeight(QFont.DemiBold)
        secondary = QFont(primary)
        secondary.setPixelSize(10)
        secondary.setWeight(QFont.Normal)
        p.setFont(primary)
        advances = [p.fontMetrics().horizontalAdvance(label)
                    for _, label, _ in lines]
        p.setFont(secondary)
        width = max(advance + (9 + p.fontMetrics().horizontalAdvance(detail)
                               if detail else 0)
                    for advance, (_, _, detail) in zip(advances, lines))
        x = min(frame.x() + 12, max(12, self.width() - width - 32))
        y = min(frame.y() + 12, max(12, self.height() - 99))
        p.setPen(QPen(QColor(255, 255, 255, 28), 1))
        p.setBrush(QColor(20, 19, 17, 196))
        p.drawRoundedRect(QRectF(x, y, width + 18, 86), 8, 8)
        for advance, (color, label, detail) in zip(advances, lines):
            p.setFont(primary)
            p.setPen(QColor(color))
            p.drawText(QRectF(x + 9, y + 5, advance + 1, 15),
                       Qt.AlignVCenter, label)
            if detail:
                p.setFont(secondary)
                p.setPen(QColor('#B8B3A8'))
                p.drawText(QRectF(x + 18 + advance, y + 5, width, 15),
                           Qt.AlignVCenter, detail)
            y += 15
