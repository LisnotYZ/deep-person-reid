"""Paint each result on its source image, scaling both as a single view."""
import time

from PySide6.QtCore import Qt, QRectF, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import QWidget

COLORS = ['#28dc28', '#328cff', '#ff4632', '#e63ce6', '#1edcf0']


class Canvas(QWidget):
    displayed = Signal(float)

    def __init__(self):
        super().__init__()
        self.setMinimumSize(640, 360)
        self.item = None
        self.message = '选择摄像头后，点击「开始运行」'
        self.occ = self.reid = False
        self.fresh = False

    def clear(self, message):
        self.item = None
        self.message = message
        self.fresh = False
        self.update()

    def present(self, item):
        self.item = item
        self.fresh = True
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor('#0d1420'))
        if not self.item:
            p.setPen(QColor('#acbfd3'))
            p.setFont(QFont('Microsoft YaHei UI', 12))
            p.drawText(self.rect().adjusted(36, 16, -36, -16),
                       Qt.AlignCenter | Qt.TextWordWrap, self.message)
            p.end()
            return
        now, image, result = self.item
        scale = min(self.width() / image.width(), self.height() / image.height())
        w, h = image.width() * scale, image.height() * scale
        p.translate((self.width() - w) / 2, (self.height() - h) / 2)
        p.setClipRect(QRectF(0, 0, w, h))
        p.drawImage(QRectF(0, 0, w, h), image)
        p.setFont(QFont('Segoe UI', 10, QFont.Bold))
        for t in result['tracks']:
            x, y, right, bottom = [v * scale for v in t['box']]
            color = QColor('#ffff00' if t['uncertain'] else
                           COLORS[t['color'] % len(COLORS)])
            label = 'ID?' if t['uncertain'] else f"ID {t['id']}"
            if self.occ and t['occluded']:
                label += '  OCC'
            if self.reid and t['sampled']:
                label += '  ReID'
            p.setPen(QPen(color, 2))
            p.drawRect(QRectF(x, y, right - x, bottom - y))
            width = p.fontMetrics().horizontalAdvance(label) + 14
            area = QRectF(min(x, w - width), max(0, y - 24), width, 24)
            p.fillRect(area, QColor(7, 14, 25, 223))
            p.drawText(area, Qt.AlignCenter, label)
        p.end()
        if self.fresh:
            self.fresh = False
            self.displayed.emit(1000 * (time.perf_counter() - now))
