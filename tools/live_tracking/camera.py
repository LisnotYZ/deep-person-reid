"""Single active Qt camera, with stable device IDs and native formats."""
import time

from PySide6.QtCore import QObject, Signal, Slot
from PySide6.QtMultimedia import (QCamera, QMediaCaptureSession, QMediaDevices,
                                  QVideoFrame, QVideoSink)


def devices():
    return {bytes(dev.id()): dev for dev in QMediaDevices.videoInputs()}


def formats(device):
    choices = {}
    for fmt in device.videoFormats():
        size = fmt.resolution()
        if size.isEmpty():
            continue
        name = fmt.pixelFormat().name.removeprefix('Format_')
        key = (size.width(), size.height(), fmt.maxFrameRate(), name)
        choices[key] = fmt

    def priority(key):
        w, h, rate, name = key
        return (abs(w - 1920) + abs(h - 1080), abs(rate - 30),
                name != 'NV12', name)

    return [(f'{w} × {h}   /   {fps:g} fps   /   {name}', choices[key])
            for key in sorted(choices, key=priority)
            for w, h, fps, name in [key]] or [('系统默认', None)]


class RateLimit:
    """Some Windows drivers deliver 60 Hz even for a 30 Hz format."""

    def __init__(self, fps):
        self.period = 1 / fps if fps > 0 else 0
        self.due = None

    def accept(self, now):
        if not self.period:
            return True
        if self.due is None or now > self.due + self.period:
            self.due = now
        if now < self.due - self.period * .25:
            return False
        self.due += self.period
        return True


class Camera(QObject):
    image = Signal(object, float)
    failed = Signal(str)

    def __init__(self, device, fmt):
        super().__init__()
        self.device_id = bytes(device.id())
        self.delivered = 0
        self.rate = RateLimit(fmt.maxFrameRate() if fmt else 0)
        self.camera = QCamera(device, self)
        self.session = QMediaCaptureSession(self)
        self.sink = QVideoSink(self)
        if fmt is not None:
            self.camera.setCameraFormat(fmt)
        self.session.setCamera(self.camera)
        self.session.setVideoSink(self.sink)
        self.sink.videoFrameChanged.connect(self.on_frame)
        self.camera.errorOccurred.connect(self.on_error)

    def on_error(self, code, message):
        self.failed.emit(message or str(code))

    @Slot(QVideoFrame)
    def on_frame(self, frame):
        if frame.isValid():
            now = time.perf_counter()
            self.delivered += 1
            if not self.rate.accept(now):
                return
            image = frame.toImage()
            if not image.isNull():
                self.image.emit(image, now)

    def close(self):
        self.camera.stop()
        self.session.setVideoSink(None)
        self.session.setCamera(None)
        self.deleteLater()
