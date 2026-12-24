"""One SSH process per session, with bounded asynchronous frame delivery."""
import io
import re
import shlex
import subprocess
import sys
import threading
import zipfile
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import yaml
from PySide6.QtCore import QObject, Signal
from PySide6.QtGui import QImage

from protocol import receive, send

HERE = Path(__file__).resolve().parent
FROZEN = getattr(sys, 'frozen', False)
APP_DIR = Path(sys.executable).parent if FROZEN else HERE

# Reserve stdout exclusively for protocol data, including during model imports.
BOOT = """
import io, sys, tempfile, zipfile, signal
output, sys.stdout = sys.stdout.buffer, sys.stderr
signal.signal(signal.SIGHUP, lambda *_: sys.exit(0))
with tempfile.TemporaryDirectory(prefix='reid-live-') as folder:
    size = int.from_bytes(sys.stdin.buffer.read(4), 'big')
    if not 0 < size < 1048576:
        raise ValueError('invalid package size')
    with zipfile.ZipFile(io.BytesIO(sys.stdin.buffer.read(size))) as archive:
        archive.extractall(folder)
    sys.path.insert(0, folder)
    from worker import serve
    try:
        serve(output, sys.argv[1])
    except (EOFError, BrokenPipeError):
        pass
"""


def load_config():
    cfg = yaml.safe_load((APP_DIR / 'config.yaml').read_text(encoding='utf8'))
    if not re.fullmatch(r'[a-zA-Z0-9_][a-zA-Z0-9_.@-]*', cfg['host']):
        raise ValueError('SSH 主机名无效')
    if not re.fullmatch('cuda:[0-9]+', cfg['device']):
        raise ValueError('请指定 cuda:0 或其他 CUDA 设备')
    if type(cfg['jpeg_quality']) is not int or not 1 <= cfg['jpeg_quality'] <= 100:
        raise ValueError('JPEG 质量应为 1 到 100')
    for key in ('project', 'python'):
        if not cfg[key].startswith('/'):
            raise ValueError(f'{key} 应使用 Linux 绝对路径')
    return cfg


def package():
    live = HERE / 'remote' if FROZEN else HERE
    offline = live if FROZEN else HERE.parent / 'video_tracking'
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', zipfile.ZIP_DEFLATED) as archive:
        for name in ('worker.py', 'protocol.py'):
            archive.write(live / name, name)
        for name in ('main.py', 'inference.py', 'tracker.py', 'config.yaml'):
            archive.write(offline / name, name)
    return buf.getvalue()


def connect(cfg):
    payload = package()
    command = ('cd ' + shlex.quote(cfg['project']) +
               ' && exec env YOLOv5_AUTOINSTALL=false ' +
               shlex.join([cfg['python'], '-B', '-c', BOOT, cfg['device']]))
    return subprocess.Popen(
        ['ssh.exe', '-T', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=6',
         '-o', 'StrictHostKeyChecking=yes', '-o', 'ServerAliveInterval=3',
         '-o', 'ServerAliveCountMax=2', cfg['host'], command],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        creationflags=subprocess.CREATE_NO_WINDOW), payload


def encode(image, quality):
    bgr = image.convertToFormat(QImage.Format_BGR888)
    pixels = np.ndarray((bgr.height(), bgr.width(), 3), dtype=np.uint8,
                        buffer=bgr.constBits(), strides=(bgr.bytesPerLine(), 3, 1))
    ok, buf = cv2.imencode('.jpg', pixels, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError('JPEG 编码失败')
    return memoryview(buf)


class Frames:
    """All operations run under the connection condition lock."""

    def __init__(self):
        self.session = self.seq = self.dropped = 0
        self.latest = None
        self.pending = {}

    def reset(self):
        self.session += 1
        self.latest = None
        # Keep old requests charged against the limit until answered.

    def offer(self, image, now):
        self.seq += 1
        self.dropped += self.latest is not None
        self.latest = (self.session, self.seq, now, image)

    def available(self):
        return self.latest is not None and len(self.pending) < 2

    def take(self):
        session, seq, now, image = self.latest
        self.latest = None
        self.pending[seq] = (session, now, image)
        return dict(type='frame', session=session, seq=seq, timestamp=now), image

    def match(self, result):
        session, now, image = self.pending.pop(result['seq'])
        if session != result['session']:
            raise ValueError('会话编号不匹配')
        if session == self.session:
            return now, image, result


class Link(QObject):
    ready = Signal(str)
    failed = Signal(str)
    received = Signal()

    def __init__(self, config):
        super().__init__()
        self.cfg = config
        self.frames = Frames()
        self.lock = threading.Condition()
        self.stopped = False
        self.output = None
        self.completed = 0
        self.process = None
        self.thread = threading.Thread(target=self.run, daemon=True)

    def offer(self, image, now):
        with self.lock:
            self.frames.offer(image, now)
            self.lock.notify()

    def reset(self):
        with self.lock:
            self.frames.reset()
            self.output = None

    def pop(self):
        with self.lock:
            result, self.output = self.output, None
            return result

    def stop(self):
        with self.lock:
            self.stopped = True
            self.lock.notify_all()
        if self.process and self.process.poll() is None:
            self.process.terminate()

    def writer(self):
        try:
            while True:
                with self.lock:
                    self.lock.wait_for(lambda: self.stopped or
                                       self.frames.available())
                    if self.stopped:
                        return
                    meta, image = self.frames.take()
                jpeg = encode(image, self.cfg['jpeg_quality'])
                send(self.process.stdin, meta, jpeg)
        except Exception as exc:
            self.errors.append(str(exc))
            if self.process.poll() is None:
                self.process.terminate()

    def drain(self):
        for line in self.process.stderr:
            self.errors.append(line.decode('utf8', 'replace').strip())

    def run(self):
        self.errors = deque(maxlen=6)
        sender = reader = None
        try:
            self.process, payload = connect(self.cfg)
            p = self.process
            if self.stopped:
                return
            reader = threading.Thread(target=self.drain, daemon=True)
            reader.start()
            p.stdin.write(len(payload).to_bytes(4, 'big') + payload)
            p.stdin.flush()
            hello, _ = receive(p.stdout)
            if hello['type'] != 'ready':
                raise ValueError('未收到 GPU 就绪消息')
            self.ready.emit(hello['gpu'])
            sender = threading.Thread(target=self.writer, daemon=True)
            sender.start()
            while not self.stopped:
                result, _ = receive(p.stdout)
                if result['type'] != 'result':
                    raise ValueError('结果格式错误')
                with self.lock:
                    item = self.frames.match(result)
                    self.lock.notify()
                    if item is not None:
                        self.completed += 1
                        notify = self.output is None
                        self.output = item
                        if notify:
                            self.received.emit()
        except Exception as exc:
            error = str(exc)
        finally:
            report = not self.stopped
            self.stop()
            if self.process:
                self.process.wait()
                for thread in (sender, reader):
                    if thread:
                        thread.join(timeout=2)
                for stream in (p.stdin, p.stdout, p.stderr):
                    try:
                        stream.close()
                    except OSError:
                        pass
            if report:
                self.failed.emit(' · '.join(self.errors) or error)
