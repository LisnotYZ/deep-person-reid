"""SSH worker process with bounded asynchronous frame delivery."""
import os
import re
import shlex
import subprocess
import sys
import tempfile
import threading
from collections import deque
from copy import deepcopy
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
ROOT = HERE.parents[1]
if not FROZEN:
    sys.path.insert(0, str(HERE.parent / 'video_tracking'))
from config_loader import LIVE_DEFAULTS, read_config, validate_config


def _resolve_path(value, roots, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'{field} 需指定有效路径')
    path = Path(value).expanduser()
    candidates = [path] if path.is_absolute() else [root / path for root in roots]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    searched = '、'.join(str(candidate) for candidate in candidates)
    raise FileNotFoundError(f'找不到 {field} 文件：{searched}')


def valid_host(host):
    return (isinstance(host, str)
            and re.fullmatch(r'[a-zA-Z0-9_][a-zA-Z0-9_.@-]*', host) is not None)


def validate_connection(cfg):
    if not valid_host(cfg.get('host')):
        raise ValueError('SSH 主机名无效，请输入主机名或 用户名@主机名')
    device = cfg.get('device')
    if not isinstance(device, str) or not re.fullmatch(r'cuda:[0-9]+', device):
        raise ValueError('请指定 cuda:0 或其他 CUDA 设备')
    quality = cfg.get('jpeg_quality')
    if type(quality) is not int or not 1 <= quality <= 100:
        raise ValueError('JPEG 质量应为 1 到 100')
    for key in ('project', 'python'):
        path = cfg.get(key)
        if not isinstance(path, str) or not path.startswith('/') or not path.strip('/ '):
            raise ValueError(f'{key} 应使用 Linux 绝对路径')


def load_config(path=None):
    roots = (APP_DIR, APP_DIR / '_internal') if FROZEN else (ROOT,)
    if path is None:
        path = 'config.yaml' if FROZEN else HERE / 'config.yaml'
    config_path = _resolve_path(str(path), roots, '配置')
    cfg = yaml.safe_load(config_path.read_text(encoding='utf-8'))
    if not isinstance(cfg, dict):
        raise ValueError('配置文件必须是键值映射')
    validate_connection(cfg)
    cfg['tracking_config'] = _resolve_path(
        cfg.get('tracking_config', 'tools/video_tracking/config.yaml'),
        roots, 'tracking_config')
    return dict(cfg, config_path=config_path)


def load_tracking_config(cfg):
    return read_config(Path(cfg['tracking_config']))


def _save_yaml(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8',
                                         dir=path.parent, delete=False) as file:
            temp = Path(file.name)
            yaml.safe_dump(data, file, sort_keys=False, allow_unicode=True)
            file.flush()
            os.fsync(file.fileno())
        temp.replace(path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def save_configs(cfg, tracking_cfg):
    validate_connection(cfg)
    tracking_cfg = validate_config(deepcopy(tracking_cfg))
    original = cfg['config_path']
    try:
        data = yaml.safe_load(original.read_text(encoding='utf-8'))
    except yaml.YAMLError as exc:
        raise ValueError(f'配置文件无法读取：{exc}') from exc
    if not isinstance(data, dict):
        raise ValueError('配置文件必须是键值映射')
    for key in ('host', 'device', 'jpeg_quality'):
        data[key] = cfg[key]
    config_path = original
    tracking_path = Path(cfg['tracking_config'])
    if FROZEN:
        internal = APP_DIR / '_internal'
        if config_path.is_relative_to(internal):
            config_path = APP_DIR / 'config.yaml'
        if tracking_path.is_relative_to(internal):
            relative = tracking_path.relative_to(internal)
            tracking_path = APP_DIR / relative
            data['tracking_config'] = relative.as_posix()
    _save_yaml(tracking_path, tracking_cfg)
    _save_yaml(config_path, data)
    cfg.update(config_path=config_path, tracking_config=tracking_path)


def connect(cfg):
    validate_connection(cfg)
    command = ('cd ' + shlex.quote(cfg['project']) +
               ' && exec env YOLOv5_AUTOINSTALL=false ' +
               shlex.join([cfg['python'], '-B', 'tools/live_tracking/worker.py',
                           cfg['device']]))
    return subprocess.Popen(
        ['ssh.exe', '-T', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=6',
         '-o', 'StrictHostKeyChecking=yes', '-o', 'ServerAliveInterval=3',
         '-o', 'ServerAliveCountMax=2', cfg['host'], command],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))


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
        self.cfg = dict(config)
        self.frames = Frames()
        self.lock = threading.Condition()
        self.pending_config = {}
        self.jpeg_quality = config['jpeg_quality']
        self.stopped = False
        self.worker_ready = False
        self.live_config_supported = False
        self.output = None
        self.completed = 0
        self.process = None
        self.stop_timer = None
        self.thread = threading.Thread(target=self.run, daemon=True)

    def offer(self, image, now):
        with self.lock:
            if self.stopped:
                return
            self.frames.offer(image, now)
            self.lock.notify()

    def update_tracking_config(self, tracking_cfg):
        with self.lock:
            if self.stopped or (self.worker_ready and not self.live_config_supported):
                return
            for section, values in tracking_cfg.items():
                self.pending_config.setdefault(section, {}).update(values)
            self.lock.notify_all()

    def update_frame_options(self, jpeg_quality):
        with self.lock:
            self.jpeg_quality = jpeg_quality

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
            if self.stopped:
                return
            self.stopped = True
            self.lock.notify_all()
            if self.process is not None:
                self.stop_timer = threading.Timer(1.5, self.terminate)
                self.stop_timer.daemon = True
                self.stop_timer.start()

    def terminate(self):
        with self.lock:
            process = self.process
        if process is not None and process.poll() is None:
            try:
                process.terminate()
            except ProcessLookupError:
                pass

    def writer(self):
        try:
            while True:
                with self.lock:
                    self.lock.wait_for(
                        lambda: self.stopped
                        or (self.worker_ready and
                            ((self.live_config_supported and self.pending_config)
                             or self.frames.available())))
                    image = None
                    if self.stopped:
                        meta = dict(type='stop')
                    elif self.live_config_supported and self.pending_config:
                        meta = dict(type='config', tracking=self.pending_config)
                        self.pending_config = {}
                    else:
                        meta, image = self.frames.take()
                        quality = self.jpeg_quality
                if image is not None:
                    send(self.process.stdin, meta, encode(image, quality))
                else:
                    send(self.process.stdin, meta)
                    if meta['type'] == 'stop':
                        return
        except Exception as exc:
            self.errors.append(str(exc))
            self.terminate()

    def drain(self):
        for line in self.process.stderr:
            self.errors.append(line.decode('utf8', 'replace').strip())

    def run(self):
        self.errors = deque(maxlen=6)
        error = ''
        p = None
        sender = reader = None
        try:
            p = connect(self.cfg)
            with self.lock:
                self.process = p
                if self.stopped:
                    return
            reader = threading.Thread(target=self.drain, daemon=True)
            reader.start()
            sender = threading.Thread(target=self.writer, daemon=True)
            sender.start()
            hello, _ = receive(p.stdout)
            if hello['type'] != 'ready':
                raise ValueError('未收到 Linux GPU 就绪消息')
            with self.lock:
                if not self.stopped:
                    self.live_config_supported = bool(hello.get('live_config'))
                    if not self.live_config_supported:
                        self.pending_config.clear()
                    self.worker_ready = True
                    self.lock.notify_all()
                    self.ready.emit(hello['gpu'])
            while True:
                result, _ = receive(p.stdout)
                if result['type'] != 'result':
                    raise ValueError('结果格式错误')
                with self.lock:
                    if self.stopped:
                        continue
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
            with self.lock:
                report = not self.stopped
                self.worker_ready = False
                self.stopped = True
                self.lock.notify_all()
                if self.stop_timer is not None:
                    self.stop_timer.cancel()
            if p is not None:
                if report or sender is None:
                    self.terminate()
                try:
                    p.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()
                for thread in (sender, reader):
                    if thread:
                        thread.join(timeout=2)
                for stream in (p.stdin, p.stdout, p.stderr):
                    try:
                        stream.close()
                    except OSError:
                        pass
            if report:
                self.failed.emit(' · '.join(self.errors.copy()) or error)
