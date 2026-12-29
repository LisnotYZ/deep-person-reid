"""Local worker process with bounded asynchronous frame delivery."""
import os
import subprocess
import sys
import tempfile
import threading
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
ROOT = HERE.parents[1]
if not FROZEN:
    sys.path.insert(0, str(HERE.parent / 'video_tracking'))
from config_loader import LIVE_DEFAULTS, read_config, validate_config


def _resolve_path(value, roots, field, *, directory=False):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'{field} 必须指定有效路径')
    path = Path(value).expanduser()
    candidates = [path] if path.is_absolute() else [root / path for root in roots]
    exists = Path.is_dir if directory else Path.is_file
    for candidate in candidates:
        if exists(candidate):
            return candidate.resolve()
    if directory:
        if candidates[0].exists():
            raise ValueError(f'{field} 必须为目录：{candidates[0]}')
        return candidates[0].resolve()
    searched = '、'.join(str(candidate) for candidate in candidates)
    raise FileNotFoundError(f'找不到 {field} 文件：{searched}')


def load_config(path=None):
    roots = (APP_DIR, APP_DIR / '_internal') if FROZEN else (ROOT,)
    if path is None:
        path = 'config.yaml' if FROZEN else HERE / 'config.yaml'
    config_path = _resolve_path(
        str(path), roots, '配置')
    cfg = yaml.safe_load(config_path.read_text(encoding='utf-8'))
    if not isinstance(cfg, dict):
        raise ValueError('配置文件必须包含键值映射')
    for key, default in (('device', 'CPU'), ('reid_device', None)):
        value = cfg.get(key, default)
        if value is None and key == 'reid_device':
            cfg.pop(key, None)
            continue
        if (not isinstance(value, str)
                or value.upper() not in ('CPU', 'GPU', 'AUTO')):
            raise ValueError(f'{key} 必须为 CPU、GPU 或 AUTO')
        cfg[key] = value.upper()
    frame_format = cfg.get('frame_format', 'raw')
    if (not isinstance(frame_format, str)
            or frame_format.lower() not in ('raw', 'jpeg')):
        raise ValueError('frame_format 必须为 raw 或 jpeg')
    cfg['frame_format'] = frame_format.lower()
    quality = cfg.get('jpeg_quality', 90)
    if type(quality) is not int or not 1 <= quality <= 100:
        raise ValueError('jpeg_quality 必须为 1 到 100 的整数')
    cfg['jpeg_quality'] = quality
    for key in ('tracking_config', 'detector', 'reid'):
        cfg[key] = _resolve_path(cfg.get(key), roots, key)
    cache_dir = cfg.get('cache_dir')
    if cache_dir is None or (isinstance(cache_dir, str)
                             and cache_dir.strip().lower() in ('', 'auto')):
        local = os.environ.get('LOCALAPPDATA') or Path.home() / 'AppData' / 'Local'
        cfg['cache_dir'] = Path(local).resolve() / 'ReIDViewer' / 'ov_cache'
    else:
        cfg['cache_dir'] = _resolve_path(cache_dir, roots, 'cache_dir',
                                         directory=True)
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
    tracking_cfg = validate_config({
        key: value.copy() if isinstance(value, dict) else value
        for key, value in tracking_cfg.items()
    })
    original = cfg['config_path']
    data = yaml.safe_load(original.read_text(encoding='utf-8'))
    for key in ('device', 'reid_device', 'frame_format', 'jpeg_quality'):
        if key in cfg:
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
    command = ([sys.executable, '--worker'] if FROZEN else
               [sys.executable, '-B', '-u', str(HERE / 'worker.py')])
    for key in ('tracking_config', 'detector', 'reid', 'device', 'reid_device',
                'cache_dir'):
        if cfg.get(key) is not None:
            command.extend(('--' + key.replace('_', '-'), str(cfg[key])))
    # Native inference diagnostics also stay outside the installation folder.
    cwd = Path(cfg['cache_dir'])
    cwd.mkdir(parents=True, exist_ok=True)
    return subprocess.Popen(
        command, cwd=cwd,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))


def encode(image, cfg):
    bgr = image.convertToFormat(QImage.Format_BGR888)
    pixels = np.ndarray((bgr.height(), bgr.width(), 3), dtype=np.uint8,
                        buffer=bgr.constBits(), strides=(bgr.bytesPerLine(), 3, 1))
    if cfg['frame_format'] == 'raw':
        meta = dict(format='raw', width=bgr.width(), height=bgr.height())
        return meta, pixels.tobytes()
    ok, buf = cv2.imencode('.jpg', pixels,
                           [cv2.IMWRITE_JPEG_QUALITY, cfg['jpeg_quality']])
    if not ok:
        raise ValueError('JPEG 编码失败')
    return dict(format='jpeg'), memoryview(buf)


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
    device_changed = Signal(str)
    failed = Signal(str)
    received = Signal()

    def __init__(self, config):
        super().__init__()
        self.cfg = dict(config)
        self.frames = Frames()
        self.lock = threading.Condition()
        self.pending_config = {}
        self.pending_selection = None
        self.frame_options = {key: config[key]
                              for key in ('frame_format', 'jpeg_quality')}
        self.stopped = False
        self.worker_ready = False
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

    def update_tracking_config(self, tracking_cfg, *, reset=False):
        with self.lock:
            for section, values in tracking_cfg.items():
                self.pending_config.setdefault(section, {}).update(values)
            if reset:
                self._reset_frames()
            self.lock.notify_all()

    def select_target(self, x, y):
        with self.lock:
            if self.worker_ready and not self.stopped:
                self.pending_selection = dict(type='select_target', x=x, y=y,
                                              session=self.frames.session)
                self.lock.notify_all()

    def update_frame_options(self, frame_format, jpeg_quality):
        with self.lock:
            self.frame_options = dict(frame_format=frame_format,
                                      jpeg_quality=jpeg_quality)

    def reset(self):
        with self.lock:
            self._reset_frames()

    def _reset_frames(self):
        self.frames.reset()
        self.output = self.pending_selection = None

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
        process = self.process
        if process is not None and process.poll() is None:
            process.terminate()

    def writer(self):
        try:
            while True:
                with self.lock:
                    self.lock.wait_for(
                        lambda: self.stopped
                        or (self.worker_ready and (self.pending_config
                            or self.pending_selection or self.frames.available())))
                    image = None
                    if self.stopped:
                        meta = dict(type='stop')
                    elif self.pending_config:
                        meta = dict(type='config', tracking=self.pending_config)
                        self.pending_config = {}
                    elif self.pending_selection:
                        meta, self.pending_selection = self.pending_selection, None
                    else:
                        meta, image = self.frames.take()
                        options = self.frame_options
                if image is not None:
                    image_meta, payload = encode(image, options)
                    send(self.process.stdin, {**meta, **image_meta}, payload)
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

    @staticmethod
    def device_text(meta):
        return (f'{meta["device_label"]} · {meta["device_name"]}'
                f' · ReID {meta["reid_device"]}')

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
                raise ValueError('未收到本地推理就绪消息')
            with self.lock:
                if not self.stopped:
                    self.worker_ready = True
                    self.lock.notify_all()
                    self.ready.emit(self.device_text(hello))
            while True:
                result, _ = receive(p.stdout)
                if result['type'] != 'result':
                    raise ValueError('结果格式错误')
                with self.lock:
                    if self.stopped:
                        continue
                    if 'device_label' in result:
                        self.device_changed.emit(self.device_text(result))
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
                self.failed.emit(' · '.join(self.errors) or error)
