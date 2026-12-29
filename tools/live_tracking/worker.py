"""Local OpenVINO worker using binary messages over standard streams."""
import argparse
import ctypes
import os
import sys
import time
from pathlib import Path

from protocol import receive, send


def device_info(models):
    return dict(device_label=models.device_label, device_name=models.device_name,
                reid_device=models.reid_device)


def decode_frame(meta, payload):
    import cv2
    import numpy as np

    pixels = np.frombuffer(payload, np.uint8)
    frame_format = meta.get('format')
    if frame_format == 'raw':
        width, height = meta.get('width'), meta.get('height')
        if (type(width) is not int or type(height) is not int
                or width <= 0 or height <= 0
                or len(payload) != width * height * 3):
            raise ValueError('原始 BGR 帧尺寸与数据长度不匹配')
        return pixels.reshape(height, width, 3)
    if frame_format == 'jpeg' and pixels.size:
        frame = cv2.imdecode(pixels, cv2.IMREAD_COLOR)
        if frame is not None:
            return frame
    raise ValueError('无效的推理帧格式或 JPEG 数据')


def serve(source, output, args):
    import cv2
    import numpy as np

    if not getattr(sys, 'frozen', False):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]
                               / 'video_tracking'))
    from config_loader import apply_live_config, read_config
    from inference_ov import OpenVINOModels
    from oc_sort_tracker import OCSortTracker
    from tracker import Tracker

    start = time.perf_counter()
    config = read_config(args.tracking_config)
    config = {
        **config,
        'detection': {**config['detection'], 'onnx_weights': args.detector},
        'reid': {**config['reid'], 'onnx_weights': args.reid},
    }
    models = OpenVINOModels(config, args.device, reid_device=args.reid_device,
                           cache_dir=args.cache_dir)
    cv2.setNumThreads(3)
    warm = np.zeros((360, 640, 3), dtype=np.uint8)
    models.detect(warm)
    models.extract(warm, [[0, 0, 128, 256]])
    info = device_info(models)
    send(output, dict(type='ready', **info,
                      startup_ms=1000 * (time.perf_counter() - start)))
    auto = 'AUTO' in (args.device, args.reid_device)
    session = object()
    tracker = None

    def make_tracker():
        if config['tracking']['algorithm'] == 'oc_sort':
            return OCSortTracker(config, live=True)
        return Tracker(config)

    while True:
        meta, payload = receive(source)
        if meta['type'] == 'stop':
            return
        if meta['type'] == 'config':
            algorithm = config['tracking']['algorithm']
            apply_live_config(config, meta.get('tracking'))
            if tracker is not None:
                if algorithm != config['tracking']['algorithm']:
                    tracker = make_tracker()
                elif algorithm == 'oc_sort':
                    tracker.apply_config(config)
            continue
        if meta['type'] == 'select_target':
            if (isinstance(tracker, OCSortTracker)
                    and meta.get('session', session) == session):
                tracker.change_track_by_position(meta['x'], meta['y'])
            continue
        if meta['type'] != 'frame':
            raise ValueError('未知的推理请求')
        if session != meta['session']:
            tracker = make_tracker()
            session = meta['session']
        frame = decode_frame(meta, payload)
        algorithm = config['tracking']['algorithm']
        box_mode = config['tracking']['ocsort_box_mode']

        def extract(boxes):
            return models.extract(frame, boxes)

        start = time.perf_counter()
        if algorithm == 'oc_sort':
            heads, persons = models.detect_dual(
                frame, tracker.head_confidence, nms_iou=config['detection']['nms_iou'])
            detected = time.perf_counter()
            result = tracker.step(heads, persons, frame.shape, extract)
            end = time.perf_counter()
            tracks = [dict(t, box=t['box'].tolist(), color=t['color_index'])
                      for t in result]
        else:
            det = models.detect(frame)
            detected = time.perf_counter()
            result = tracker.step(det, meta['timestamp'], extract)
            end = time.perf_counter()
            tracks = reid_tracks(result, tracker.frame)
        response = dict(type='result', session=session, seq=meta['seq'],
                        algorithm=algorithm, box_mode=box_mode, tracks=tracks,
                        model_ms=1000 * (end - start),
                        detect_ms=1000 * (detected - start))
        if auto:
            updated = device_info(models)
            if updated != info:
                response.update(updated)
                info = updated
        send(output, response)


def reid_tracks(result, frame):
    used = set()
    tracks = []
    for box, t in result:
        if t.color_index is None or t.color_index in used:
            t.color_index = next(i for i in range(len(result)) if i not in used)
        used.add(t.color_index)
        tracks.append(dict(box=box.tolist(), id=t.id, color=t.color_index,
                           primary=False, uncertain=bool(t.uncertain),
                           occluded=bool(t.occluded),
                           sampled=t.last_sample == frame))
    return tracks


def _windows_streams():
    """Recover inherited pipes when a windowed executable has no sys streams."""
    import msvcrt
    from ctypes import wintypes

    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.GetStdHandle.argtypes = (wintypes.DWORD,)
    kernel.GetStdHandle.restype = wintypes.HANDLE
    kernel.SetStdHandle.argtypes = (wintypes.DWORD, wintypes.HANDLE)
    kernel.SetStdHandle.restype = wintypes.BOOL

    def open_pipe(fd, number, direction):
        try:
            if msvcrt.get_osfhandle(fd) >= 0:
                return os.fdopen(fd, direction, encoding='utf-8', closefd=False)
        except OSError:
            pass
        handle = kernel.GetStdHandle(number)
        if handle in (None, ctypes.c_void_p(-1).value):
            raise OSError('推理子进程缺少标准管道')
        flags = os.O_BINARY | (os.O_RDONLY if direction == 'r' else os.O_WRONLY)
        fd = msvcrt.open_osfhandle(handle, flags)
        return os.fdopen(fd, direction, encoding='utf-8')

    if sys.stderr is None:
        sys.stderr = open_pipe(2, -12, 'w')
    if sys.stdin is None:
        sys.stdin = open_pipe(0, -10, 'r')
    if sys.stdout is None:
        sys.stdout = open_pipe(1, -11, 'w')
    return kernel, msvcrt


def run_cli(argv):
    """Run the worker in its own process and return the process exit code."""
    if os.name == 'nt':
        kernel, msvcrt = _windows_streams()
    sys.stderr.reconfigure(encoding='utf-8', errors='backslashreplace',
                           line_buffering=True)
    # Keep the original stdout pipe for packets and send library logs to stderr.
    stdout = sys.stdout
    output, sys.stdout = os.fdopen(os.dup(stdout.fileno()), 'wb'), sys.stderr
    with output:
        os.dup2(sys.stderr.fileno(), stdout.fileno())
        if os.name == 'nt':
            stderr_handle = msvcrt.get_osfhandle(sys.stderr.fileno())
            if not kernel.SetStdHandle(-11, stderr_handle):
                raise ctypes.WinError(ctypes.get_last_error())
        parser = argparse.ArgumentParser(description=__doc__)
        for flag in ('tracking-config', 'detector', 'reid'):
            parser.add_argument('--' + flag, type=Path, required=True)
        parser.add_argument('--cache-dir', type=Path)
        parser.add_argument('--device', type=str.upper, default='CPU',
                            choices=('CPU', 'GPU', 'AUTO'))
        parser.add_argument('--reid-device', type=str.upper,
                            choices=('CPU', 'GPU', 'AUTO'))
        args = parser.parse_args(argv)
        for key in ('tracking_config', 'detector', 'reid'):
            setattr(args, key, getattr(args, key).resolve())
        try:
            serve(sys.stdin.buffer, output, args)
        except (EOFError, BrokenPipeError):
            pass
    return 0


if __name__ == '__main__':
    sys.exit(run_cli(sys.argv[1:]))
