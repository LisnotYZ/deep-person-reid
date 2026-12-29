"""Linux SSH entry point. Load the algorithm from the adjacent checkout."""
import os
import sys
import time
from pathlib import Path

from protocol import receive, send


def serve(source, output, device):
    started = time.perf_counter()
    import cv2
    import numpy as np
    import torch

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'video_tracking'))
    import inference
    from config_loader import DEFAULT, apply_live_config, read_config
    from tracker import Tracker

    config = read_config(DEFAULT)
    models = inference.Models(config, device)
    cv2.setNumThreads(3)
    with torch.inference_mode():
        warm = np.zeros((360, 640, 3), dtype=np.uint8)
        models.detect(warm)
        models.extract(warm, np.array([[0, 0, 128, 256]]))
        send(output, dict(type='ready', gpu=torch.cuda.get_device_name(device),
                          device=device, live_config=True,
                          startup_ms=1000 * (time.perf_counter() - started)))
        session = object()
        while True:
            meta, jpeg = receive(source)
            if meta['type'] == 'stop':
                return
            if meta['type'] == 'config':
                apply_live_config(config, meta.get('tracking'))
                continue
            if meta['type'] != 'frame':
                raise ValueError('Unknown request')
            if session != meta['session']:
                tracker = Tracker(config)
                session = meta['session']
            frame = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                raise ValueError('Invalid JPEG')
            start = time.perf_counter()
            det = models.detect(frame)
            detected = time.perf_counter()
            result = tracker.step(det, meta['timestamp'],
                                  lambda boxes: models.extract(frame, boxes))
            end = time.perf_counter()
            used = set()
            tracks = []
            for box, t in result:
                if t.color_index is None or t.color_index in used:
                    t.color_index = next(i for i in range(len(result))
                                         if i not in used)
                used.add(t.color_index)
                tracks.append(dict(box=box.tolist(), id=t.id,
                                   color=t.color_index,
                                   uncertain=bool(t.uncertain),
                                   occluded=bool(t.occluded),
                                   sampled=t.last_sample == tracker.frame))
            send(output, dict(type='result', session=session, seq=meta['seq'],
                              tracks=tracks, model_ms=1000 * (end - start),
                              detect_ms=1000 * (detected - start)))


if __name__ == '__main__':
    # Keep native library output off the binary protocol stream.
    sys.stderr.reconfigure(encoding='utf-8', errors='backslashreplace',
                           line_buffering=True)
    stdout = sys.stdout.fileno()
    sys.stdout.flush()
    with os.fdopen(os.dup(stdout), 'wb') as output:
        os.dup2(sys.stderr.fileno(), stdout)
        try:
            serve(sys.stdin.buffer, output, sys.argv[1])
        except (EOFError, BrokenPipeError):
            pass
