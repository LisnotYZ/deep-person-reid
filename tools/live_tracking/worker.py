"""Runs on Linux inside a temporary directory, with project root as cwd."""
import sys
import time
from pathlib import Path

from protocol import receive, send


def serve(output, device):
    import cv2
    import numpy as np
    import torch

    import inference
    from main import read_config, DEFAULT
    from tracker import Tracker

    # Sources come from the client. Resolve weights and libraries on host.
    inference.ROOT = Path.cwd()
    config = read_config(DEFAULT)
    models = inference.Models(config, device)
    cv2.setNumThreads(3)
    with torch.inference_mode():
        warm = np.zeros((360, 640, 3), dtype=np.uint8)
        models.detect(warm)
        models.extract(warm, np.array([[0, 0, 128, 256]]))
        send(output, dict(type='ready', gpu=torch.cuda.get_device_name(device)))
        session = None
        while True:
            meta, jpeg = receive(sys.stdin.buffer)
            if meta['type'] == 'stop':
                return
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
