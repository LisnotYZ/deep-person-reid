"""Run from the repository with python tools/video_tracking/main.py."""
import argparse
import tempfile
from fractions import Fraction
from pathlib import Path

import av
import cv2
import torch
import yaml

from inference import Models
from tracker import Tracker

DEFAULT = Path(__file__).with_name('config.yaml')
COLORS = [(40, 220, 40), (255, 140, 50), (50, 70, 255), (230, 60, 230),
          (240, 220, 30)]


def read_config(path):
    cfg = yaml.safe_load(path.read_text(encoding='utf-8'))
    # Keep custom configs created before timeout recovery usable.
    cfg['tracking'].setdefault('uncertain_timeout', 2.0)
    cfg['tracking'].setdefault('rebuild_confirm_frames', 5)
    cfg['reid'].setdefault('rebuild_similarity', 0.80)
    timeout = cfg['tracking']['uncertain_timeout']
    if type(timeout) not in (int, float) or not 0 <= timeout < float('inf'):
        raise ValueError('tracking.uncertain_timeout must be finite and >= 0')
    for section, keys in {
        'detection': ['input_size'],
        'tracking': ['max_targets', 'confirm_frames', 'rebuild_confirm_frames'],
        'reid': ['input_width', 'input_height', 'extract_interval', 'feature_dim']
    }.items():
        for key in keys:
            value = cfg[section][key]
            if type(value) is not int or value <= 0:
                raise ValueError(f'{section}.{key} must be a positive integer')
    for section, keys in {
        'detection': ['confidence', 'nms_iou'],
        'tracking': ['match_iou'],
        'reid': ['similarity_threshold', 'recovery_threshold',
                 'similarity_margin', 'ema_alpha', 'occlusion_threshold',
                 'rebuild_similarity']
    }.items():
        for key in keys:
            if not 0 <= cfg[section][key] <= 1:
                raise ValueError(f'{section}.{key} must be in [0, 1]')
    if cfg['tracking']['lost_timeout'] < 0:
        raise ValueError('Negative lost_timeout')
    if cfg['detection']['input_size'] % 32:
        raise ValueError('YOLO input_size must be a multiple of 32')
    return cfg


def annotate(image, results):
    used = set()
    for _, t in results:
        if t.color_index is None or t.color_index in used:
            t.color_index = next(i for i in range(len(results)) if i not in used)
        used.add(t.color_index)
    for box, t in results:
        x, y, r, b = box.round().astype(int)
        color = (0, 255, 255) if t.uncertain else COLORS[t.color_index % len(COLORS)]
        label = 'ID?' if t.uncertain else f'ID {t.id}'
        cv2.rectangle(image, (x, y), (r, b), color, 2)
        origin = (x, max(20, y - 5))
        for ink, width in [((0, 0, 0), 4), (color, 2)]:
            cv2.putText(image, label, origin, cv2.FONT_HERSHEY_SIMPLEX,
                        .65, ink, width, cv2.LINE_AA)


def transcode(src, output, process):
    stream = src.streams.video[0]
    rate = stream.average_rate or stream.guessed_rate or Fraction(25)
    base = Fraction(1, 90000)
    start = last = None
    count = 0
    with av.open(str(output), 'w', format='mp4') as dst:
        video = dst.add_stream('libx264', rate=rate)
        video.pix_fmt = 'yuv420p'
        video.codec_context.time_base = base
        for frame in src.decode(stream):
            if frame.is_corrupt:
                raise ValueError(f'Corrupt frame {count}')
            now = 0 if last is None else last + 1 / rate
            if frame.pts is not None:
                timestamp = frame.pts * frame.time_base
                if start is None:
                    start = timestamp - now
                if last is None or timestamp - start > last:
                    now = timestamp - start
            last = now
            image = frame.to_ndarray(format='bgr24')
            # PyAV reports counterclockwise display rotation in degrees.
            # Bake it into pixels before inference and write untagged frames.
            if not count:
                rotation = frame.rotation % 360
                if rotation not in (0, 90, 180, 270):
                    raise ValueError(f'Unsupported display rotation: {rotation}')
            if rotation:
                image = cv2.rotate(image, {
                    90: cv2.ROTATE_90_COUNTERCLOCKWISE,
                    180: cv2.ROTATE_180,
                    270: cv2.ROTATE_90_CLOCKWISE,
                }[rotation])
            height, width = image.shape[:2]
            if not count:
                video.width = width + width % 2
                video.height = height + height % 2
            process(image, float(now))
            if height % 2 or width % 2:
                image = cv2.copyMakeBorder(image, 0, height % 2, 0,
                                           width % 2, cv2.BORDER_CONSTANT)
            out = av.VideoFrame.from_ndarray(image, format='bgr24')
            out.pts, out.time_base = round(now / base), base
            for packet in video.encode(out):
                dst.mux(packet)
            count += 1
        if not count:
            raise ValueError('No decodable video frames')
        for packet in video.encode():
            dst.mux(packet)
    return count


@torch.inference_mode()
def run(args):
    if not args.input.is_file():
        raise FileNotFoundError(args.input)
    if args.output.suffix.lower() != '.mp4':
        raise ValueError('Output must end in .mp4')
    if args.output.exists() and args.output.samefile(args.input):
        raise ValueError('Input and output must differ')
    cfg = read_config(args.config)
    tracker = Tracker(cfg)
    with av.open(str(args.input)) as src:
        if not src.streams.video:
            raise ValueError('Input contains no video stream')
        models = Models(cfg, args.device)

        def process(image, now):
            detections = models.detect(image)
            tracks = tracker.step(detections, now,
                                  lambda boxes: models.extract(image, boxes))
            annotate(image, tracks)

        args.output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
            path = Path(temp) / 'video.mp4'
            count = transcode(src, path, process)
            path.replace(args.output)
    print(f'{args.output}: {count} frames, OSNet {models.batches} batches, '
          f'{models.crops} crops ({models.device})')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--config', type=Path, default=DEFAULT)
    try:
        run(parser.parse_args())
    except (OSError, ValueError, RuntimeError, ImportError, KeyError, TypeError,
            yaml.YAMLError, av.error.FFmpegError, cv2.error) as exc:
        parser.exit(1, f'video_tracking: {exc}\n')
