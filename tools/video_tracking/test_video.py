"""Small synthetic codec round trips. No weights or GPU required."""
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import av
import numpy as np

from main import DEFAULT, read_config, run, transcode


class VideoTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_rebuild_config_validation(self):
        path = self.root / 'config.yaml'
        for key, bad in [('uncertain_timeout', '-1'),
                         ('rebuild_confirm_frames', '0'),
                         ('rebuild_similarity', '1.1')]:
            with self.subTest(key=key):
                lines = DEFAULT.read_text().splitlines()
                path.write_text('\n'.join(
                    f'  {key}: {bad}' if line.strip().startswith(key + ':')
                    else line for line in lines
                ))
                with self.assertRaisesRegex(ValueError, key):
                    read_config(path)

    def test_round_trips(self):
        for ext, codec in [('mp4', 'libx264'), ('avi', 'mjpeg'),
                           ('mov', 'mpeg4'), ('mkv', 'libx265'),
                           ('webm', 'libvpx-vp9')]:
            with self.subTest(codec=codec):
                path = self.root / f'input.{ext}'
                dest = self.root / 'out.mp4'
                with av.open(str(path), 'w') as dst:
                    stream = dst.add_stream(codec, rate=10)
                    stream.width, stream.height = 96, 64
                    if codec == 'mjpeg':
                        stream.pix_fmt = 'yuvj420p'
                    if codec == 'libx265':
                        stream.options = {'x265-params': 'log-level=error:pools=1'}
                    for i in range(4):
                        image = np.full((64, 96, 3), i * 40, dtype=np.uint8)
                        frame = av.VideoFrame.from_ndarray(image, format='bgr24')
                        frame.pts = i
                        for packet in stream.encode(frame):
                            dst.mux(packet)
                    for packet in stream.encode():
                        dst.mux(packet)
                times = []
                with av.open(str(path)) as src:
                    transcode(src, dest, lambda im, t: times.append(t))
                np.testing.assert_allclose(times, [0, .1, .2, .3], atol=.001)
                with av.open(str(dest)) as out:
                    self.assertEqual(len(out.streams.audio), 0)
                    self.assertEqual(out.streams.video[0].codec_context.name,
                                     'h264')
                    self.assertEqual(len(list(out.decode(video=0))), 4)

    def test_display_rotation_before_inference(self):
        pixels = np.zeros((33, 65, 3), dtype=np.uint8)
        pixels[:16, :24] = 255
        stream = SimpleNamespace(average_rate=10)
        for angle in (0, 90, 180, -90, 270):
            with self.subTest(angle=angle):
                frame = SimpleNamespace(
                    is_corrupt=False, pts=None, rotation=angle,
                    to_ndarray=lambda format: pixels.copy()
                )
                src = SimpleNamespace(
                    streams=SimpleNamespace(video=[stream]),
                    decode=lambda stream: [frame]
                )
                dest = self.root / 'rotated.mp4'
                expected = np.rot90(pixels, angle // 90)
                seen = []
                transcode(src, dest, lambda im, t: seen.append(im.copy()))
                np.testing.assert_array_equal(seen[0], expected)
                with av.open(str(dest)) as out:
                    decoded = next(out.decode(video=0))
                    self.assertEqual(decoded.rotation, 0)
                    h, w = expected.shape[:2]
                    self.assertEqual((decoded.height, decoded.width),
                                     (h + 1, w + 1))
                    actual = decoded.to_ndarray(format='bgr24')[:h, :w]
                    np.testing.assert_array_equal(actual > 128, expected > 128)

    def test_invalid_input_preserves_output(self):
        args = Namespace(input=self.root / 'missing.mp4',
                         output=self.root / 'out.mp4', config=DEFAULT)
        args.output.write_bytes(b'existing')
        with self.assertRaises(FileNotFoundError):
            run(args)
        args.input.write_bytes(b'invalid')
        with self.assertRaises(av.error.InvalidDataError):
            run(args)
        self.assertEqual(args.output.read_bytes(), b'existing')
        args.output = args.input
        with self.assertRaises(ValueError):
            run(args)
        args.output = self.root / 'out.avi'
        with self.assertRaises(ValueError):
            run(args)


if __name__ == '__main__':
    unittest.main()
