"""Run with the Windows viewer environment. No GPU or camera required."""
import io
import unittest
from unittest.mock import patch
import shlex

import cv2
import numpy as np
from PySide6.QtGui import QColor, QImage

from camera import RateLimit
from protocol import HEADER, MAX_IMAGE, receive, send
from transport import Frames, connect, encode, load_config


class ProtocolTests(unittest.TestCase):
    def test_binary_roundtrip_and_adjacent_messages(self):
        pipe = io.BytesIO()
        image = bytes(range(256)) * 2000
        send(pipe, dict(seq=5), image)
        send(pipe, dict(type='stop'))
        pipe.seek(0)
        self.assertEqual(receive(pipe), ({'seq': 5}, image))
        self.assertEqual(receive(pipe), ({'type': 'stop'}, b''))
        with self.assertRaises(EOFError):
            receive(pipe)

    def test_invalid_length_and_partial_data(self):
        for raw in (b'abc', HEADER.pack(2, 1) + b'{}'):
            with self.assertRaises(EOFError):
                receive(io.BytesIO(raw))
        with self.assertRaises(ValueError):
            receive(io.BytesIO(HEADER.pack(2, MAX_IMAGE + 1)))

    @patch('transport.subprocess.Popen')
    def test_launch_remote_worker_without_upload(self, popen):
        cfg = dict(load_config(), project='/home/demo/test project')
        self.assertIs(connect(cfg), popen.return_value)
        command = popen.call_args.args[0][-1]
        self.assertEqual(shlex.split(command), [
            'cd', cfg['project'], '&&', 'exec', 'env',
            'YOLOv5_AUTOINSTALL=false', cfg['python'], '-B',
            'tools/live_tracking/worker.py', cfg['device']])
        popen.return_value.stdin.write.assert_not_called()

    def test_config_validation(self):
        for key, invalid in [('jpeg_quality', 0), ('host', '-V'),
                             ('device', 'cpu'), ('python', '')]:
            cfg = {**load_config(), key: invalid}
            with patch('transport.yaml.safe_load', return_value=cfg):
                with self.assertRaises(ValueError):
                    load_config()

    def test_odd_width_color_and_padding(self):
        image = QImage(37, 29, QImage.Format_RGB32)
        image.fill(QColor('#f06021'))
        data = np.frombuffer(encode(image, 90), np.uint8)
        decoded = cv2.imdecode(data, cv2.IMREAD_COLOR)
        self.assertEqual(decoded.shape, (29, 37, 3))
        np.testing.assert_allclose(decoded[-1, -1], [33, 96, 240], atol=3)


class PipelineTests(unittest.TestCase):
    def test_latest_only_and_out_of_order(self):
        frames = Frames()
        frames.offer('a', 1)
        first, _ = frames.take()
        frames.offer('b', 2)
        second, _ = frames.take()
        for i in range(3, 11):
            frames.offer(str(i), i)
        self.assertFalse(frames.available())
        self.assertEqual(frames.dropped, 7)
        self.assertEqual(frames.match(second), (2, 'b', second))
        self.assertTrue(frames.available())
        self.assertEqual(frames.take()[1], '10')
        self.assertEqual(frames.match(first), (1, 'a', first))
        with self.assertRaises(KeyError):
            frames.match(first)

    def test_reset_discards_pending_results_and_unsent_image(self):
        frames = Frames()
        frames.offer('a', 1)
        old, _ = frames.take()
        frames.offer('b', 2)
        frames.reset()
        self.assertFalse(frames.available())
        frames.offer('c', 3)
        new, _ = frames.take()
        self.assertIsNone(frames.match(old))
        self.assertEqual(frames.match(new), (3, 'c', new))
        self.assertNotEqual(old['session'], new['session'])

    def test_mismatched_session(self):
        frames = Frames()
        frames.offer('x', 1)
        result, _ = frames.take()
        with self.assertRaises(ValueError):
            frames.match(dict(result, session=999))

    def test_rate_limit_jitter_and_resume(self):
        for fps in (15, 30, 60):
            limit = RateLimit(30)
            times = [i / fps + .002 * (i % 3) for i in range(10 * fps)]
            self.assertEqual(sum(map(limit.accept, times)), min(30, fps) * 10)
            self.assertTrue(limit.accept(12))
            self.assertFalse(limit.accept(12.001))


if __name__ == '__main__':
    unittest.main()
