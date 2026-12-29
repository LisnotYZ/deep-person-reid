"""Run with the Windows viewer environment. No GPU or camera required."""
import io
import os
import shlex
import sys
import tempfile
import threading
import time
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np
import yaml
from PySide6.QtGui import QColor, QImage
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

import transport
import viewer
from camera import RateLimit
from canvas import Canvas
from config_loader import DEFAULT, LIVE_DEFAULTS, apply_live_config
from protocol import HEADER, MAX_IMAGE, MAX_JSON, receive, send
from transport import (Frames, Link, connect, encode, load_config,
                       load_tracking_config, save_configs)
from worker import serve

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')


def application():
    return QApplication.instance() or QApplication([])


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
        with self.assertRaises(ValueError):
            receive(io.BytesIO(HEADER.pack(MAX_JSON + 1, 0)))


class ConfigTests(unittest.TestCase):
    def settings(self):
        return yaml.safe_load((transport.HERE / 'config.yaml').read_text(
            encoding='utf-8'))

    def test_save_and_reload_frozen_overrides(self):
        with tempfile.TemporaryDirectory() as tmp:
            app = Path(tmp)
            internal = app / '_internal'
            settings = self.settings()
            tracker_path = internal / settings['tracking_config']
            tracker_path.parent.mkdir(parents=True)
            original_tracker = DEFAULT.read_bytes()
            tracker_path.write_bytes(original_tracker)
            original = yaml.safe_dump(settings)
            (internal / 'config.yaml').write_text(original, encoding='utf-8')
            with patch.multiple('transport', FROZEN=True, APP_DIR=app):
                cfg = load_config()
                self.assertEqual(cfg['tracking_config'], tracker_path)
                tracker = load_tracking_config(cfg)
                cfg.update(host='user@other-host', device='cuda:1', jpeg_quality=83)
                tracker['detection']['confidence'] = .52
                save_configs(cfg, tracker)
                self.assertEqual(load_config(), cfg)
                self.assertEqual(cfg['config_path'], app / 'config.yaml')
                self.assertEqual(cfg['tracking_config'], app / settings['tracking_config'])
                self.assertEqual(load_tracking_config(cfg), tracker)
            self.assertEqual((internal / 'config.yaml').read_text(encoding='utf-8'),
                             original)
            self.assertEqual(tracker_path.read_bytes(), original_tracker)

    def test_source_legacy_paths_and_save(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = self.settings()
            defaults = root / settings.pop('tracking_config')
            defaults.parent.mkdir(parents=True)
            defaults.write_bytes(DEFAULT.read_bytes())
            path = root / 'legacy.yaml'
            path.write_text(yaml.safe_dump(settings), encoding='utf-8')
            with patch.multiple('transport', FROZEN=False, ROOT=root):
                cfg = load_config('legacy.yaml')
                self.assertEqual(cfg['tracking_config'], defaults)
                tracker = load_tracking_config(cfg)
                cfg.update(device='cuda:2', jpeg_quality=25)
                tracker['tracking']['max_targets'] = 8
                save_configs(cfg, tracker)
                self.assertEqual(load_config(path), cfg)
                self.assertEqual(load_tracking_config(cfg), tracker)
                self.assertEqual(set(defaults.parent.iterdir()), {defaults})
                self.assertEqual(set(root.iterdir()), {path, defaults.parents[1]})

    def test_invalid_save_does_not_write(self):
        cfg = load_config()
        tracker = load_tracking_config(cfg)
        tracker['tracking']['max_targets'] = 0
        with patch('transport._save_yaml') as save_yaml:
            with self.assertRaises(ValueError):
                save_configs(cfg, tracker)
        save_yaml.assert_not_called()

    def test_invalid_live_updates_leave_config_unchanged(self):
        cfg = load_tracking_config(load_config())
        for invalid in (
            {'tracking': {'max_targets': True}},
            {'tracking': {'lost_timeout': float('nan')}},
            {'detection': {'confidence': 1.01}},
            {'reid': {'similarity_threshold': '.75'}},
            {'reid': {'input_height': 128}},
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                apply_live_config(cfg, {**invalid, 'detection': {
                    'nms_iou': .55, **invalid.get('detection', {})}})
        self.assertEqual(cfg, load_tracking_config(load_config()))

    def test_config_validation(self):
        settings = self.settings()
        for key, value in (
            ('host', '-V'), ('host', 'user@bad host'), ('host', False),
            ('device', 'cpu'), ('device', 'cuda:-1'), ('device', None),
            ('jpeg_quality', 0), ('jpeg_quality', 101), ('jpeg_quality', True),
            ('project', 'relative'), ('python', ''), ('python', []),
            ('tracking_config', 'missing.yaml'), ('tracking_config', 3),
        ):
            with self.subTest(key=key, value=value), patch(
                    'transport.yaml.safe_load', return_value={**settings, key: value}):
                with self.assertRaises((ValueError, FileNotFoundError)):
                    load_config()

    @patch('transport.subprocess.Popen')
    def test_launch_remote_worker_without_upload(self, popen):
        cfg = dict(load_config(), project='/home/demo/test project')
        self.assertIs(connect(cfg), popen.return_value)
        args = popen.call_args.args[0]
        self.assertEqual(args[0], 'ssh.exe')
        self.assertIn('StrictHostKeyChecking=yes', args)
        self.assertEqual(args[-2], cfg['host'])
        command = args[-1]
        self.assertEqual(shlex.split(command), [
            'cd', cfg['project'], '&&', 'exec', 'env',
            'YOLOv5_AUTOINSTALL=false', cfg['python'], '-B',
            'tools/live_tracking/worker.py', cfg['device']])
        popen.return_value.stdin.write.assert_not_called()


class FrameCodecTests(unittest.TestCase):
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


class WorkerProtocolTests(unittest.TestCase):
    def test_config_updates_in_place_and_stop_ends_session(self):
        image = QImage(37, 29, QImage.Format_RGB32)
        image.fill(QColor('#f06021'))
        jpeg = encode(image, 88)
        source, output = io.BytesIO(), io.BytesIO()
        send(source, dict(type='frame', session=None, seq=1, timestamp=1), jpeg)
        send(source, dict(type='config', tracking={'detection': {'confidence': .72},
                                                   'tracking': {'max_targets': 8}}))
        send(source, dict(type='frame', session=None, seq=2, timestamp=2), jpeg)
        send(source, dict(type='stop'))
        send(source, dict(type='unexpected'))
        source.seek(0)
        stub_models = Mock()
        stub_tracker = Mock(frame=5)
        stub_torch = SimpleNamespace(
            cuda=SimpleNamespace(get_device_name=lambda device: 'Test GPU'),
            inference_mode=nullcontext)
        confidences, limits = [], []

        def detect(frame):
            confidences.append(models.call_args.args[0]['detection']['confidence'])
            self.assertEqual(frame.shape[-1], 3)
            return None

        def step(det, timestamp, extract):
            limits.append(tracker.call_args.args[0]['tracking']['max_targets'])
            return [(np.array([0, 0, 10, 10]), SimpleNamespace(
                id=42, color_index=None, uncertain=False, occluded=False,
                last_sample=5))]

        stub_models.detect.side_effect = detect
        stub_tracker.step.side_effect = step
        import_path = sys.path[:]
        with patch.dict(sys.modules, torch=stub_torch,
                        inference=SimpleNamespace(Models=Mock(return_value=stub_models)),
                        tracker=SimpleNamespace(Tracker=Mock(return_value=stub_tracker))), patch(
                            'cv2.setNumThreads'):
            self.addCleanup(setattr, sys, 'path', import_path)
            models, tracker = sys.modules['inference'].Models, sys.modules['tracker'].Tracker
            serve(source, output, 'cuda:2')
        output.seek(0)
        ready, payload = receive(output)
        self.assertEqual(payload, b'')
        self.assertEqual(ready['type'], 'ready')
        self.assertEqual(ready['gpu'], 'Test GPU')
        self.assertEqual(ready['device'], 'cuda:2')
        self.assertIs(ready['live_config'], True)
        self.assertGreaterEqual(ready['startup_ms'], 0)
        for seq in (1, 2):
            result, _ = receive(output)
            self.assertEqual(result['seq'], seq)
            self.assertIsNone(result['session'])
            self.assertEqual(result['tracks'][0]['id'], 42)
            self.assertIn('detect_ms', result)
        with self.assertRaises(EOFError):
            receive(output)
        tracker.assert_called_once()
        self.assertIs(models.call_args.args[0], tracker.call_args.args[0])
        defaults = load_tracking_config(load_config())
        self.assertEqual(confidences, [defaults['detection']['confidence']] * 2 + [.72])
        self.assertEqual(limits, [defaults['tracking']['max_targets'], 8])
        self.assertEqual(receive(source)[0]['type'], 'unexpected')

    def test_link_negotiates_config_and_sends_stop(self):
        for supported in (True, False):
            with self.subTest(live_config=supported):
                self.check_link(supported)

    def check_link(self, supported):
        link = Link(load_config())
        frame_sent = threading.Event()
        stopped = threading.Event()
        outgoing = []

        def transmit(stream, meta, payload=b''):
            outgoing.append(meta)
            if meta['type'] == 'frame':
                frame_sent.set()
            if meta['type'] == 'stop':
                stopped.set()

        hello = dict(type='ready', gpu='Test GPU')
        if supported:
            hello['live_config'] = True

        def replies():
            yield hello, b''
            stopped.wait(3)
            raise EOFError

        process = Mock(stdin=io.BytesIO(), stdout=io.BytesIO(), stderr=io.BytesIO())
        with patch('transport.connect', return_value=process), patch(
                'transport.receive', side_effect=replies()), patch(
                'transport.send', side_effect=transmit), patch(
                'transport.encode', return_value=b'jpeg') as encode_frame:
            link.update_tracking_config({'detection': {'confidence': .52}})
            link.update_tracking_config({'detection': {'nms_iou': .43}})
            link.update_frame_options(84)
            link.offer('image', 1)
            link.thread.start()
            try:
                self.assertTrue(frame_sent.wait(2))
                self.assertEqual(link.live_config_supported, supported)
            finally:
                link.stop()
                link.thread.join(4)
            self.assertFalse(link.thread.is_alive())
            encode_frame.assert_called_once_with('image', 84)
            process.wait.assert_called_once_with(timeout=2)
            process.terminate.assert_not_called()
        expected = ['config', 'frame', 'stop'] if supported else ['frame', 'stop']
        self.assertEqual([packet['type'] for packet in outgoing], expected)
        if supported:
            self.assertEqual(outgoing[0]['tracking'],
                             {'detection': {'confidence': .52, 'nms_iou': .43}})


class RenderingTests(unittest.TestCase):
    def test_canvas_hud_repaint_does_not_count_as_displayed(self):
        app = application()
        canvas = Canvas()
        canvas.resize(640, 360)
        displayed = []
        canvas.displayed.connect(displayed.append)
        image = QImage(640, 360, QImage.Format_RGB32)
        image.fill(QColor('#909090'))
        metrics = dict(infer=24.6, drv=30, cap=28, show=23.5, tracks=2,
                       max_targets=5, model=19.7, detect=12.2, delay=40, drops=0)
        canvas.present((time.perf_counter(), image, {'tracks': []}))
        canvas.grab()
        self.assertEqual(len(displayed), 1)
        canvas.set_metrics(metrics)
        pixels = canvas.grab().toImage().convertToFormat(QImage.Format_RGB888)
        arr = np.ndarray((360, 640, 3), np.uint8, buffer=pixels.constBits(),
                         strides=(pixels.bytesPerLine(), 3, 1))
        for color in ('#6EE7B7', '#F5A97F', '#7DD3FC', '#FCD34D', '#D8B4FE'):
            rgb = np.array(QColor(color).getRgb()[:3])
            delta = np.abs(arr[12:100, 12:280] - rgb)
            self.assertTrue(np.any(np.max(delta, axis=2) < 32), color)
        canvas.set_metrics(dict(metrics, drops=2))
        canvas.grab()
        self.assertEqual(len(displayed), 1)
        canvas.present((time.perf_counter(), image, {'tracks': []}))
        canvas.grab()
        app.processEvents()
        self.assertEqual(len(displayed), 2)
        canvas.close()

    def test_viewer_offscreen_controls_and_close(self):
        app = application()
        with tempfile.TemporaryDirectory() as tmp, patch(
                'viewer.devices', return_value={}):
            config_path = Path(tmp) / 'viewer.yaml'
            tracker_path = Path(tmp) / 'tracker.yaml'
            tracker_path.write_bytes(DEFAULT.read_bytes())
            cfg = load_config()
            keys = ('host', 'project', 'python', 'device', 'jpeg_quality')
            settings = {key: cfg[key] for key in keys}
            settings.update(tracking_config=str(tracker_path), device='cuda:2',
                            jpeg_quality=30)
            config_path.write_text(yaml.safe_dump(settings), encoding='utf-8')
            window = viewer.Viewer(load_config(config_path))
            window.resize(960, 620)
            window.show()
            app.processEvents()
            try:
                self.assertTrue(window.hud.isChecked())
                self.assertTrue(window.sidebar.isVisible())
                self.assertGreater(window.sidebar.verticalScrollBar().maximum(), 0)
                self.assertEqual(window.format_label.text(), 'JPEG 30')
                self.assertEqual(window.cfg['device'], 'cuda:2')
                self.assertIn('cuda:2', window.option_buttons['device']['cuda:0'].toolTip())
                window.collapse.click()
                self.assertTrue(window.sidebar.isHidden())
                window.collapse.click()
                self.assertTrue(window.sidebar.isVisible())
                camera = window.camera = Mock(delivered=0)
                link = window.link = Mock(live_config_supported=False)
                link.thread.is_alive.return_value = False
                window.worker_options = window.device_options()
                window.online = True
                window.update_effect()
                self.assertEqual(window.effect.text(), '远端未升级')
                confidence = window.threshold_controls['detection', 'confidence']
                confidence.setValue(51)
                confidence.setValue(54)
                link.update_tracking_config.assert_not_called()
                QTest.qWait(160)
                link.update_tracking_config.assert_called_once()
                packet, = link.update_tracking_config.call_args.args
                self.assertEqual(packet['detection']['confidence'], .54)
                window.tab_buttons[1].click()
                self.assertEqual(window.effect.text(), '重启生效')
                window.host_edit.setText('user@next-host')
                self.assertTrue(window.restart_notice.isVisible())
                window.option_buttons['device']['cuda:1'].click()
                window.quality.setValue(82)
                link.update_frame_options.assert_called_with(82)
                self.assertEqual(window.format_label.text(), 'JPEG 82')
                window.host_edit.setText('-invalid')
                window.save_btn.click()
                self.assertIn('SSH 主机名无效', window.save_feedback.text())
                window.restart_btn.click()
                link.stop.assert_not_called()
                window.host_edit.setText('user@next-host')
                with patch('viewer.Link') as factory:
                    window.restart_btn.click()
                    self.assertIs(window.camera, camera)
                    self.assertEqual(factory.call_args.args[0]['device'], 'cuda:1')
                    self.assertEqual(factory.call_args.args[0]['host'], 'user@next-host')
                    factory.return_value.thread.start.assert_called_once()
                    self.assertTrue(window.restart_notice.isHidden())
                link.stop.assert_called_once()
                camera.close.assert_not_called()
                window.defaults_btn.click()
                self.assertEqual(window.cfg['device'], 'cuda:0')
                self.assertEqual(window.cfg['jpeg_quality'], 90)
                self.assertEqual(window.cfg['host'], 'user@next-host')
                for key in ('project', 'python'):
                    self.assertEqual(window.cfg[key], settings[key])
                self.assertEqual(confidence.value(), 35)
                self.assertTrue(window.restart_notice.isVisible())
                window.tab_buttons[0].click()
                self.assertEqual(window.effect.text(), '实时生效')
                window.save_btn.click()
                self.assertEqual(window.save_btn.text(), '已保存')
                saved = load_config(config_path)
                self.assertEqual(saved, window.cfg)
                self.assertEqual(load_tracking_config(saved), window.tracking)
            finally:
                window.close()
            self.assertFalse(window.isVisible())
            camera.close.assert_called_once()


if __name__ == '__main__':
    unittest.main()
