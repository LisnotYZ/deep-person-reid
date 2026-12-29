"""Run with the Windows viewer environment. No GPU or camera required."""
import io
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import yaml
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QColor, QImage, QPainter
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

import transport
import viewer
from camera import RateLimit
from canvas import Canvas
from config_loader import (LIVE_DEFAULTS, OC_SORT_DEFAULTS, apply_live_config,
                           validate_config)
from protocol import HEADER, MAX_IMAGE, MAX_JSON, receive, send
from transport import (Frames, Link, connect, encode, load_config,
                       load_tracking_config, save_configs)
from worker import decode_frame, serve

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
    def test_save_and_reload_frozen_overrides(self):
        with tempfile.TemporaryDirectory() as tmp:
            app = Path(tmp)
            internal = app / '_internal'
            internal.mkdir()
            source = load_config()
            tracker = load_tracking_config(source)
            original = source['tracking_config'].read_bytes()
            (internal / 'tracker.yaml').write_bytes(original)
            settings = dict(tracking_config=str(internal / 'tracker.yaml'),
                            detector=str(source['detector']),
                            reid=str(source['reid']), cache_dir='auto')
            (internal / 'config.yaml').write_text(yaml.safe_dump(settings),
                                                  encoding='utf-8')
            with patch.multiple('transport', FROZEN=True, APP_DIR=app):
                cfg = load_config()
                cfg.update(device='GPU', reid_device='CPU', frame_format='jpeg',
                           jpeg_quality=83)
                tracker['detection']['confidence'] = .52
                tracker['tracking']['max_targets'] = 8
                tracker['tracking'].update(algorithm='oc_sort', ocsort_box_mode='body')
                save_configs(cfg, tracker)
                restored = load_config()
                self.assertEqual(restored, cfg)
                self.assertEqual(restored['tracking_config'], app / 'tracker.yaml')
                self.assertEqual(load_tracking_config(restored), tracker)
                self.assertEqual((internal / 'tracker.yaml').read_bytes(), original)
                self.assertEqual({path.name for path in app.iterdir()},
                                 {'config.yaml', 'tracker.yaml', '_internal'})

    def test_invalid_live_updates_leave_config_unchanged(self):
        cfg = load_tracking_config(load_config())
        for invalid in (
            {'tracking': {'max_targets': True}},
            {'tracking': {'lost_timeout': float('nan')}},
            {'tracking': {'algorithm': 'oc-sort'}},
            {'tracking': {'ocsort_box_mode': ['body']}},
            {'detection': {'confidence': 1.01}},
            {'reid': {'similarity_threshold': '.75'}},
            {'reid': {'input_height': 128}},
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                apply_live_config(cfg, {**invalid, 'detection': {
                    'nms_iou': .55, **invalid.get('detection', {})}})
        self.assertEqual(cfg, load_tracking_config(load_config()))

    def test_oc_sort_config_legacy_defaults_and_validation(self):
        cfg = load_tracking_config(load_config())
        cfg['tracking'].pop('algorithm')
        cfg['tracking'].pop('ocsort_box_mode')
        cfg.pop('oc_sort')
        validate_config(cfg)
        self.assertEqual(cfg['tracking']['algorithm'], 'reid')
        self.assertEqual(cfg['tracking']['ocsort_box_mode'], 'head')
        self.assertEqual(cfg['oc_sort'], OC_SORT_DEFAULTS)
        for overrides in (None, {'head_class': True}, {'min_hits': 1.5},
                          {'lost_refound_hits': -1}, {'max_refound_age': 81},
                          {'low_thresh': .6}, {'inertia': float('inf')},
                          {'appearance_thresh': float('nan')}):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                validate_config(dict(cfg, oc_sort=overrides))

    def test_config_validation(self):
        raw = yaml.safe_load((transport.HERE / 'config.yaml').read_text(
            encoding='utf-8'))
        for key, invalid in [('jpeg_quality', 0), ('jpeg_quality', True),
                             ('device', 'cuda:0'), ('reid_device', 'bad'),
                             ('frame_format', 'png'), ('cache_dir', 17),
                             ('detector', '')]:
            with self.subTest(key=key, invalid=invalid):
                with patch('transport.yaml.safe_load',
                           return_value={**raw, key: invalid}):
                    with self.assertRaisesRegex(ValueError, key):
                        load_config()
        invalid = {**raw, 'reid': 'missing.onnx'}
        with patch('transport.yaml.safe_load', return_value=invalid):
            with self.assertRaisesRegex(FileNotFoundError, '找不到 reid'):
                load_config()

    def test_source_paths_and_cache_default(self):
        with tempfile.TemporaryDirectory(dir=transport.ROOT) as tmp:
            path = Path(tmp) / 'custom.yaml'
            config = yaml.safe_load((transport.HERE / 'config.yaml').read_text(
                encoding='utf-8'))
            config['cache_dir'] = ''
            path.write_text(yaml.safe_dump(config), encoding='utf-8')
            with patch.dict('os.environ', {'LOCALAPPDATA': tmp}):
                cfg = load_config(path.relative_to(transport.ROOT))
                self.assertEqual(cfg['device'], 'CPU')
                self.assertEqual(cfg['detector'],
                                 transport.ROOT / 'model/best.onnx')
                cache = Path(tmp) / 'ReIDViewer' / 'ov_cache'
                self.assertEqual(cfg['cache_dir'], cache)
                self.assertFalse(cache.exists())

    def test_frozen_app_overrides_internal_files(self):
        with tempfile.TemporaryDirectory(dir=transport.ROOT) as tmp:
            app = Path(tmp)
            internal = app / '_internal'
            internal.mkdir()
            paths = dict(tracking_config='tracker.yaml', detector='det.onnx',
                         reid='reid.onnx')
            for name in paths.values():
                (internal / name).touch()
            (app / paths['detector']).touch()
            (internal / 'config.yaml').write_text(yaml.safe_dump(dict(
                **paths, device='aUtO', frame_format='JPEG',
                cache_dir='custom/cache')), encoding='utf-8')
            with patch.multiple('transport', FROZEN=True, APP_DIR=app):
                cfg = load_config()
                self.assertEqual(cfg['detector'], app / 'det.onnx')
                self.assertEqual(cfg['reid'], internal / 'reid.onnx')
                self.assertEqual(cfg['tracking_config'], internal / 'tracker.yaml')
                self.assertEqual(cfg['cache_dir'], app / 'custom/cache')
                self.assertEqual(cfg['frame_format'], 'jpeg')
                self.assertEqual(cfg['device'], 'AUTO')
                self.assertNotIn('reid_device', cfg)
                (app / 'config.yaml').write_text(yaml.safe_dump(dict(
                    **paths, device='gPu', reid_device='cPu')), encoding='utf-8')
                self.assertEqual(load_config()['device'], 'GPU')

    @patch('transport.subprocess.Popen')
    def test_launch_source_and_frozen_worker(self, popen):
        with tempfile.TemporaryDirectory(dir=transport.ROOT) as tmp:
            cfg = dict(load_config(), cache_dir=Path(tmp) / 'cache')
            expected = [
                '--tracking-config', str(cfg['tracking_config']),
                '--detector', str(cfg['detector']), '--reid', str(cfg['reid']),
                '--device', 'CPU', '--reid-device', 'CPU',
                '--cache-dir', str(cfg['cache_dir'])]
            for frozen, prefix in (
                (False, ['-B', '-u', str(transport.HERE / 'worker.py')]),
                (True, ['--worker']),
            ):
                with self.subTest(frozen=frozen), patch('transport.FROZEN', frozen):
                    self.assertIs(connect(cfg), popen.return_value)
                    self.assertEqual(popen.call_args.args[0],
                                     [sys.executable, *prefix, *expected])
                    options = popen.call_args.kwargs
                    self.assertEqual(options['creationflags'],
                                     getattr(subprocess, 'CREATE_NO_WINDOW', 0))
                    self.assertEqual(options['cwd'], cfg['cache_dir'])
                    self.assertEqual(options['stdin'], subprocess.PIPE)
                    popen.return_value.stdin.write.assert_not_called()

    def test_viewer_worker_switch_skips_qapplication(self):
        with (patch.object(sys, 'argv', ['viewer', '--worker', '--device', 'CPU']),
              patch('worker.run_cli', return_value=17) as run_cli,
              patch('viewer.QApplication') as app):
            self.assertEqual(viewer.main(), 17)
        run_cli.assert_called_once_with(['--device', 'CPU'])
        app.assert_not_called()


class FrameCodecTests(unittest.TestCase):
    def test_odd_width_raw_roundtrip_without_padding(self):
        image = QImage(37, 29, QImage.Format_RGB32)
        image.fill(QColor('#f06021'))
        image.setPixelColor(0, 1, QColor('#102030'))
        meta, payload = encode(image, dict(frame_format='raw'))
        self.assertEqual(meta, dict(format='raw', width=37, height=29))
        self.assertEqual(len(payload), 37 * 29 * 3)
        decoded = decode_frame(meta, payload)
        self.assertTrue(np.shares_memory(decoded, np.frombuffer(payload, np.uint8)))
        np.testing.assert_array_equal(decoded[1, 0], [48, 32, 16])
        np.testing.assert_array_equal(decoded[-1, -1], [33, 96, 240])

    def test_invalid_raw_metadata(self):
        meta = dict(format='raw', width=1, height=1)
        for invalid in (dict(width=True), dict(height=-1), dict(width='1'),
                        dict(height=2)):
            with self.assertRaisesRegex(ValueError, 'BGR'):
                decode_frame({**meta, **invalid}, b'\x01\x02\x03')
        with self.assertRaisesRegex(ValueError, 'BGR'):
            decode_frame(meta, b'\x01\x02')

    def test_odd_width_jpeg_roundtrip(self):
        image = QImage(37, 29, QImage.Format_RGB32)
        image.fill(QColor('#f06021'))
        meta, payload = encode(image, dict(frame_format='jpeg', jpeg_quality=90))
        self.assertEqual(meta, dict(format='jpeg'))
        decoded = decode_frame(meta, payload)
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


class LocalWorkerTests(unittest.TestCase):
    def test_hot_switch_and_click_share_one_model_process(self):
        cfg = load_config()
        source, output = io.BytesIO(), io.BytesIO()
        args = SimpleNamespace(**{key: cfg[key] for key in
                                  ('tracking_config', 'detector', 'reid', 'cache_dir')},
                               device='CPU', reid_device='CPU')
        heads = np.array([[12, 10, 22, 20, .95], [145, 10, 155, 20, .95]],
                         dtype=np.float32)
        bodies = np.array([[8, 9, 29, 65, .95], [140, 9, 160, 65, .95]],
                          dtype=np.float32)

        def config(**tracking):
            send(source, dict(type='config', tracking={'tracking': tracking}))

        def frame(seq):
            send(source, dict(type='frame', format='raw', width=240, height=120,
                              session=0, seq=seq, timestamp=seq / 15),
                 bytes(240 * 120 * 3))

        frame(1)
        config(algorithm='oc_sort')
        frame(2)
        frame(3)
        config(ocsort_box_mode='body')
        frame(4)
        send(source, dict(type='select_target', session=1, x=17, y=62))
        frame(5)
        send(source, dict(type='select_target', session=0, x=17, y=62))
        frame(6)
        config(ocsort_box_mode='head')
        frame(7)
        send(source, dict(type='config', tracking={
            'detection': {'confidence': .50, 'nms_iou': .55},
            'reid': {'recovery_threshold': .80}}))
        frame(8)
        config(algorithm='reid')
        send(source, dict(type='select_target', session=0, x=150, y=62))
        frame(9)
        config(algorithm='oc_sort')
        frame(10)
        send(source, dict(type='stop'))
        source.seek(0)

        with patch('inference_ov.OpenVINOModels') as factory:
            models = factory.return_value
            models.device = models.reid_device = models.device_label = 'CPU'
            models.device_name = 'CPU test'
            models.detect.return_value = bodies
            models.detect_dual.return_value = heads, bodies
            feature = np.eye(1, 512, dtype=np.float32)
            models.extract.side_effect = lambda frame, boxes: np.repeat(
                feature, len(boxes), axis=0)
            serve(source, output, args)
            factory.assert_called_once()
            self.assertEqual(models.detect_dual.call_args.args[1], .40)
            self.assertEqual(models.detect_dual.call_args.kwargs['nms_iou'], .55)
            self.assertEqual(models.detect.call_count, 3)

        output.seek(0)
        self.assertEqual(receive(output)[0]['type'], 'ready')
        results = {seq: receive(output)[0] for seq in range(1, 11)}
        for seq in (1, 9):
            self.assertEqual(results[seq]['algorithm'], 'reid')
            self.assertTrue(results[seq]['tracks'])
            self.assertTrue(all(not t['primary'] for t in results[seq]['tracks']))
        self.assertEqual(results[2]['algorithm'], 'oc_sort')
        self.assertEqual(len(results[2]['tracks']), 2)
        old_primary = results[3]['tracks'][0]
        self.assertTrue(old_primary['primary'])
        self.assertEqual(old_primary['box'], heads[1, :4].tolist())
        self.assertEqual(results[4]['box_mode'], 'body')
        self.assertEqual(results[4]['tracks'][0]['id'], old_primary['id'])
        self.assertEqual(results[4]['tracks'][0]['box'], [142, 10, 158, 65])
        self.assertEqual(results[5]['tracks'][0]['id'], old_primary['id'])
        for seq in (6, 7, 8):
            self.assertTrue(results[seq]['tracks'][0]['primary'])
            self.assertNotEqual(results[seq]['tracks'][0]['id'], old_primary['id'])
        self.assertEqual(results[7]['tracks'][0]['box'], heads[0, :4].tolist())
        self.assertEqual(results[10]['algorithm'], 'oc_sort')
        self.assertFalse(any(t['primary'] for t in results[10]['tracks']))

    def test_raw_session_reset_and_graceful_stop(self):
        app = application()
        with tempfile.TemporaryDirectory(dir=transport.ROOT) as tmp:
            cfg = dict(load_config(), cache_dir=Path(tmp) / 'cold cache')
            link = Link(cfg)
            ready, failures = [], []

            def on_ready(text):
                ready.append((text, time.perf_counter()))

            link.ready.connect(on_ready)
            link.failed.connect(failures.append)

            def wait_for(predicate, timeout):
                deadline = time.perf_counter() + timeout
                while time.perf_counter() < deadline:
                    app.processEvents()
                    self.assertFalse(failures, ' · '.join(failures))
                    result = predicate()
                    if result:
                        return result
                    time.sleep(.002)
                self.fail('等待本地子进程超时')

            image = QImage(641, 360, QImage.Format_BGR888)
            image.fill(QColor('#727272'))
            people = QImage(str(transport.ROOT / 'docs/figures/ranking_results.jpg'))
            self.assertFalse(people.isNull())
            painter = QPainter(image)
            painter.drawImage(251, 55, people.copy(648, 5, 118, 246))
            painter.end()
            link.update_tracking_config({'detection': {'confidence': .35}})
            start = time.perf_counter()
            link.thread.start()
            try:
                label, started = wait_for(lambda: ready, 30)[0]
                self.assertIn('CPU', label)
                self.assertTrue(any(cfg['cache_dir'].iterdir()))

                def frame(expected_session):
                    sent = time.perf_counter()
                    link.offer(image, sent)
                    timestamp, _, result = wait_for(link.pop, 5)
                    self.assertEqual(timestamp, sent)
                    self.assertEqual(result['session'], expected_session)
                    self.assertGreater(result['model_ms'], 0)
                    self.assertGreater(result['detect_ms'], 0)
                    self.assertIsInstance(result['tracks'], list)
                    return 1000 * (time.perf_counter() - sent), result

                first_ms, first = frame(0)
                self.assertEqual(len(first['tracks']), 1)
                link.update_tracking_config({'detection': {'confidence': .99}})
                self.assertEqual(frame(0)[1]['tracks'], [])
                link.update_tracking_config({'detection': {'confidence': .35}})
                link.update_frame_options('jpeg', 85)
                recovered = frame(0)[1]['tracks']
                self.assertEqual([track['id'] for track in recovered],
                                 [track['id'] for track in first['tracks']])
                link.update_tracking_config({'tracking': {'algorithm': 'oc_sort'}})
                oc_head = frame(0)[1]
                self.assertEqual(oc_head['algorithm'], 'oc_sort')
                head, = oc_head['tracks']
                link.select_target(300, 120)
                link.update_tracking_config({'tracking': {'ocsort_box_mode': 'body'}})
                oc_body = frame(0)[1]
                self.assertEqual(oc_body['box_mode'], 'body')
                body, = oc_body['tracks']
                self.assertEqual(body['id'], head['id'])
                self.assertTrue(body['primary'] and body['sampled'])
                self.assertGreater(body['box'][3], head['box'][3] + 50)
                link.update_tracking_config({'tracking': {'algorithm': 'reid'}})
                self.assertEqual(frame(0)[1]['algorithm'], 'reid')
                link.update_frame_options('raw', 90)
                link.reset()
                samples = [frame(1) for _ in range(5)]
                self.assertGreater(samples[0][1]['seq'], first['seq'])
                latency = sum(ms for ms, _ in samples) / len(samples)
                model = sum(r['model_ms'] for _, r in samples) / len(samples)
                print(f'Local worker cold ready {(started - start) * 1000:.2f} ms, '
                      f'first raw round trip {first_ms:.2f} ms, '
                      f'next five {latency:.2f} ms/frame (model {model:.2f} ms)',
                      flush=True)
            finally:
                link.stop()
                link.thread.join(timeout=5)
            self.assertFalse(link.thread.is_alive())
            self.assertEqual(link.process.returncode, 0)


class RenderingTests(unittest.TestCase):
    def test_oc_sort_canvas_highlight_and_click_inside_image(self):
        app = application()
        canvas = Canvas()
        canvas.resize(320, 260)
        image = QImage(160, 90, QImage.Format_RGB32)
        image.fill(QColor('#181715'))
        tracks = [dict(box=[35, 20, 55, 50], id=1, primary=True, color=0,
                       uncertain=False, occluded=False, sampled=True),
                  dict(box=[90, 25, 110, 55], id=2, primary=False, color=1,
                       uncertain=False, occluded=False, sampled=False)]
        result = dict(tracks=tracks, algorithm='oc_sort', box_mode='head')
        canvas.present((time.perf_counter(), image, result))
        clicked = []
        canvas.target_clicked.connect(lambda x, y: clicked.append((x, y)))
        canvas.show()
        app.processEvents()
        try:
            rendered = canvas.grab().toImage()
            self.assertEqual(rendered.pixelColor(70, 110).name(), '#ffd27a')
            self.assertEqual(rendered.pixelColor(180, 118).name(), '#60a5fa')
            QTest.mouseClick(canvas, Qt.LeftButton, pos=QPoint(80, 80))
            QTest.mouseClick(canvas, Qt.LeftButton, pos=QPoint(80, 20))
            QTest.mouseClick(canvas, Qt.RightButton, pos=QPoint(80, 80))
            self.assertEqual(clicked, [(40., 20.)])
            canvas.present((time.perf_counter(), image, dict(result, algorithm='reid')))
            QTest.mouseClick(canvas, Qt.LeftButton, pos=QPoint(80, 80))
            self.assertEqual(clicked, [(40., 20.)])
        finally:
            canvas.close()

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
        with patch('viewer.devices', return_value={}):
            window = viewer.Viewer(load_config())
            window.resize(960, 620)
            window.show()
            app.processEvents()
            try:
                self.assertTrue(window.hud.isChecked())
                self.assertTrue(window.sidebar.isVisible())
                self.assertGreater(window.sidebar.verticalScrollBar().maximum(), 0)
                window.collapse.click()
                self.assertTrue(window.sidebar.isHidden())
                window.collapse.click()
                self.assertTrue(window.sidebar.isVisible())
                camera = window.camera = Mock(delivered=0)
                link = window.link = Mock()
                link.thread.is_alive.return_value = False
                window.worker_options = ('CPU', 'CPU')
                confidence = window.threshold_controls['detection', 'confidence']
                confidence.setValue(51)
                confidence.setValue(54)
                self.assertEqual(window.tracking['detection']['confidence'], .54)
                link.update_tracking_config.assert_not_called()
                QTest.qWait(160)
                link.update_tracking_config.assert_called_once()
                packet, = link.update_tracking_config.call_args.args
                self.assertEqual(packet['detection']['confidence'], .54)
                self.assertTrue(window.box_mode_row.isHidden())
                window.algorithm_buttons['oc_sort'].click()
                self.assertFalse(window.box_mode_row.isHidden())
                self.assertTrue(window.box_mode_buttons['head'].isChecked())
                self.assertFalse(window.threshold_controls['reid', 'extract_interval'].isEnabled())
                self.assertFalse(window.threshold_controls['reid', 'similarity_threshold'].isEnabled())
                self.assertIn('0.54', confidence.toolTip())
                self.assertIn('0.44', confidence.toolTip())
                self.assertIn('0.50', confidence.toolTip())
                self.assertTrue(link.update_tracking_config.call_args.kwargs['reset'])
                window.box_mode_buttons['body'].click()
                self.assertEqual(window.tracking['tracking']['ocsort_box_mode'], 'body')
                self.assertFalse(link.update_tracking_config.call_args.kwargs['reset'])
                window.canvas.target_clicked.emit(12., 30.)
                link.select_target.assert_called_once_with(12., 30.)
                window.algorithm_buttons['reid'].click()
                self.assertTrue(window.box_mode_row.isHidden())
                self.assertTrue(window.threshold_controls['reid', 'extract_interval'].isEnabled())
                self.assertTrue(window.threshold_controls['reid', 'similarity_threshold'].isEnabled())
                self.assertEqual(confidence.toolTip(), '')
                window.tab_buttons[1].click()
                self.assertEqual(window.pages.currentIndex(), 1)
                window.option_buttons['device']['GPU'].click()
                self.assertTrue(window.restart_notice.isVisible())
                window.option_buttons['frame_format']['jpeg'].click()
                window.quality.setValue(82)
                link.update_frame_options.assert_called_with('jpeg', 82)
                with patch('viewer.Link') as factory:
                    window.restart_btn.click()
                    self.assertIs(window.camera, camera)
                    self.assertEqual(factory.call_args.args[0]['device'], 'GPU')
                    factory.return_value.thread.start.assert_called_once()
                    self.assertTrue(window.restart_notice.isHidden())
                window.defaults_btn.click()
                self.assertEqual(window.cfg['device'], 'CPU')
                self.assertEqual(window.cfg['frame_format'], 'raw')
                self.assertEqual(window.tracking['detection'], {
                    **load_tracking_config(load_config())['detection'],
                    **LIVE_DEFAULTS['detection']})
                self.assertEqual(confidence.value(), 35)
                self.assertTrue(window.algorithm_buttons['reid'].isChecked())
                self.assertTrue(window.box_mode_buttons['head'].isChecked())
                self.assertTrue(window.restart_notice.isVisible())
                window.tab_buttons[0].click()
                self.assertEqual(window.pages.currentIndex(), 0)
            finally:
                window.close()
            self.assertFalse(window.isVisible())
            camera.close.assert_called_once()


if __name__ == '__main__':
    unittest.main()
