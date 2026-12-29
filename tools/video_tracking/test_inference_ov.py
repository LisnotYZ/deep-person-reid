"""Preprocessing, device selection and real ONNX model integration."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import yaml

from config_loader import DEFAULT, read_config
from inference_ov import (
    OpenVINOModels,
    letterbox,
    non_max_suppression,
    prepare_crops,
    scale_boxes,
)
from tracker import Tracker

ROOT = Path(__file__).resolve().parents[2]


class ConfigTests(unittest.TestCase):
    def test_legacy_defaults_and_validation(self):
        config = read_config(DEFAULT)
        config['tracking'].pop('uncertain_timeout')
        config['tracking'].pop('rebuild_confirm_frames')
        config['reid'].pop('rebuild_similarity')
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'config.yaml'
            path.write_text(yaml.safe_dump(config), encoding='utf-8')
            restored = read_config(path)
            self.assertEqual(restored['tracking']['uncertain_timeout'], 2.0)
            self.assertEqual(restored['tracking']['rebuild_confirm_frames'], 5)
            self.assertEqual(restored['reid']['rebuild_similarity'], .80)
            config['detection']['input_size'] = 641
            path.write_text(yaml.safe_dump(config), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'multiple of 32'):
                read_config(path)


class PreprocessingTests(unittest.TestCase):
    def test_letterbox_scaleup_and_asymmetric_padding(self):
        frame = np.full((3, 5, 3), (3, 23, 135), dtype=np.uint8)
        image, ratio, pad = letterbox(frame, 7)
        self.assertEqual(image.shape, (7, 7, 3))
        self.assertEqual(ratio, (1.4, 1.4))
        self.assertEqual(pad, (0., 1.5))
        np.testing.assert_array_equal(image[0], np.full((7, 3), 114))
        np.testing.assert_array_equal(image[1:5, 0],
                                      np.tile([3, 23, 135], (4, 1)))
        np.testing.assert_array_equal(image[5:], np.full((2, 7, 3), 114))

    def test_scale_boxes_round_trip_and_clip(self):
        frame = np.zeros((3, 5, 3), np.uint8)
        image, ratio, pad = letterbox(frame, 7)
        original = np.array([[.5, .25, 4.5, 2.75], [-1, -2, 6, 4]],
                            dtype=np.float32)
        encoded = original * ratio[0] + np.array(pad * 2, dtype=np.float32)
        result = scale_boxes(image.shape, encoded, frame.shape, (ratio, pad))
        expected = [[.5, .25, 4.5, 2.75], [0, 0, 5, 3]]
        np.testing.assert_allclose(result, expected, atol=1e-6)

    def test_nms_uses_best_class_strict_confidence_and_iou(self):
        pred = np.array([[
            [10, 10, 8, 8, 1., .1, .9],
            [11, 10, 8, 8, 1., .1, .8],
            [40, 40, 8, 8, 1., .95, .8],
            [60, 60, 8, 8, 1., .1, .5],
            [80, 80, 8, 8, .6, .1, .9],
        ]], dtype=np.float32)
        actual = non_max_suppression(pred, .5, .45, 1)
        np.testing.assert_allclose(actual, [[6, 6, 14, 14, .9],
                                            [76, 76, 84, 84, .54]])
        self.assertEqual(len(non_max_suppression(pred, .5, .8, 1)), 3)
        for empty in (pred[:, :0], pred):
            result = non_max_suppression(empty, .99, .45, 1)
            self.assertEqual(result.shape, (0, 5))
            self.assertEqual(result.dtype, np.float32)

    def test_crop_floor_ceil_clamps_and_matches_rgb_normalization(self):
        frame = np.array([[[0, 10, 255], [20, 30, 40]],
                          [[50, 60, 70], [255, 80, 0]]], dtype=np.uint8)
        boxes = [[-1e30, -1e30, .75, .75], [.9, .9, 1.1, 1.1],
                 [1e30, 1e30, 1e30, 1e30], [-5, -5, -1, -1]]
        crops = prepare_crops(frame, boxes, (2, 2))
        expected_rgb = np.stack([np.tile(frame[0, 0], (2, 2, 1)), frame,
                                 np.tile(frame[-1, -1], (2, 2, 1)),
                                 np.tile(frame[0, 0], (2, 2, 1))])[..., ::-1]
        mean, std = [.485, .456, .406], [.229, .224, .225]
        expected = (expected_rgb / 255 - mean) / std
        np.testing.assert_allclose(crops, expected.transpose(0, 3, 1, 2),
                                   atol=3e-7)
        self.assertTrue(crops.flags.c_contiguous)
        self.assertEqual(crops.dtype, np.float32)


class DeviceTests(unittest.TestCase):
    def test_gpu_compile_failure_falls_back_and_reports_cpu(self):
        with patch('inference_ov.ov.Core') as core_factory:
            core = core_factory.return_value
            cpu = Mock()
            cpu.get_property.return_value = ['CPU']
            core.get_property.return_value = 'Test CPU'
            core.compile_model.side_effect = [RuntimeError('GPU failure'),
                                              cpu, cpu]
            with self.assertLogs('inference_ov', level='WARNING'):
                models = OpenVINOModels(read_config(DEFAULT), device='GPU')
            devices = [call.args[1] for call in core.compile_model.call_args_list]
            self.assertEqual(devices, ['GPU', 'CPU', 'CPU'])
            self.assertEqual(models.device_label, 'CPU')
            self.assertEqual(models.device_name, 'Test CPU')

    def test_auto_default_and_explicit_reid_device(self):
        cfg = read_config(DEFAULT)
        with patch.object(OpenVINOModels, '_compile') as compile_model:
            OpenVINOModels(cfg, device='AUTO')
            OpenVINOModels(cfg, device='GPU', reid_device='GPU')
        devices = [args[2] for args, _ in compile_model.call_args_list]
        self.assertEqual(devices, ['AUTO', 'CPU', 'GPU', 'GPU'])

    def test_explicit_reid_device_failure_is_reported(self):
        with patch('inference_ov.ov.Core') as core_factory:
            core = core_factory.return_value
            gpu_failure = RuntimeError('GPU failure')
            core.compile_model.side_effect = [Mock(), gpu_failure]
            with self.assertRaisesRegex(RuntimeError, 'GPU failure'):
                OpenVINOModels(read_config(DEFAULT), reid_device='GPU')
            self.assertEqual(core.compile_model.call_count, 2)


class IntegrationTests(unittest.TestCase):
    def test_cpu_models_tracker_and_disk_cache(self):
        config = read_config(DEFAULT)
        # Exercise the full inference path on a generated image.
        config['detection']['confidence'] = 0.
        config['tracking']['max_targets'] = 2
        frame = np.random.default_rng(12).integers(
            0, 256, (320, 480, 3), dtype=np.uint8)
        with tempfile.TemporaryDirectory(dir=ROOT) as temp:
            cache_dir = Path(temp) / 'models'
            models = OpenVINOModels(config, device='CPU', cache_dir=cache_dir)
            self.assertEqual(models.device_label, 'CPU')
            self.assertTrue(models.device_name)
            self.assertEqual(models.reid_device, 'CPU')
            detections = models.detect(frame)
            self.assertGreaterEqual(len(detections), 2)
            self.assertEqual(detections.shape[1], 5)
            self.assertEqual(detections.dtype, np.float32)
            self.assertTrue(np.isfinite(detections).all())
            self.assertEqual(models.extract(frame, []).shape, (0, 512))

            tracker = Tracker(config)

            def extract(boxes):
                embeddings = models.extract(frame, boxes)
                self.assertEqual(embeddings.shape, (len(boxes), 512))
                self.assertEqual(embeddings.dtype, np.float32)
                self.assertTrue(np.isfinite(embeddings).all())
                return embeddings

            tracks = tracker.step(detections[:2], 0., extract)
            self.assertEqual(len({track.id for _, track in tracks}), 2)
            self.assertEqual((models.batches, models.crops), (1, 2))
            self.assertTrue(any(cache_dir.iterdir()))
            cached = OpenVINOModels(config, device='CPU', cache_dir=cache_dir)
            try:
                self.assertTrue(cached.yolo.get_property('LOADED_FROM_CACHE'))
                self.assertTrue(cached.osnet.get_property('LOADED_FROM_CACHE'))
                np.testing.assert_allclose(cached.detect(frame), detections)
            finally:
                # Windows keeps mapped cache files open until model release.
                del cached


if __name__ == '__main__':
    unittest.main()
