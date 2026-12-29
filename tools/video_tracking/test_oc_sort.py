"""CV22 OC-SORT filter, association, recovery and dual detector tests."""

import unittest
from unittest.mock import Mock, patch

import numpy as np

from config_loader import DEFAULT, apply_live_config, read_config
from inference_ov import OpenVINOModels
from oc_sort_tracker import (KalmanFilter, OCSortTracker, associate,
                             convert_bbox_to_z, convert_x_to_bbox,
                             cosine_distance, speed_direction)


EMPTY = np.empty((0, 5), dtype=np.float32)
SHAPE = (160, 240, 3)


def detections(*rows):
    return np.array(rows, dtype=np.float32).reshape(-1, 5)


class KalmanTests(unittest.TestCase):
    def test_prediction_and_joseph_update(self):
        kf = KalmanFilter()
        np.testing.assert_array_equal(kf.P.diagonal(), [10] * 4 + [10000] * 3)
        np.testing.assert_array_equal(kf.Q.diagonal(), [1] * 4 + [10, 10, 100])
        np.testing.assert_array_equal(kf.R.diagonal(), [1, 1, 10, 10])
        kf.x[:] = [20, 40, 200, 2, 2, -4, 10]
        kf.predict()
        np.testing.assert_allclose(kf.x, [22, 36, 210, 2, 2, -4, 10])
        before = kf.P.copy()
        kf.update([25, 40, 230, 2.2])
        self.assertEqual(kf.x.shape, (7,))
        self.assertAlmostEqual(kf.x[0], 22 + 3 * 10011 / 10012, places=5)
        residual = np.eye(7, dtype=np.float32) - kf.K @ kf.H
        np.testing.assert_allclose(kf.P, residual @ before @ residual.T
                                   + kf.K @ kf.R @ kf.K.T, atol=1e-5)

    def test_oru_restores_snapshot_and_replays_past_observations(self):
        kf = KalmanFilter()
        for z in ([10, 10, 16, 1], None, [14, 12, 36, 1], None):
            kf.predict()
            kf.update(z)
        frozen_x = kf.x.copy()
        kf.predict()
        kf.update(None)
        self.assertFalse(kf.observed)
        np.testing.assert_array_equal(frozen_x, kf._saved['x'])
        kf.predict()
        new_obs = np.array([19, 16, 49, 1], dtype=np.float32)
        with patch.object(kf, '_correct', wraps=kf._correct) as correct:
            kf.update(new_obs)
        np.testing.assert_allclose([call.args[0] for call in correct.call_args_list],
                                   [[12, 11, 25, 1], [14, 12, 36, 1], new_obs])
        self.assertTrue(kf.observed)
        self.assertEqual(kf.index, 5)
        self.assertGreater(np.linalg.eigvalsh(kf.P).min(), 0)

    def test_box_direction_and_distance(self):
        box = np.array([5, 4, 25, 24], dtype=np.float32)
        np.testing.assert_allclose(convert_x_to_bbox(convert_bbox_to_z(box)), box,
                                   atol=2e-6)
        for z in ([0, 0, 0, 1], [0, np.nan, 1, 1], [0, 0, 1, -1]):
            np.testing.assert_array_equal(convert_x_to_bbox(np.array(z)), [0] * 4)
        np.testing.assert_allclose(speed_direction(box, box + [20, 21, 20, 21], 20),
                                   [1, 0], atol=1e-6)
        self.assertAlmostEqual(cosine_distance(np.array([1., 0.]),
                                                np.array([2., 0.])), 1 - 2 / 2.00001)


class AssociationTests(unittest.TestCase):
    def test_ocm_resolves_ambiguous_iou_and_unavailable_tracks(self):
        det = detections((12, 20, 52, 60, .9), (28, 20, 68, 60, .9))
        pred = detections((20, 20, 60, 60, 0), (20, 20, 60, 60, 0),
                          (0, 0, 0, 0, 0))
        obs = detections((30, 20, 50, 40, 1), (30, 20, 50, 40, 1),
                         (30, 20, 50, 40, 1))
        velocity = np.array([[0, 1], [0, -1], [0, 1]], dtype=np.float32)
        self.assertEqual(associate(det, pred, velocity, obs, .05, 3, 0),
                         ([(0, 1), (1, 0)], [], [2]))

    def test_low_score_and_last_observation_stages(self):
        tracker = OCSortTracker(read_config(DEFAULT))
        extract = Mock()
        high = detections((85, 35, 105, 55, .90))
        low = detections((85, 35, 105, 55, .40), (40, 40, 60, 60, .49),
                         (1, 2, 0, 4, 1), (0, 0, 10, np.nan, 1))
        first, = tracker.step(high, EMPTY, SHAPE, extract)
        track, = tracker._trackers
        self.assertEqual(first['id'], 1)
        second, = tracker.step(low, EMPTY, SHAPE, extract)
        self.assertEqual(second['id'], first['id'])
        self.assertEqual(track.hits, 1)
        np.testing.assert_array_equal(track.last_observation, low[0])

        track.kf.x[0] += 100  # Force overlap only with the last observation.
        third, = tracker.step(high, EMPTY, SHAPE, extract)
        self.assertEqual(third['id'], first['id'])
        self.assertEqual(track.hits, 2)
        tracker.step(EMPTY, EMPTY, SHAPE, extract)
        fourth, = tracker.step(high, EMPTY, SHAPE, extract)
        self.assertNotEqual(fourth['id'], first['id'])
        self.assertEqual(track.time_since_update, 2)
        extract.assert_not_called()


class TargetTests(unittest.TestCase):
    def setUp(self):
        self.cfg = read_config(DEFAULT)
        self.tracker = OCSortTracker(self.cfg)
        self.head = detections((100, 35, 120, 55, .95))
        self.body = detections((80, 30, 142, 125, .9))
        self.extract = Mock(return_value=[[1., 0.]])

    def step(self, heads, persons):
        return self.tracker.step(heads, persons, SHAPE, self.extract)

    def test_head_body_nearby_head_cache_and_probe(self):
        self.step(self.head, self.body)
        t = self.tracker
        head, = self.head
        np.testing.assert_array_equal(t.get_person_bbox(head, self.body, self.head),
                                      [94, 35, 126, 125])
        bodies = detections((80, 30, 142, 153, .9), (75, 25, 150, 157, .7))
        heads = np.concatenate((self.head, detections((145, 35, 165, 55, .9))))
        np.testing.assert_array_equal(t.get_person_bbox(head, bodies, heads),
                                      [94, 35, 126, 125])
        np.testing.assert_array_equal(t.get_person_bbox(head, bodies, heads, probe=True),
                                      [94, 35, 126, 153])
        np.testing.assert_array_equal(t._feature_box(head, bodies, self.head),
                                      [94, 35, 126, 153])
        self.assertEqual(t._pre_body_low_edge, 125)
        heads[1, :4] = [120, 35, 140, 55]
        self.assertIsNone(t.get_person_bbox(head, bodies, heads, probe=True))
        self.assertEqual(t._pre_body_low_edge, 125)

    def test_primary_samples_every_frame_and_pauses_ema_when_occluded(self):
        self.step(self.head, self.body)
        primary, = self.step(self.head, self.body)
        self.assertTrue(primary['primary'] and primary['sampled'])
        track, = self.tracker._trackers
        self.assertEqual(self.extract.call_count, 1)
        self.extract.return_value = [[0., 2.]]
        self.step(self.head, self.body)
        self.assertEqual(self.extract.call_count, 2)
        blended = np.array([.9, .1])
        np.testing.assert_allclose(track.smooth_feat, blended / np.linalg.norm(blended),
                                   atol=2e-6)
        saved = track.smooth_feat.copy()
        heads = np.concatenate((self.head, detections((109, 35, 129, 55, .45))))
        primary, = self.step(heads, self.body)
        self.assertTrue(primary['occluded'] and primary['sampled'])
        self.assertEqual(self.extract.call_count, 3)
        np.testing.assert_array_equal(track.smooth_feat, saved)
        primary, = self.step(self.head, EMPTY)
        self.assertFalse(primary['sampled'])
        self.assertEqual(self.extract.call_count, 3)

    def test_refind_lost_id_using_osnet_and_keep_cache(self):
        self.cfg['tracking']['ocsort_box_mode'] = 'body'
        self.tracker.apply_config(self.cfg)
        for _ in range(6):
            primary, = self.step(self.head, self.body)
        target_id = primary['id']
        self.step(EMPTY, EMPTY)
        self.step(EMPTY, EMPTY)
        other_head = detections((170, 40, 190, 60, .95))
        other_body = detections((159, 33, 211, 142, .95))
        self.assertEqual(self.step(other_head, other_body), [])
        self.assertEqual(self.tracker._track_id, target_id)
        self.assertEqual(self.tracker._pre_body_low_edge, 125)

        self.extract.return_value = [[0., 1.]]
        self.assertEqual(self.step(other_head, other_body), [])
        self.assertEqual(self.tracker._pre_body_low_edge, 125)
        self.extract.return_value = [[1., 0.]]
        primary, = self.step(other_head, other_body)
        self.assertEqual(primary['id'], target_id)
        self.assertTrue(primary['primary'] and primary['sampled'])
        self.assertEqual(len(self.tracker._trackers), 1)
        np.testing.assert_array_equal(primary['box'], [164, 40, 196, 142])

    def test_primary_timeout_and_box_switch_click(self):
        self.cfg['oc_sort']['max_refound_age'] = 2
        left = detections((25, 30, 45, 50, .9))
        left_body = detections((14, 28, 57, 132, .9))
        heads = np.concatenate((left, self.head))
        bodies = np.concatenate((left_body, self.body))
        self.step(heads, bodies)
        current = self.step(heads, bodies)
        near_id, left_id = [row['id'] for row in current]
        self.assertTrue(current[0]['primary'])
        np.testing.assert_array_equal(current[1]['box'], left[0, :4])
        self.cfg['tracking'].update(ocsort_box_mode='body', max_targets=2)
        self.tracker.apply_config(self.cfg)
        current = self.step(heads, bodies)
        np.testing.assert_array_equal(current[1]['box'], [19, 30, 51, 132])
        self.assertTrue(self.tracker.change_track_by_position(35, 121))
        self.assertFalse(self.tracker.change_track_by_position(1, 1))
        self.cfg['tracking']['max_targets'] = 1
        self.tracker.apply_config(self.cfg)
        selected, = self.step(heads, bodies)
        self.assertEqual(selected['id'], left_id)
        waiting, = self.step(self.head, self.body)
        self.assertFalse(waiting['primary'])
        next_primary, = self.step(self.head, self.body)
        self.assertTrue(next_primary['primary'])
        self.assertEqual(next_primary['id'], near_id)


class DualInferenceTests(unittest.TestCase):
    def test_dual_nms_coordinates_shape_and_live_mapping(self):
        cfg = read_config(DEFAULT)
        cfg['detection']['input_size'] = 32
        frame = np.zeros((16, 32, 3), np.uint8)
        pred = np.array([[
            [10, 14, 8, 8, 1., .8, .1],
            [11, 14, 8, 8, 1., .7, .1],
            [10, 14, 8, 8, 1., .1, .75],
            [25, 12, 8, 8, 1., .4, .1],
            [16, 3, 4, 4, 1., .99, .1],  # All padding after scaling.
        ]], dtype=np.float32)
        with patch.object(OpenVINOModels, '_compile', return_value=Mock(return_value=[pred])):
            models = OpenVINOModels(cfg)
        heads, people = models.detect_dual(frame)
        self.assertEqual(models.yolo.call_count, 1)
        self.assertEqual(heads.dtype, np.float32)
        self.assertEqual(people.dtype, np.float32)
        np.testing.assert_allclose(heads, [[6, 2, 14, 10, .8], [21, 0, 29, 8, .4]])
        np.testing.assert_allclose(people, [[6, 2, 14, 10, .75]])
        np.testing.assert_array_equal(models.detect(frame), people)
        self.assertEqual(models.detect_dual(frame, person_confidence=.8)[1].shape, (0, 5))

        apply_live_config(cfg, {
            'detection': {'confidence': .50, 'nms_iou': .80},
            'reid': {'recovery_threshold': .80, 'occlusion_threshold': .20},
            'tracking': {'lost_timeout': 2.0},
        })
        tracker = OCSortTracker(cfg, live=True)
        self.assertEqual(tracker.head_confidence, .40)
        self.assertEqual(tracker.params['high_thresh'], .50)
        self.assertEqual(tracker.params['appearance_thresh'], .20)
        self.assertEqual(tracker.params['occlusion_iou_thresh'], .20)
        self.assertEqual(tracker.params['max_refound_age'], 30)
        self.assertEqual(tracker.params['max_age'], 50)
        heads, _ = models.detect_dual(frame, tracker.head_confidence)
        self.assertEqual(len(heads), 3)


if __name__ == '__main__':
    unittest.main()
