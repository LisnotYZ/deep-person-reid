"""Deterministic association and feature gating, without model weights."""
import unittest
from pathlib import Path

import numpy as np
import yaml

from tracker import Tracker


def box(x, confidence=.9):
    return [x, 0, x + 100, 200, confidence]


A, B, C, D, E, F = np.eye(6, 512, dtype=np.float32)
NEAR = .8 * A + .6 * B


class TrackingTests(unittest.TestCase):
    def setUp(self):
        config = Path(__file__).with_name('config.yaml')
        self.tracker = Tracker(yaml.safe_load(config.read_text()))
        self.time = 0

    def step(self, detections, *features, at=None):
        calls = []

        def extract(boxes):
            calls.append(len(boxes))
            return features

        self.time = self.time + .04 if at is None else at
        result = self.tracker.step(detections, self.time, extract)
        self.assertEqual(calls, [len(features)] if features else [])
        tracks = [t for _, t in result]
        self.assertEqual(len(set(t.id for t in tracks)), len(tracks))
        return tracks

    def test_periodic_batch_and_normalized_ema(self):
        boxes = [box(0), box(300)]
        first, second = self.step(boxes, A * 2, C)
        for _ in range(9):
            self.step(boxes)
            np.testing.assert_array_equal(first.history, A)
        self.step(boxes, NEAR * 3, C)
        expected = .9 * A + .1 * NEAR
        np.testing.assert_allclose(first.history,
                                   expected / np.linalg.norm(expected), atol=1e-7)
        np.testing.assert_array_equal(second.history, C)

    def test_occlusion_and_exit(self):
        t, _ = self.step([box(0), box(120)], A, C)
        self.step([box(30), box(90)], NEAR, C)
        self.assertTrue(t.occluded)
        np.testing.assert_array_equal(t.history, A)
        # Abrupt reversal puts predicted IoU below .30. Reconfirm first.
        self.step([box(0), box(120)], NEAR, C)
        self.assertTrue(t.uncertain)
        np.testing.assert_array_equal(t.history, A)

    def test_exit_with_continuous_iou(self):
        t, _ = self.step([box(0), box(110)], A, C)
        self.step([box(25), box(85)], NEAR, C)
        self.assertTrue(t.occluded)
        self.step([box(0), box(110)], NEAR, C)
        self.assertFalse(t.occluded)
        self.assertGreater(t.history[1], 0)

    def test_failed_recheck_resets_streak(self):
        t, = self.step([box(0)], A)
        for _ in range(9):
            self.step([box(0)])
        for feature in [B, NEAR, NEAR, B, NEAR, NEAR]:
            self.step([box(0)], feature)
            self.assertTrue(t.uncertain)
            np.testing.assert_array_equal(t.history, A)
        self.step([box(0)], NEAR)
        self.assertFalse(t.uncertain)
        self.assertGreater(t.history[1], 0)

    def test_timeout_rebuild_keeps_id_and_normalizes_recent_mean(self):
        self.tracker.reid['extract_interval'] = 1
        t, = self.step([box(0)], A, at=0)
        for at in [1, 1.2, 1.4, 1.6, 1.8, 2.99]:
            self.step([box(0)], B, at=at)
            self.assertTrue(t.uncertain)
            np.testing.assert_array_equal(t.history, A)
        view = .96 * B + .28 * C
        found, = self.step([box(0)], view, at=3)
        self.assertIs(found, t)
        self.assertFalse(t.uncertain)
        expected = 4 * B + view
        np.testing.assert_allclose(t.history, expected / np.linalg.norm(expected))
        self.assertFalse(t.rebuild_features)

    def test_rebuild_checks_all_pairs_and_frame_count(self):
        self.tracker.reid['extract_interval'] = 1
        self.tracker.cfg.update(uncertain_timeout=.1, rebuild_confirm_frames=3)
        self.tracker.reid['rebuild_similarity'] = .95
        t, = self.step([box(0)], A)
        # Each adjacent pair passes, but the endpoints disagree.
        for at, feature in [(1, .96 * B + .28 * C), (2, B),
                            (3, .96 * B - .28 * C)]:
            self.step([box(0)], feature, at=at)
            self.assertTrue(t.uncertain)
        self.step([box(0)], B)
        self.assertFalse(t.uncertain)

    def test_occlusion_breaks_rebuild_window(self):
        self.tracker.reid['extract_interval'] = 1
        t, = self.step([box(0)], A)
        for at in [1, 1.5, 2, 2.5]:
            self.step([box(0)], B, at=at)
        self.step([box(0), box(60)], B, C, at=3)
        self.assertTrue(t.occluded)
        for i in range(5):
            self.step([box(0)], B)
            self.assertEqual(t.uncertain, i < 4)

    def test_iou_ambiguity_blocks_rebuild_without_occlusion(self):
        self.tracker.reid['extract_interval'] = 1
        self.tracker.cfg.update(uncertain_timeout=0, rebuild_confirm_frames=1)
        self.tracker.reid['occlusion_threshold'] = .9
        t, _ = self.step([box(0), box(50)], A, C)
        self.step([box(0), box(50)], B, C)
        self.assertFalse(t.occluded)
        self.assertTrue(t.uncertain)
        np.testing.assert_array_equal(t.history, A)

    def test_active_and_lost_competitors_block_rebuild(self):
        self.tracker.reid['extract_interval'] = 1
        boxes = [box(0), box(200)]
        t, _ = self.step(boxes, A, C)
        # Above normal similarity, below the cross-ID recovery threshold.
        rival = .7 * C + np.sqrt(.51) * B
        for at in range(1, 5):
            self.step(boxes, rival, C, at=at)
        for at in range(5, 10):
            self.step([box(0)], rival, at=at)
            self.assertTrue(t.uncertain)
            np.testing.assert_array_equal(t.history, A)
        for i in range(5):
            self.step([box(0)], rival)
            self.assertEqual(t.uncertain, i < 4)

    def test_simultaneous_matching_new_views_are_not_published(self):
        self.tracker.reid['extract_interval'] = 1
        boxes = [box(0), box(200)]
        a, b = self.step(boxes, A, C)
        for at in range(1, 7):
            self.step(boxes, B, B, at=at)
        self.assertTrue(a.uncertain and b.uncertain)
        np.testing.assert_array_equal(a.history, A)
        np.testing.assert_array_equal(b.history, C)

    def test_crossing_and_margin(self):
        a, b = self.step([box(0), box(120)], A, B)
        mixed = A + B
        close = [box(40), box(80)]
        self.step(close, mixed, mixed)
        self.assertTrue(a.uncertain and b.uncertain)
        np.testing.assert_array_equal(a.history, A)
        np.testing.assert_array_equal(b.history, B)
        for i in range(3):
            # Hungarian row order can change. Features follow crop positions.
            def extract(boxes):
                return [B if x < 60 else A for x in boxes[:, 0]]

            result = self.tracker.step(close, .12 + .04 * i, extract)
            self.assertEqual({int(x[0]): t.id for x, t in result},
                             {40: b.id, 80: a.id})
            self.assertEqual(a.uncertain, i < 2)
            self.assertEqual(b.uncertain, i < 2)

    def test_recovery_boundary_then_expiry(self):
        t, = self.step([box(0)], A, at=0)
        self.step([], at=.1)
        self.assertFalse(self.tracker.active)
        for i in range(3):
            found, = self.step([box(500)], NEAR, at=5 + i * .04)
            self.assertIs(found, t)
            self.assertEqual(found.uncertain, i < 2)
            if i < 2:
                np.testing.assert_array_equal(found.history, A)
        self.step([], at=6)
        new, = self.step([box(0)], A, at=10.09)
        self.assertNotEqual(t.id, new.id)

    def test_first_seen_occluded(self):
        t, _ = self.step([box(0), box(50)], A, B)
        self.assertTrue(t.uncertain)
        self.assertIsNone(t.history)
        for feature in [A, C, C]:
            self.step([box(0), box(100)], feature, B)
            self.assertIsNone(t.history)
        self.step([box(0), box(100)], C)
        self.assertFalse(t.uncertain)
        np.testing.assert_array_equal(t.history, C)

    def test_similar_reappearance_needs_margin(self):
        a, b = self.step([box(0), box(200)], A, NEAR)
        self.step([])
        unknown, = self.step([box(500)], A + NEAR)
        self.assertTrue(unknown.uncertain)
        self.assertIsNone(unknown.history)
        for _ in range(3):
            found, = self.step([box(500)], A)
            self.assertIs(found, a)
        self.assertFalse(found.uncertain)
        self.assertEqual(self.tracker.lost, [b])

    def test_priority_and_lost_capacity(self):
        boxes = [box(200 * i, .5 + .05 * i) for i in range(6)]
        tracks = self.step(boxes, F, E, D, C, B)
        self.assertEqual([t.motion.state[0] for t in tracks],
                         [1000, 800, 600, 400, 200])
        boxes[0][-1] = .99
        self.assertEqual(self.step(boxes), tracks)
        new = self.step(boxes[:-1], A)
        self.assertEqual(len(new), 5)
        self.assertEqual(self.tracker.lost, [tracks[0]])
        self.assertEqual(len(self.step(boxes[1:], F)), 5)
        self.assertTrue(tracks[0].uncertain)


if __name__ == '__main__':
    unittest.main()
