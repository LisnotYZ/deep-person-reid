"""Frame-level association. Detections are [x1, y1, x2, y2, confidence]."""
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment


def normalize(x):
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.isfinite(norm).all() or (norm < 1e-10).any():
        raise ValueError("Invalid OSNet embedding")
    return x / norm


def overlaps(a, b):
    lo = np.maximum(a[:, None, :2], b[:, :2])
    hi = np.minimum(a[:, None, 2:], b[:, 2:])
    inter = (hi - lo).clip(min=0).prod(axis=2)
    area_a = (a[:, 2:] - a[:, :2]).prod(axis=1)[:, None]
    area_b = (b[:, 2:] - b[:, :2]).prod(axis=1)
    return inter / (area_a + area_b - inter), inter / np.minimum(area_a, area_b)


class Motion:
    """Constant velocity Kalman filter on four box coordinates, in frames."""

    def __init__(self, box):
        self.state = np.r_[box, np.zeros(4)]
        self.cov = np.diag([10.] * 4 + [100.] * 4)

    def predict(self):
        transition = np.eye(8) + np.eye(8, k=4)
        self.state = transition @ self.state
        self.cov = transition @ self.cov @ transition.T + np.eye(8)
        box = self.state[:4].copy()
        box[2:] = np.maximum(box[2:], box[:2] + 1)
        return box

    def correct(self, box):
        gain = np.linalg.solve(self.cov[:4, :4] + 4 * np.eye(4),
                               self.cov[:4]).T
        self.state += gain @ (box - self.state[:4])
        self.cov -= gain @ self.cov[:4]


@dataclass(eq=False)
class Track:
    id: int
    motion: Motion
    seen: float
    last_sample: int
    history: np.ndarray = None
    occluded: bool = False
    uncertain: bool = False
    streak: int = 0
    provisional: np.ndarray = None
    color_index: int = None
    uncertain_since: float = None
    rebuild_features: list = field(default_factory=list)


class Tracker:
    def __init__(self, config):
        self.cfg = config['tracking']
        self.reid = config['reid']
        self.active = []
        self.lost = []
        self.frame = 0
        self.next_id = 1

    def _associate(self, boxes, scores):
        # Gate before assignment. Prefer maximum cardinality, then total IoU.
        pred = np.array([t.motion.predict() for t in self.active]).reshape(-1, 4)
        iou, _ = overlaps(pred, boxes)
        valid = iou >= self.cfg['match_iou']
        rows, cols = linear_sum_assignment(
            np.where(valid, -iou, len(self.active) + 1)
        )
        matches = {j: self.active[i] for i, j in zip(rows, cols) if valid[i, j]}
        ambiguous = (valid.sum(0) > 1) | valid[valid.sum(1) > 1].any(0)
        for j in np.argsort(-scores, kind='stable'):
            if len(matches) >= self.cfg['max_targets']:
                break
            matches.setdefault(j, None)
        return matches, ambiguous

    def _identify(self, features, guesses, sampled):
        # Unsampled tracks retain their boxes. Include their histories as
        # competitors so a close second choice still suppresses an update.
        bank = [t for t in self.active + self.lost if t.history is not None]
        reserved = {t for j, t in guesses.items() if j not in sampled}
        assigned, doubtful = {}, set()
        if not bank:
            return assigned, doubtful

        sim = features @ np.stack([t.history for t in bank]).T
        margin = self.reid['similarity_margin']
        for i, j in enumerate(sampled):
            k = sim[i].argmax()
            candidate = bank[k]
            score = sim[i, k]
            guess = guesses[j]
            threshold = self.reid['similarity_threshold']
            if candidate in self.lost or candidate is not guess:
                threshold = self.reid['recovery_threshold']
            if score < threshold:
                if guess and guess.history is not None:
                    doubtful.add(j)
                continue
            # A match must be distinctive for both the box and the ID.
            rival = max(np.delete(sim[i], k).max(initial=-2),
                        np.delete(sim[:, k], i).max(initial=-2))
            if candidate in reserved or score <= rival or score - rival < margin:
                doubtful.add(j)
            else:
                assigned[j] = candidate
        return assigned, doubtful

    def _update(self, t, feature, doubtful):
        t.last_sample = self.frame
        if doubtful or (t.history is None and t.occluded):
            t.uncertain, t.streak, t.provisional = True, 0, None
            return
        if t.uncertain:
            # A new person first seen under occlusion has no bank entry.
            # Check consistency locally without publishing a history early.
            if t.history is None:
                if (t.provisional is None or
                        t.provisional @ feature < self.reid['similarity_threshold']):
                    t.provisional = feature.copy()
                    t.streak = 0
            t.streak += 1
            if t.streak < self.cfg['confirm_frames']:
                return
            t.uncertain, t.provisional = False, None
        if t.occluded:
            return
        if t.history is None:
            t.history = feature.copy()
        else:
            alpha = self.reid['ema_alpha']
            t.history = normalize(alpha * t.history + (1 - alpha) * feature)

    def _try_rebuild(self, t, now, feature, rivals):
        # Only a mismatch with every known identity can be a new view.
        threshold = self.reid['similarity_threshold']
        samples = t.rebuild_features
        if (feature @ t.history >= threshold or
                any(feature @ other >= threshold for other in rivals)):
            samples.clear()
            return

        count = self.cfg['rebuild_confirm_frames']
        samples.append(feature.copy())
        del samples[:-count]
        if (len(samples) < count or
                now - t.uncertain_since < self.cfg['uncertain_timeout']):
            return

        # Check every pair, since adjacent frames alone allow gradual drift.
        window = np.stack(samples)
        pairs = np.triu_indices(count, 1)
        if np.any((window @ window.T)[pairs] < self.reid['rebuild_similarity']):
            return
        history = normalize(window.mean(axis=0))
        if any(history @ other >= threshold for other in rivals):
            return
        t.history = history
        t.uncertain = False
        t.uncertain_since = None
        samples.clear()

    def step(self, detections, now, extract):
        """Return (box, track) pairs. now is presentation time in seconds."""
        self.frame += 1
        det = np.asarray(detections, dtype=float).reshape(-1, 5)
        boxes = det[:, :4]
        self.lost = [t for t in self.lost
                     if now - t.seen <= self.cfg['lost_timeout']]
        guesses, ambiguous = self._associate(boxes, det[:, 4])
        self.active = [t for t in self.active if t in guesses.values()
                       or now - t.seen <= self.cfg['lost_timeout']]
        selected = list(guesses)
        # Include people outside the slot limit in occlusion decisions.
        _, overlap = overlaps(boxes[selected], boxes)
        overlap[np.arange(len(selected)), selected] = 0
        cover = dict(zip(selected, overlap.max(axis=1, initial=0)))
        sampled = [
            j for j, t in guesses.items()
            if t is None or t.history is None or t.uncertain or t.occluded
            or ambiguous[j] or cover[j] > 0
            or self.frame - t.last_sample >= self.reid['extract_interval']
        ]
        current, assigned, doubtful = {}, {}, set()
        if sampled:
            features = normalize(np.asarray(extract(boxes[sampled]), np.float32))
            if features.shape != (len(sampled), self.reid['feature_dim']):
                raise ValueError(f"Unexpected OSNet shape {features.shape}")
            current = dict(zip(sampled, features))
            assigned, doubtful = self._identify(features, guesses, sampled)

        # Resolve every identity before touching the feature bank.
        used = set(assigned.values())
        for j, guess in guesses.items():
            if j in assigned:
                continue
            if guess is not None and guess not in used:
                assigned[j] = guess
            else:
                assigned[j] = Track(self.next_id, Motion(boxes[j]), now,
                                    self.frame)
                self.next_id += 1
            used.add(assigned[j])

        # Compare against the same pre-update histories for every box.
        histories = {t: t.history for t in self.active + self.lost
                     if t.history is not None}
        previous = set(self.active)
        self.lost = [
            t for t in self.lost + self.active
            if t not in used and t.history is not None
            and now - t.seen <= self.cfg['lost_timeout']
        ]
        for t in previous - used:
            t.uncertain_since = None
            t.rebuild_features.clear()
        self.active = []
        for j in selected:
            t = assigned[j]
            if t in previous and t in guesses.values():
                t.motion.correct(boxes[j])
            elif t.history is not None:
                t.motion = Motion(boxes[j])
                t.uncertain, t.streak = True, 0
            t.seen = now
            t.occluded = cover[j] >= self.reid['occlusion_threshold']
            if j in current:
                self._update(t, current[j], j in doubtful)
                continuous = t is guesses[j]
                if not t.uncertain or not continuous:
                    t.uncertain_since = None
                if t.uncertain and t.uncertain_since is None:
                    t.uncertain_since = now
                if (j in doubtful and continuous and t.history is not None
                        and not ambiguous[j] and not t.occluded):
                    rivals = [h for other, h in histories.items() if other is not t]
                    rivals.extend(f for k, f in current.items() if k != j)
                    self._try_rebuild(t, now, current[j], rivals)
                else:
                    t.rebuild_features.clear()
            self.active.append(t)
        return [(boxes[j], assigned[j]) for j in selected]
