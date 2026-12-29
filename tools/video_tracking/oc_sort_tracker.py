"""CV22 OC-SORT association and single-target OSNet recovery."""

import numpy as np
from scipy.optimize import linear_sum_assignment

from config_loader import live_oc_sort_params

HEAD_PERSON_MARGIN = 10
HEAD_HOR_EXPAND_RATIO = .3
HEAD_HOR_THRES = 70


def convert_bbox_to_z(box):
    left, top, right, bottom = map(float, box[:4])
    w, h = right - left, bottom - top
    return np.array([left + w / 2, top + h / 2, w * h, w / (h + 1e-6)],
                    dtype=np.float32)


def convert_x_to_bbox(x):
    if not np.isfinite(x).all() or x[2] <= 0 or x[3] <= 0:
        return np.zeros(4, dtype=np.float32)
    with np.errstate(over='ignore', invalid='ignore'):
        w = np.sqrt(x[2] * x[3])
        if not np.isfinite(w) or w <= 0:
            return np.zeros(4, dtype=np.float32)
        half = np.array([w, x[2] / w], dtype=np.float32) / 2
        box = np.concatenate((x[:2] - half, x[:2] + half))
    return box if np.isfinite(box).all() else np.zeros(4, dtype=np.float32)


def _center(boxes):
    return (boxes[..., :2] + boxes[..., 2:4]) / 2


def _unit_direction(delta, distance_thresh):
    delta = np.where(np.abs(delta) > distance_thresh, delta, 0)
    return delta / (np.linalg.norm(delta, axis=-1, keepdims=True) + 1e-6)


def speed_direction(before, after, distance_thres):
    return _unit_direction((_center(after) - _center(before))[::-1],
                           distance_thres)


def cosine_distance(a, b):
    return 1.0 - np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-5)


def _valid_boxes(boxes):
    return (np.isfinite(boxes).all(axis=-1)
            & (boxes[..., 2:4] > boxes[..., :2]).all(axis=-1))


def _detections(rows):
    boxes = np.asarray(rows, dtype=np.float32).reshape(-1, 5)
    return boxes[_valid_boxes(boxes)]


class KalmanFilter:
    """Seven-state filter configured as in the CV22 Tracklet constructor."""

    _snapshot_fields = ('x', 'P', 'Q', 'F', 'H', 'R', 'z', 'K', 'y', 'S',
                        'SI', 'x_prior', 'P_prior', 'x_post', 'P_post')

    def __init__(self):
        self.x = np.zeros(7, dtype=np.float32)
        self.I = np.eye(7, dtype=np.float32)
        self.F = self.I.copy()
        self.F[[0, 1, 2], [4, 5, 6]] = 1
        self.H = self.I[:4].copy()
        self.R = np.diag(np.array([1, 1, 10, 10], dtype=np.float32))
        self.P = np.diag(np.array([10] * 4 + [10000] * 3, dtype=np.float32))
        self.Q = np.diag(np.array([1] * 4 + [10, 10, 100], dtype=np.float32))
        self.z = np.zeros(4, dtype=np.float32)
        self.y = self.z.copy()
        self.K = np.zeros((7, 4), dtype=np.float32)
        self.S = np.zeros((4, 4), dtype=np.float32)
        self.SI = self.S.copy()
        self.x_prior = self.x_post = self.x.copy()
        self.P_prior = self.P_post = self.P.copy()
        self.index = -1
        self.observed = False
        self._last = self._second_last = None
        self._saved = None

    def predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        self.x_prior, self.P_prior = self.x, self.P

    def _correct(self, z):
        self.y = z - self.H @ self.x
        pht = self.P @ self.H.T
        self.S = self.H @ pht + self.R
        self.SI = np.linalg.inv(self.S)
        self.K = pht @ self.SI
        self.x = self.x + self.K @ self.y
        residual = self.I - self.K @ self.H
        self.P = residual @ self.P @ residual.T + self.K @ self.R @ self.K.T
        self.z = z
        self.x_post, self.P_post = self.x, self.P

    def update(self, z):
        self.index += 1
        if z is None:
            if self.observed and self._second_last is not None:
                self.freeze()
            self.observed = False
            self.z = np.zeros(4, dtype=np.float32)
            self.y = self.z.copy()
            self.x_post, self.P_post = self.x, self.P
            return
        if not self.observed:
            self.unfreeze()
        z = np.asarray(z, dtype=np.float32).copy()
        self.observed = True
        self._second_last, self._last = self._last, (self.index, z)
        self._correct(z)

    def freeze(self):
        self._saved = {key: getattr(self, key).copy()
                       for key in self._snapshot_fields}

    def unfreeze(self):
        if self._saved is None:
            return
        self.__dict__.update(self._saved)
        self._saved = None
        # CV22 replays the interval between the two observations saved before
        # the first missing frame, then corrects with the new observation.
        before_index, before = self._second_last
        after_index, after = self._last
        gap = after_index - before_index
        endpoints = np.stack((before, after)).astype(float)
        area, ratio = endpoints[:, 2], endpoints[:, 3]
        centers_sizes = np.column_stack((endpoints[:, :2],
                                         np.sqrt(area * ratio),
                                         np.sqrt(area / ratio)))
        start, end = centers_sizes
        delta = (end - start) / gap
        for i in range(1, gap + 1):
            x, y, w, h = start + i * delta
            self._correct(np.array([x, y, w * h, w / h], dtype=np.float32))
            if i < gap:
                self.predict()


class Tracklet:
    def __init__(self, box):
        self.id = -1
        self.hits = self.hit_streak = self.age = self.time_since_update = 0
        self.bbox = box.copy()
        self.last_observation = np.full(5, -1, dtype=np.float32)
        self.velocity = np.zeros(2, dtype=np.float32)
        self.smooth_feat = self.curr_feat = None
        self.has_feat_updated = self.sampled = False
        self.color_index = None
        self.kf = KalmanFilter()
        self.kf.x[:4] = convert_bbox_to_z(box)

    def predict(self):
        if self.kf.x[6] + self.kf.x[2] <= 0:
            self.kf.x[6] = 0
        self.kf.predict()
        self.age += 1
        if self.time_since_update > 0:
            self.hit_streak = 0
        self.time_since_update += 1
        return convert_x_to_bbox(self.kf.x)

    def update(self, box, distance_thresh):
        if box is None:
            self.kf.update(None)
            return
        if int(self.last_observation.sum()) >= 0:
            self.velocity = speed_direction(self.last_observation, box,
                                            distance_thresh)
        self.last_observation = box.copy()
        self.time_since_update = 0
        self.hits += 1
        self.hit_streak += 1
        self.kf.update(convert_bbox_to_z(box))

    def update_reid_feature(self, feat, update_smooth=True, alpha=.9):
        self.curr_feat = feat.copy()
        if update_smooth:
            if not self.has_feat_updated:
                self.smooth_feat = feat.copy()
                self.has_feat_updated = True
            else:
                self.smooth_feat = alpha * self.smooth_feat + (1 - alpha) * feat
            self.smooth_feat /= np.linalg.norm(self.smooth_feat) + 1e-6

    def reset_reid_feature(self):
        self.has_feat_updated = False


def iou_batch(a, b):
    low = np.maximum(a[:, None, :2], b[None, :, :2])
    high = np.minimum(a[:, None, 2:4], b[None, :, 2:4])
    overlap = np.maximum(high - low, 0).prod(axis=2)
    area_a = (a[:, 2:4] - a[:, :2]).prod(axis=1)
    area_b = (b[:, 2:4] - b[:, :2]).prod(axis=1)
    return overlap / np.maximum(area_a[:, None] + area_b - overlap, 1e-6)


def _assign(scores):
    rows, cols = scores.shape
    # CV22 extends LAPJV with dummy assignments at cost_limit / 2.
    costs = np.full((rows + cols, rows + cols), .005, dtype=np.float32)
    costs[:rows, :cols] = -scores
    costs[rows:, cols:] = 0
    ri, ci = linear_sum_assignment(costs)
    return [(i, j) for i, j in zip(ri, ci) if i < rows and j < cols]


def associate(dets, predicted, velocities, previous, iou_thresh, inertia,
              distance_thresh):
    if not len(dets) or not len(predicted):
        return [], list(range(len(dets))), list(range(len(predicted)))
    iou = iou_batch(dets, predicted)
    valid = _valid_boxes(predicted)
    edges = (iou > iou_thresh) & valid
    if edges.sum(axis=0).max() == edges.sum(axis=1).max() == 1:
        pairs = list(zip(*np.nonzero(edges)))
    else:
        delta = _center(dets)[:, None, :] - _center(previous)[None, :, :]
        direction = _unit_direction(delta[..., ::-1], distance_thresh)
        cosine = np.clip((direction * velocities).sum(axis=2), -1, 1)
        angle = (np.pi / 2 - np.arccos(cosine)) / np.pi
        scores = iou + angle * (previous[:, 4] >= 0) * inertia * dets[:, 4:5]
        pairs = _assign(np.where(valid, scores, -np.inf))
    used_dets = {i for i, _ in pairs}
    used_tracks = {j for _, j in pairs}
    unmatched_dets = [i for i in range(len(dets)) if i not in used_dets]
    unmatched_tracks = [j for j in range(len(predicted)) if j not in used_tracks]
    matches = []
    for i, j in pairs:
        if iou[i, j] < iou_thresh:
            unmatched_dets.append(i)
            unmatched_tracks.append(j)
        else:
            matches.append((i, j))
    return matches, unmatched_dets, unmatched_tracks


class OCSortTracker:
    def __init__(self, config, *, live=False):
        self.live = live
        self.apply_config(config)
        self._trackers = []
        self._frame_count = self._refound_cnt = 0
        self._track_id = -1
        self._next_id = 1
        self._pre_body_low_edge = 0
        self._input_width = self._input_height = 0
        self._click_boxes = []

    def apply_config(self, config):
        self.params = (live_oc_sort_params(config) if self.live
                       else config['oc_sort'])
        self.box_mode = config['tracking']['ocsort_box_mode']
        self.max_targets = config['tracking']['max_targets']

    @property
    def head_confidence(self):
        return min(self.params['low_thresh'], self.params['high_thresh'])

    def get_person_bbox(self, head_vec, dets_person, dets_head, probe=False):
        if len(head_vec) < 4 or not _valid_boxes(head_vec) or head_vec.sum() < 0:
            return None
        x, y, r, b = head_vec[:4]
        contained = ((dets_person[:, 0] - HEAD_PERSON_MARGIN <= x)
                     & (dets_person[:, 1] - HEAD_PERSON_MARGIN <= y)
                     & (dets_person[:, 2] + HEAD_PERSON_MARGIN >= r)
                     & (dets_person[:, 3] >= b))
        candidates = dets_person[contained]
        if not len(candidates):
            return None
        person = candidates[candidates[:, 3].argmin()]
        expand = HEAD_HOR_EXPAND_RATIO * (r - x)
        right = r + expand
        if right >= self._input_width:
            right = self._input_width - 1
        box = np.array([max(0.0, x - expand), y, right, person[3]],
                       dtype=np.float32)
        self_indices = np.flatnonzero((np.abs(dets_head[:, :4] - head_vec[:4])
                                       < 1e-6).all(axis=1))
        centers = _center(dets_head)
        near = np.abs(centers[:, 0] - (x + r) / 2) < HEAD_HOR_THRES
        if self_indices.size:
            near[self_indices[-1]] = False
        if probe:
            centers = centers[near]
            if ((centers >= person[:2]) & (centers <= person[2:4])).all(1).any():
                return None
        elif near.any() and self._pre_body_low_edge != 0:
            box[3] = self._pre_body_low_edge
        else:
            self._pre_body_low_edge = box[3]
        return box

    def _extract_feature(self, track, box, extract):
        if box is None or not _valid_boxes(box):
            return None
        # CV22 clips and truncates the ROI before passing it to OSNet.
        crop = np.clip(box.reshape(2, 2), 0,
                       [self._input_width, self._input_height]).astype(int)
        if not (crop[1] > crop[0]).all():
            return None
        track.sampled = True
        features = np.asarray(extract(crop.reshape(1, 4)), dtype=np.float32)
        if not features.size:
            return None
        feat = features[0]
        if np.isfinite(feat).all() and np.dot(feat, feat) > 1e-12:
            return feat
        return None

    def _feature_box(self, head, persons, heads):
        edge = self._pre_body_low_edge
        try:
            return self.get_person_bbox(head, persons, heads)
        finally:
            self._pre_body_low_edge = edge

    def _iou_match(self, detections, boxes, det_ids, track_ids):
        if not det_ids or not track_ids:
            return [], det_ids, track_ids
        left_boxes = boxes[track_ids]
        valid = _valid_boxes(left_boxes)
        iou = iou_batch(detections[det_ids], left_boxes)
        threshold = self.params['iou_thresh']
        if iou.max() <= threshold:
            return [], det_ids, track_ids
        matches = [(det_ids[i], track_ids[j])
                   for i, j in _assign(np.where(valid, iou, -np.inf))
                   if iou[i, j] >= threshold]
        return (matches, sorted(set(det_ids) - {i for i, _ in matches}),
                sorted(set(track_ids) - {j for _, j in matches}))

    def update(self, heads, persons, extract):
        heads, persons = _detections(heads), _detections(persons)
        self._frame_count += 1
        params = self.params
        high = heads[:, 4] >= params['high_thresh']
        first = heads[high]
        second = heads[~high & (heads[:, 4] >= params['low_thresh'])]
        count = len(self._trackers)
        predicted = np.zeros((count, 4), dtype=np.float32)
        last = np.zeros((count, 5), dtype=np.float32)
        previous = np.empty_like(last)
        velocities = np.empty((count, 2), dtype=np.float32)
        for i, track in enumerate(self._trackers):
            track.sampled = False
            box = track.predict()
            if track.time_since_update <= 1:
                predicted[i], last[i] = box, track.last_observation
            previous[i], velocities[i] = track.last_observation, track.velocity

        matches, det_ids, track_ids = associate(
            first, predicted, velocities, previous, params['iou_thresh'],
            params['inertia'], params['distance_thresh'])
        distance = params['distance_thresh']
        for i, j in matches:
            self._trackers[j].update(first[i], distance)
        matches, _, track_ids = self._iou_match(
            second, predicted, list(range(len(second))), track_ids)
        for i, j in matches:
            self._trackers[j].update(second[i], distance)
        matches, det_ids, track_ids = self._iou_match(first, last, det_ids,
                                                     track_ids)
        for i, j in matches:
            self._trackers[j].update(first[i], distance)
        for j in track_ids:
            self._trackers[j].update(None, distance)
        self._trackers.extend(Tracklet(first[i]) for i in det_ids)
        self._recover_and_activate(persons, heads, extract)
        return heads, persons

    def _recover_and_activate(self, persons, heads, extract):
        params = self.params
        primary = next((track for track in self._trackers
                        if track.id >= 0 and track.id == self._track_id
                        and track.time_since_update > 1), None)
        best, best_distance = None, params['appearance_thresh']
        if primary is not None and primary.has_feat_updated:
            for track in reversed(self._trackers):
                if track.id == -1:
                    box = self._feature_box(track.last_observation, persons,
                                            heads)
                    feat = self._extract_feature(track, box, extract)
                    if feat is not None:
                        distance = cosine_distance(primary.smooth_feat, feat)
                        if distance < best_distance:
                            best, best_distance = track, distance
        if best is None:
            self._refound_cnt = 0
        for i in range(len(self._trackers) - 1, -1, -1):
            track = self._trackers[i]
            if track is best:
                self._refound_cnt += 1
                if self._refound_cnt >= params['lost_refound_hits']:
                    primary.reset_reid_feature()
                    primary.update(track.last_observation,
                                   params['distance_thresh'])
                    primary.sampled = track.sampled
                    del self._trackers[i]
                    self._refound_cnt = 0
                    continue
            if (track.id == -1 and track.time_since_update == 0
                    and (track.hit_streak >= params['min_hits']
                         or self._frame_count <= params['min_hits'])):
                track.id = self._next_id
                track.color_index = track.id - 1
                self._next_id += 1
                self._refound_cnt = 0
            if (track.time_since_update > params['max_age']
                    or (track.id == -1 and track.time_since_update > 1)):
                del self._trackers[i]

    def _set_primary(self, track_id):
        if self._track_id != track_id:
            self._track_id = track_id
            self._pre_body_low_edge = 0
            self._refound_cnt = 0

    def _center_distance(self, box):
        offset = _center(box) - [self._input_width / 2, self._input_height / 2]
        return np.dot(offset, offset)

    def _get_primary(self, visible):
        for track in self._trackers:
            if track.id >= 0 and track.id == self._track_id:
                if track.time_since_update == 0:
                    return track
                if track.time_since_update < self.params['max_refound_age']:
                    return None
                break
        primary = min((track for track in visible
                       if _valid_boxes(track.last_observation)),
                      key=lambda t: self._center_distance(t.last_observation),
                      default=None)
        self._set_primary(primary.id if primary else -1)
        return primary

    def _occluded(self, head, heads):
        return bool(np.count_nonzero(iou_batch(head[None], heads) >
                                     self.params['occlusion_iou_thresh']) > 1)

    def update_reid_feature(self, feat, heads):
        primary = next((track for track in self._trackers
                        if track.id >= 0 and track.id == self._track_id), None)
        norm = np.linalg.norm(feat)
        if primary is not None and np.isfinite(norm) and norm > 1e-6:
            if not self._occluded(primary.last_observation, heads):
                primary.update_reid_feature(feat / norm,
                                            alpha=self.params['ema_alpha'])

    def step(self, heads, persons, frame_shape, extract):
        self._input_height, self._input_width = frame_shape[:2]
        heads, persons = self.update(heads, persons, extract)
        visible = [t for t in self._trackers
                   if t.id >= 0 and t.time_since_update == 0]
        primary = self._get_primary(visible)
        primary_body = None
        if primary is not None and _valid_boxes(primary.last_observation):
            head = primary.last_observation
            if self.box_mode == 'body':
                primary_body = self.get_person_bbox(head, persons, heads)
                if primary_body is None:
                    self._pre_body_low_edge = 0
                crop = primary_body
            else:
                crop = self._feature_box(head, persons, heads)
            feat = self._extract_feature(primary, crop, extract)
            if feat is not None:
                self.update_reid_feature(feat, heads)

        # A track activated during warm-up can be displayed with its seed box.
        display = [(t, t.last_observation if t.hits else t.bbox)
                   for t in visible]
        display.sort(key=lambda pair: (pair[0] is not primary,
                                      self._center_distance(pair[1]),
                                      pair[0].id))
        self._click_boxes = []
        results = []
        for track, head in display[:self.max_targets]:
            if track is primary and self.box_mode == 'body':
                body = primary_body
            else:
                body = self.get_person_bbox(head, persons, heads, probe=True)
            if body is not None and not _valid_boxes(body):
                body = None
            box = body if self.box_mode == 'body' and body is not None else head[:4]
            self._click_boxes.append((track.id, head[:4], body))
            results.append(dict(id=track.id, box=box.copy(),
                                primary=track is primary,
                                occluded=self._occluded(head, heads),
                                sampled=track.sampled, uncertain=False,
                                color_index=track.color_index))
        return results

    def change_track_by_position(self, x, y):
        """Select the visible target whose head center is nearest the click."""
        selected, nearest = None, float('inf')
        for track_id, head, body in self._click_boxes:
            if track_id == self._track_id:
                continue
            left, top, right, bottom = head
            if body is None:
                # CV22 approximates the body hit area from the head box.
                margin = (right - left) * .1
                body = (left - margin, top, right + margin,
                        top + 3 * (bottom - top))
            if not (body[0] <= x <= body[2] and body[1] <= y <= body[3]):
                continue
            distance = (x - (left + right) / 2)**2 + (y - (top + bottom) / 2)**2
            if distance < nearest:
                selected, nearest = track_id, distance
        if selected is None:
            return False
        self._set_primary(selected)
        return True
