"""OpenVINO detector and appearance embeddings for the video tracker."""
import logging
from pathlib import Path

import cv2
import numpy as np
import openvino as ov

from config_loader import OC_SORT_DEFAULTS

ROOT = Path(__file__).resolve().parents[2]
LOGGER = logging.getLogger(__name__)
MEAN = np.array([.485, .456, .406], dtype=np.float32)[None, :, None, None]
STD = np.array([.229, .224, .225], dtype=np.float32)[None, :, None, None]


def letterbox(frame, size):
    """Resize and pad to the exact YOLOv5 input size."""
    height, width = frame.shape[:2]
    gain = min(size / height, size / width)
    resized = round(width * gain), round(height * gain)
    dw, dh = (size - resized[0]) / 2, (size - resized[1]) / 2
    if resized != (width, height):
        frame = cv2.resize(frame, resized, interpolation=cv2.INTER_LINEAR)
    image = cv2.copyMakeBorder(
        frame, round(dh - .1), round(dh + .1),
        round(dw - .1), round(dw + .1), cv2.BORDER_CONSTANT,
        value=(114, 114, 114))
    return image, (gain, gain), (dw, dh)


def scale_boxes(input_shape, boxes, frame_shape, ratio_pad=None):
    """Map XYXY coordinates back to the frame in place."""
    height, width = frame_shape[:2]
    if ratio_pad is None:
        gain = min(input_shape[0] / height, input_shape[1] / width)
        pad = (round((input_shape[1] - width * gain) / 2 - .1),
               round((input_shape[0] - height * gain) / 2 - .1))
    else:
        ratio, pad = ratio_pad
        gain = ratio[0]
    boxes[:, :4] -= np.array([*pad, *pad], dtype=boxes.dtype)
    boxes[:, :4] /= gain
    np.clip(boxes[:, :4], 0, [width, height, width, height],
            out=boxes[:, :4])
    return boxes


def non_max_suppression(prediction, confidence, nms_iou, person_class, *,
                        inclusive=False):
    """Decode one YOLOv5 prediction to XYXY and confidence."""
    candidates = prediction[0]
    if not 0 <= person_class < candidates.shape[1] - 5:
        raise ValueError(f'Invalid detector class index: {person_class}')
    meets_threshold = np.greater_equal if inclusive else np.greater
    candidates = candidates[meets_threshold(candidates[:, 4], confidence)]
    scores_by_class = candidates[:, 5:] * candidates[:, 4:5]
    scores = scores_by_class[:, person_class]
    mask = ((scores_by_class.argmax(axis=1) == person_class)
            & meets_threshold(scores, confidence)
            & np.isfinite(candidates[:, :4]).all(1)
            & (candidates[:, 2:4] > 0).all(1))
    candidates, scores = candidates[mask], scores[mask]
    center, half_size = candidates[:, :2], candidates[:, 2:4] / 2
    corners = np.concatenate((center - half_size, center + half_size), axis=1)

    # Match the YOLOv5 pre-NMS candidate limit and max_det defaults.
    order = np.argsort(-scores, kind='stable')[:30000]
    areas = np.prod(corners[:, 2:] - corners[:, :2], axis=1)
    keep = []
    while order.size and len(keep) < 300:
        i, order = order[0], order[1:]
        keep.append(i)
        lo = np.maximum(corners[i, :2], corners[order, :2])
        hi = np.minimum(corners[i, 2:], corners[order, 2:])
        intersection = np.maximum(hi - lo, 0).prod(axis=1)
        union = areas[i] + areas[order] - intersection
        iou = np.divide(intersection, union, out=np.zeros_like(intersection),
                        where=union > 0)
        order = order[iou <= nms_iou]
    return np.column_stack((corners[keep], scores[keep]))


def _rgb_tensor(images):
    rgb = images[..., ::-1].transpose(0, 3, 1, 2)
    return np.ascontiguousarray(rgb, dtype=np.float32) / np.float32(255)


def prepare_crops(frame, boxes, size):
    """Build an OSNet batch with one in-frame crop per input box."""
    height, width = frame.shape[:2]
    max_start = [width - 1, height - 1]
    crops = np.empty((len(boxes), size[1], size[0], 3), dtype=np.uint8)
    for i, box in enumerate(boxes):
        if not np.isfinite(box[:4]).all():
            raise ValueError('OSNet box coordinates must be finite')
        x, y = np.clip(np.floor(box[:2]), 0, max_start).astype(int)
        # Keep one pixel if clipping collapses a box at the frame edge.
        r, b = np.clip(np.ceil(box[2:4]), [x + 1, y + 1],
                       [width, height]).astype(int)
        crops[i] = cv2.resize(frame[y:b, x:r], size)
    return np.ascontiguousarray((_rgb_tensor(crops) - MEAN) / STD)


class OpenVINOModels:
    """Run YOLOv5 and OSNet ONNX models with the tracker interface.

    Model paths can be overridden per section with `onnx_weights`.
    Relative paths are resolved from the repository root.
    """

    def __init__(self, config, device='CPU', reid_device=None, cache_dir=None):
        self.det = config['detection']
        self.reid = config['reid']
        self.oc_sort = config.get('oc_sort', OC_SORT_DEFAULTS)
        self.batches = self.crops = 0
        self.core = ov.Core()
        if cache_dir is not None:
            cache_dir = Path(cache_dir).resolve()
            cache_dir.mkdir(parents=True, exist_ok=True)
            self.core.set_property({'CACHE_DIR': str(cache_dir)})

        self.requested_device = device.upper()
        self.yolo = self._compile(
            self.det, 'model/best.onnx', self.requested_device,
            fallback_to_cpu=self.requested_device == 'GPU')
        self.osnet = self._compile(self.reid, 'model/osnet_x0_25_msmt17.onnx',
                                   'CPU' if reid_device is None
                                   else reid_device.upper())

    def _compile(self, config, default_path, device, *, fallback_to_cpu=False):
        path = ROOT / config.get('onnx_weights', default_path)
        if not path.is_file():
            raise FileNotFoundError(path)
        options = {'PERFORMANCE_HINT': 'LATENCY'}
        if device == 'CPU':
            options['INFERENCE_PRECISION_HINT'] = 'f32'
        try:
            return self.core.compile_model(str(path), device, options)
        except RuntimeError as exc:
            if not fallback_to_cpu:
                raise
            LOGGER.warning('OpenVINO GPU failed for %s, using CPU: %s',
                           path.name, exc)
            options['INFERENCE_PRECISION_HINT'] = 'f32'
            return self.core.compile_model(str(path), 'CPU', options)

    @property
    def device(self):
        return self.yolo.get_property('EXECUTION_DEVICES')[0].strip('()')

    @property
    def reid_device(self):
        return self.osnet.get_property('EXECUTION_DEVICES')[0].strip('()')

    @property
    def device_label(self):
        actual = self.device
        if self.requested_device == 'AUTO':
            return f'AUTO ({actual})'
        return actual

    @property
    def device_name(self):
        return self.core.get_property(self.device, 'FULL_DEVICE_NAME')

    def detect(self, frame):
        image, ratio, pad = letterbox(frame, self.det['input_size'])
        prediction = self.yolo([_rgb_tensor(image[None])])[0]
        boxes = non_max_suppression(
            prediction, self.det['confidence'], self.det['nms_iou'],
            self.det['person_class'])
        scale_boxes(image.shape[:2], boxes, frame.shape, (ratio, pad))
        return boxes[(boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])]

    def detect_dual(self, frame, head_confidence=None, person_confidence=None,
                    nms_iou=None):
        if head_confidence is None:
            head_confidence = min(self.oc_sort['low_thresh'],
                                  self.oc_sort['high_thresh'])
        if person_confidence is None:
            person_confidence = self.det['confidence']
        if nms_iou is None:
            nms_iou = self.det['nms_iou']
        image, ratio, pad = letterbox(frame, self.det['input_size'])
        prediction = self.yolo([_rgb_tensor(image[None])])[0]
        results = []
        for class_id, confidence in (
                (self.oc_sort['head_class'], head_confidence),
                (self.det['person_class'], person_confidence)):
            boxes = non_max_suppression(prediction, confidence, nms_iou,
                                        class_id, inclusive=True)
            scale_boxes(image.shape[:2], boxes, frame.shape, (ratio, pad))
            valid = (np.isfinite(boxes).all(axis=1)
                     & (boxes[:, 2:4] > boxes[:, :2]).all(axis=1))
            results.append(boxes[valid].astype(np.float32, copy=False))
        return tuple(results)

    def extract(self, frame, boxes):
        if not len(boxes):
            return np.empty((0, self.reid['feature_dim']), dtype=np.float32)
        size = self.reid['input_width'], self.reid['input_height']
        batch = prepare_crops(frame, boxes, size)
        embeddings = self.osnet([batch])[0]
        self.batches += 1
        self.crops += len(batch)
        return embeddings
