"""Read and validate the shared video tracking configuration."""
from pathlib import Path

import yaml

DEFAULT = Path(__file__).with_name('config.yaml')
LIVE_DEFAULTS = {
    'detection': {'confidence': .35, 'nms_iou': .45},
    'tracking': {'max_targets': 5, 'lost_timeout': 5.0,
                 'algorithm': 'reid', 'ocsort_box_mode': 'head'},
    'reid': {'similarity_threshold': .65, 'recovery_threshold': .75,
             'occlusion_threshold': .40, 'extract_interval': 10},
}
OC_SORT_DEFAULTS = dict(
    head_class=0, high_thresh=.50, low_thresh=.40, iou_thresh=.05,
    inertia=3.0, distance_thresh=20.0, max_age=80, min_hits=5,
    lost_refound_hits=0, max_refound_age=30, appearance_thresh=.20,
    occlusion_iou_thresh=.20, ema_alpha=.90,
)


def read_config(path):
    cfg = yaml.safe_load(path.read_text(encoding='utf-8'))
    return validate_config(cfg)


def validate_config(cfg):
    if not isinstance(cfg, dict):
        raise ValueError('Tracking config must be a mapping')
    for section in LIVE_DEFAULTS:
        if not isinstance(cfg.get(section), dict):
            raise ValueError(f'{section} must be a mapping')
    tracking = cfg['tracking']
    for key, choices in (('algorithm', ('reid', 'oc_sort')),
                         ('ocsort_box_mode', ('head', 'body'))):
        value = tracking.setdefault(key, LIVE_DEFAULTS['tracking'][key])
        if not isinstance(value, str) or value not in choices:
            raise ValueError(f'tracking.{key} must be one of {choices}')
    _validate_oc_sort(cfg)
    # Keep custom configs created before timeout recovery usable.
    cfg['tracking'].setdefault('uncertain_timeout', 2.0)
    cfg['tracking'].setdefault('rebuild_confirm_frames', 5)
    cfg['reid'].setdefault('rebuild_similarity', 0.80)
    timeout = cfg['tracking']['uncertain_timeout']
    if type(timeout) not in (int, float) or not 0 <= timeout < float('inf'):
        raise ValueError('tracking.uncertain_timeout must be finite and >= 0')
    for section, keys in {
        'detection': ['input_size'],
        'tracking': ['max_targets', 'confirm_frames', 'rebuild_confirm_frames'],
        'reid': ['input_width', 'input_height', 'extract_interval', 'feature_dim']
    }.items():
        for key in keys:
            value = cfg[section][key]
            if type(value) is not int or value <= 0:
                raise ValueError(f'{section}.{key} must be a positive integer')
    for section, keys in {
        'detection': ['confidence', 'nms_iou'],
        'tracking': ['match_iou'],
        'reid': ['similarity_threshold', 'recovery_threshold',
                 'similarity_margin', 'ema_alpha', 'occlusion_threshold',
                 'rebuild_similarity']
    }.items():
        for key in keys:
            value = cfg[section][key]
            if type(value) not in (int, float) or not 0 <= value <= 1:
                raise ValueError(f'{section}.{key} must be in [0, 1]')
    lost = cfg['tracking']['lost_timeout']
    if type(lost) not in (int, float) or not 0 <= lost < float('inf'):
        raise ValueError('tracking.lost_timeout must be finite and >= 0')
    if cfg['detection']['input_size'] % 32:
        raise ValueError('YOLO input_size must be a multiple of 32')
    return cfg


def _validate_oc_sort(cfg):
    params = cfg.setdefault('oc_sort', {})
    if not isinstance(params, dict):
        raise ValueError('oc_sort must be a mapping')
    for key, default in OC_SORT_DEFAULTS.items():
        value = params.setdefault(key, default)
        if key == 'head_class':
            valid = type(value) is int and value in (0, 1)
        elif type(default) is int:
            minimum = 0 if key == 'lost_refound_hits' else 1
            valid = type(value) is int and value >= minimum
        else:
            limit = float('inf') if key in ('inertia', 'distance_thresh') else 1
            valid = (type(value) in (int, float) and 0 <= value <= limit
                     and value < float('inf'))
        if not valid:
            raise ValueError(f'Invalid oc_sort.{key}: {value!r}')
    if params['low_thresh'] > params['high_thresh']:
        raise ValueError('oc_sort.low_thresh must not exceed high_thresh')
    if params['max_refound_age'] > params['max_age']:
        raise ValueError('oc_sort.max_refound_age must not exceed max_age')


def live_oc_sort_params(cfg):
    """Translate live controls to the units used by the CV22 tracker."""
    confidence = cfg['detection']['confidence']
    timeout = cfg['tracking']['lost_timeout']
    refound_age = max(1, round(timeout * 15))
    return dict(
        cfg['oc_sort'], high_thresh=confidence,
        low_thresh=max(.05, round(confidence - .10, 2)),
        appearance_thresh=round(1.0 - cfg['reid']['recovery_threshold'], 4),
        occlusion_iou_thresh=cfg['reid']['occlusion_threshold'],
        max_refound_age=refound_age, max_age=max(refound_age, round(timeout * 25)),
    )


def apply_live_config(cfg, patch):
    """Validate the entire update before mutating model and tracker settings."""
    if not isinstance(patch, dict):
        raise ValueError('Live tracking config must be a mapping')
    candidate = {**cfg, **{section: dict(cfg[section])
                           for section in LIVE_DEFAULTS}}
    if isinstance(cfg.get('oc_sort'), dict):
        candidate['oc_sort'] = dict(cfg['oc_sort'])
    for section, values in patch.items():
        if (section not in LIVE_DEFAULTS or not isinstance(values, dict)
                or values.keys() - LIVE_DEFAULTS[section].keys()):
            raise ValueError(f'Unsupported live config fields in {section}')
        candidate[section].update(values)
    validate_config(candidate)
    for section, values in patch.items():
        cfg[section].update(values)
