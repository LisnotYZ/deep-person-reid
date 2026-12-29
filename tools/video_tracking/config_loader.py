"""Read and validate the shared video tracking configuration."""
from pathlib import Path

import yaml

DEFAULT = Path(__file__).with_name('config.yaml')
LIVE_DEFAULTS = {
    'detection': {'confidence': .35, 'nms_iou': .45},
    'tracking': {'max_targets': 5, 'lost_timeout': 5.0},
    'reid': {'similarity_threshold': .65, 'recovery_threshold': .75,
             'occlusion_threshold': .40, 'extract_interval': 10},
}


def read_config(path):
    cfg = yaml.safe_load(path.read_text(encoding='utf-8'))
    return validate_config(cfg)


def validate_config(cfg):
    if not isinstance(cfg, dict):
        raise ValueError('Tracking config must be a mapping')
    for section in LIVE_DEFAULTS:
        if not isinstance(cfg.get(section), dict):
            raise ValueError(f'{section} must be a mapping')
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


def apply_live_config(cfg, patch):
    """Validate the entire update before mutating model and tracker settings."""
    if not isinstance(patch, dict):
        raise ValueError('Live tracking config must be a mapping')
    candidate = {**cfg, **{section: dict(cfg[section])
                           for section in LIVE_DEFAULTS}}
    for section, values in patch.items():
        if (section not in LIVE_DEFAULTS or not isinstance(values, dict)
                or values.keys() - LIVE_DEFAULTS[section].keys()):
            raise ValueError(f'Unsupported live config fields in {section}')
        candidate[section].update(values)
    validate_config(candidate)
    for section, values in patch.items():
        cfg[section].update(values)
