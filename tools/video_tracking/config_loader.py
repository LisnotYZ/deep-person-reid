"""Read and validate the shared video tracking configuration."""
from pathlib import Path

import yaml

DEFAULT = Path(__file__).with_name('config.yaml')


def read_config(path):
    cfg = yaml.safe_load(path.read_text(encoding='utf-8'))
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
            if not 0 <= cfg[section][key] <= 1:
                raise ValueError(f'{section}.{key} must be in [0, 1]')
    if cfg['tracking']['lost_timeout'] < 0:
        raise ValueError('Negative lost_timeout')
    if cfg['detection']['input_size'] % 32:
        raise ValueError('YOLO input_size must be a multiple of 32')
    return cfg
