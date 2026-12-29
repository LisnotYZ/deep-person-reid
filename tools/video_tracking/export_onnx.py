"""Export trusted local YOLOv5 and OSNet checkpoints to ONNX.

Run in an export environment with PyTorch, ONNX and the dependencies of
the chosen YOLOv5 checkout. Ultralytics can be supplied on PYTHONPATH.
"""
import argparse
import importlib.util
import os
import pickle
import sys
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

import onnx
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]


class CheckpointUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        # Linux training metadata can contain paths that Windows cannot open.
        if os.name == 'nt' and (module, name) == ('pathlib', 'PosixPath'):
            return PurePosixPath
        return super().find_class(module, name)


class CheckpointPickle:
    Unpickler = CheckpointUnpickler
    load = staticmethod(pickle.load)


class YoloPredictions(torch.nn.Module):
    """Expose the decoded predictions used by inference.py before NMS."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, images):
        return self.model(images)[0]


def load_yolo(source, weights):
    source = source.resolve()
    if not (source / 'models/yolo.py').is_file():
        raise FileNotFoundError(f'YOLOv5 source missing: {source}')
    os.environ['YOLOv5_AUTOINSTALL'] = 'false'
    os.environ['YOLO_AUTOINSTALL'] = 'false'
    os.environ['YOLO_ANALYTICS'] = 'false'
    # The checkout may try pip on ImportError regardless of AUTOINSTALL.
    import ultralytics

    if not getattr(ultralytics, '__version__', None):
        raise ImportError('A valid ultralytics package is required for export')
    sys.path.insert(0, str(source))
    try:
        checkpoint = torch.load(weights, map_location='cpu',
                                pickle_module=CheckpointPickle,
                                weights_only=False)
    finally:
        sys.path.remove(str(source))
    model = checkpoint.get('ema') or checkpoint['model']
    return YoloPredictions(model.float().eval()).eval()


def load_osnet(weights):
    path = ROOT / 'torchreid/models/osnet.py'
    spec = importlib.util.spec_from_file_location('export_osnet', path)
    osnet = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(osnet)
    state = torch.load(weights, map_location='cpu', weights_only=True)
    model = osnet.osnet_x0_25(
        num_classes=state['classifier.weight'].size(0), pretrained=False)
    model.load_state_dict(state, strict=True)
    return model.float().eval()


def export(model, sample, path, output_name, opset, dynamic_axes=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        exported = Path(tmp) / path.name
        with torch.no_grad():
            # Initialize YOLOv5's grids before tracing the static graph.
            model(sample)
            torch.onnx.export(
                model, sample, str(exported), input_names=['images'],
                output_names=[output_name], opset_version=opset,
                dynamic_axes=dynamic_axes, dynamo=False)
        onnx.checker.check_model(str(exported))
        exported.replace(path)
    print(f'Exported {path}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path,
                        default=Path(__file__).with_name('config.yaml'))
    parser.add_argument('--yolo-source', type=Path,
                        help='YOLOv5 checkout (overrides detection.source)')
    parser.add_argument('--det-output', type=Path,
                        default=ROOT / 'model/best.onnx')
    parser.add_argument('--reid-output', type=Path,
                        default=ROOT / 'model/osnet_x0_25_msmt17.onnx')
    parser.add_argument('--opset', type=int, default=17)
    args = parser.parse_args()
    if args.det_output.resolve() == args.reid_output.resolve():
        parser.error('The two ONNX output paths must be distinct')
    with args.config.open(encoding='utf-8') as config_file:
        config = yaml.safe_load(config_file)
    det = config['detection']
    reid = config['reid']
    source = args.yolo_source or ROOT / det['source']

    sys.dont_write_bytecode = True
    with TemporaryDirectory(dir=ROOT) as tmp:
        for key in ('YOLO_CONFIG_DIR', 'YOLOV5_CONFIG_DIR', 'MPLCONFIGDIR'):
            os.environ.setdefault(key, tmp)
        detector = load_yolo(source, ROOT / det['weights'])
        size = det['input_size']
        export(detector, torch.zeros(1, 3, size, size), args.det_output,
               'predictions', args.opset)
        osnet = load_osnet(ROOT / reid['weights'])
        sample = torch.zeros(1, 3, reid['input_height'], reid['input_width'])
        export(osnet, sample, args.reid_output, 'features', args.opset,
               {'images': {0: 'batch'}, 'features': {0: 'batch'}})


if __name__ == '__main__':
    main()
