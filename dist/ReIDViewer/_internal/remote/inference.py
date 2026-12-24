"""Adapters for the local YOLOv5 training tree and torchreid."""
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]


class Models:
    def __init__(self, config, device):
        self.device = torch.device(device)
        self.det = config['detection']
        self.reid = config['reid']
        source = (ROOT / self.det['source']).resolve()
        if not (source / 'models/yolo.py').is_file():
            raise FileNotFoundError(f"YOLOv5 source missing: {source}")
        sys.path[:0] = [str(source), str(ROOT)]
        import ultralytics  # noqa: F401 - prevent YOLOv5 auto-install
        from utils.augmentations import letterbox
        from utils.general import non_max_suppression, scale_boxes
        from torchreid.models.osnet import osnet_x0_25

        self.letterbox = letterbox
        self.nms = non_max_suppression
        self.scale = scale_boxes
        # This trusted local YOLOv5 checkpoint stores a pickled model.
        checkpoint = torch.load(ROOT / self.det['weights'], map_location='cpu',
                                weights_only=False)
        net = checkpoint.get('ema') or checkpoint['model']
        self.yolo = net.float().eval().to(device)
        weights = torch.load(ROOT / self.reid['weights'], map_location='cpu',
                             weights_only=True)
        self.osnet = osnet_x0_25(num_classes=weights['classifier.weight'].size(0),
                                 pretrained=False)
        self.osnet.load_state_dict(weights, strict=True)
        self.osnet.eval().to(device)
        self.mean = torch.tensor([.485, .456, .406], device=device)[:, None, None]
        self.std = torch.tensor([.229, .224, .225], device=device)[:, None, None]
        self.batches = self.crops = 0

    def detect(self, frame):
        cfg = self.det
        img, ratio, pad = self.letterbox(frame, cfg['input_size'], auto=False)
        x = torch.from_numpy(img[:, :, ::-1].copy()).to(self.device)
        x = x.permute(2, 0, 1).unsqueeze(0).float() / 255
        pred = self.yolo(x)[0]
        det = self.nms(pred, cfg['confidence'], cfg['nms_iou'],
                       classes=[cfg['person_class']])[0]
        self.scale(img.shape[:2], det[:, :4], frame.shape, (ratio, pad))
        det = det[:, :5].cpu().numpy()
        return det[(det[:, 2] > det[:, 0]) & (det[:, 3] > det[:, 1])]

    def extract(self, frame, boxes):
        size = (self.reid['input_width'], self.reid['input_height'])
        crops = []
        for box in boxes:
            x, y = np.floor(box[:2]).astype(int)
            r, b = np.ceil(box[2:]).astype(int)
            crops.append(cv2.resize(frame[y:b, x:r], size))
        x = torch.from_numpy(np.stack(crops)[:, :, :, ::-1].copy())
        x = x.to(self.device).permute(0, 3, 1, 2).float() / 255
        self.batches += 1
        self.crops += len(crops)
        return self.osnet((x - self.mean) / self.std).cpu().numpy()
