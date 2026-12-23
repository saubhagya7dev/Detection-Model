"""Shared checkpoint architecture and preprocessing for training, desktop and CLI."""

import cv2
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import mobilenet_v2
from torchvision.ops import batched_nms, box_convert, nms

from .infrared import render_ir
from .paths import RUN

CLASSES = ("AIRPLANE", "BIRD", "DRONE", "HELICOPTER")
SIZES = {"IR": 256, "V": 416}
ANCHORS = torch.tensor([[0.035, 0.035], [0.09, 0.065], [0.2, 0.15], [0.4, 0.3]])


class Detector(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        base = mobilenet_v2()
        if pretrained:
            base.load_state_dict(torch.load(RUN / "mobilenet.pth", weights_only=True))
        self.encoder = base.features[:14].requires_grad_(False)
        self.head = nn.Sequential(
            nn.Conv2d(96, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.1),
            nn.Conv2d(128, len(ANCHORS) * 9, 1),
        )
        with torch.no_grad():
            self.head[-1].bias[4::9] = -4

    def forward(self, x):
        return self.predict_features(self.encoder(x))

    def predict_features(self, features):
        z = self.head(features)
        b, _, h, w = z.shape
        return z.view(b, -1, 9, h, w).permute(0, 1, 3, 4, 2)


def transform(frame, size):
    frame = render_ir(frame)
    rgb = cv2.resize(frame, (size, size))[:, :, ::-1].copy()
    x = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255
    return (x - torch.tensor([0.485, 0.456, 0.406])[:, None, None]) / torch.tensor(
        [0.229, 0.224, 0.225]
    )[:, None, None]


def loss(pred, targets, image_indices=None, *, negative_weight=0.1):
    """By default each image has one target. Packed boxes supply their image indices."""
    n = pred.size(2)
    anchors = ANCHORS.to(pred)
    valid = targets[:, 2] > 0
    obj = torch.zeros_like(pred[..., 4])
    extra = 0
    if valid.any():
        xy = targets[valid, :2] * n
        wh = targets[valid, 2:4]
        inter = torch.minimum(wh[:, None], anchors).prod(-1)
        a = (inter / (wh.prod(-1, keepdim=True) + anchors.prod(-1) - inter)).argmax(1)
        x, y = xy.long().T
        batch = valid.nonzero().flatten() if image_indices is None else image_indices[valid]
        idx = (batch, a, y, x)
        obj[idx] = 1
        p = pred[idx]
        extra = 5 * (
            F.mse_loss(p[:, :2].sigmoid(), xy.frac())
            + F.smooth_l1_loss(p[:, 2:4], (wh / anchors[a]).log())
        )
        extra += F.cross_entropy(p[:, 5:], targets[valid, 4].long(), label_smoothing=0.04)
    conf = F.binary_cross_entropy_with_logits(pred[..., 4], obj, reduction="none")
    return extra + (conf * torch.where(obj.bool(), 2.0, negative_weight)).sum() / len(pred)


def decode(p, threshold, *, legacy=False):
    n = p.size(1)
    grid = torch.arange(n, device=p.device)
    xy = (torch.stack(torch.meshgrid(grid, grid, indexing="xy"), -1) + p[..., :2].sigmoid()) / n
    wh = p[..., 2:4].clamp(-6, 6).exp() * ANCHORS.to(p)[:, None, None]
    prob, cls = p[..., 5:].softmax(-1).max(-1)
    scores = prob * p[..., 4].sigmoid()
    mask = scores >= threshold
    boxes = box_convert(torch.cat((xy, wh), -1)[mask], "cxcywh", "xyxy").clamp(0, 1)
    scores, cls = scores[mask], cls[mask]
    keep = batched_nms(boxes, scores, cls, 0.45) if legacy else nms(boxes, scores, 0.3)
    return boxes[keep], scores[keep], cls[keep]


def inference_model(checkpoint, device):
    """Fuse adjacent Conv/BN pairs only after loading trained running statistics."""
    model = Detector().eval()
    model.load_state_dict(checkpoint["state"])
    for block in list(model.modules()):
        if isinstance(block, nn.Sequential):
            for i in range(len(block) - 1):
                if isinstance(block[i], nn.Conv2d) and isinstance(block[i + 1], nn.BatchNorm2d):
                    block[i] = nn.utils.fuse_conv_bn_eval(block[i], block[i + 1])
                    block[i + 1] = nn.Identity()
    return model.to(device=device, memory_format=torch.channels_last)


@torch.inference_mode()
def predictions(model, frame, sensor, threshold):
    x = transform(frame, SIZES[sensor])[None].to(
        device=next(model.parameters()).device, memory_format=torch.channels_last
    )
    boxes, conf, cls = decode(model(x)[0], threshold)
    h, w = frame.shape[:2]
    pixels = (boxes.cpu() * torch.tensor([w, h, w, h])).int().tolist()
    return [
        {"xyxy": box, "score": score, "label": CLASSES[c]}
        for box, score, c in zip(pixels, conf.tolist(), cls.tolist())
    ]
