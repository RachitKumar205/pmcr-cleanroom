"""Encoder (spec §1): torchvision DeepLabV3 ResNet-101 stride-8 dilated backbone + COCO ASPP, segmentation
and auxiliary classifiers discarded, then a fresh bias-free 256->256 1x1 projection (Kaiming normal,
fan-in, ReLU gain) and ReLU. 3x256x256 -> 256x32x32. The COCO checkpoint is used only after its full
SHA-256 matches; any missing/unexpected key outside the discarded heads is an error.
"""
import hashlib
import os

import torch
import torch.nn as nn
import torchvision
from torchvision.models.segmentation import deeplabv3_resnet101

COCO_FILE = "deeplabv3_resnet101_coco-586e9e4e.pth"
COCO_SHA256 = "586e9e4e203fcbf17e1ad45533d8d33ab133fc762bf03101c5dd743995c08c0d"
DISCARDED = ("classifier.1.", "classifier.2.", "classifier.3.", "classifier.4.", "aux_classifier.")


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def coco_path():
    return os.path.join(os.environ.get("TORCH_HOME", os.path.expanduser("~/.cache/torch")), "hub", "checkpoints", COCO_FILE)


class Encoder(nn.Module):
    def __init__(self, coco=True, ckpt=None, dim=256):
        super().__init__()
        net = deeplabv3_resnet101(weights=None, weights_backbone=None, aux_loss=True, num_classes=21)
        self.receipt = {"torchvision": torchvision.__version__, "torch": torch.__version__, "coco": None}
        if coco:
            path = ckpt or coco_path()
            digest = sha256(path)
            if digest != COCO_SHA256:
                raise RuntimeError(f"COCO checkpoint {path} has SHA-256 {digest}, expected {COCO_SHA256}")
            sd = torch.load(path, map_location="cpu", weights_only=True)
            res = net.load_state_dict(sd, strict=False)
            bad = [k for k in list(res.missing_keys) + list(res.unexpected_keys) if not k.startswith(DISCARDED)]
            if bad:
                raise RuntimeError(f"COCO load mismatch outside discarded heads: {bad[:10]}")
            self.receipt["coco"] = {"file": os.path.basename(path), "sha256": digest}
        self.backbone = net.backbone   # returns {"out": layer4, "aux": layer3}; only "out" is used
        self.aspp = net.classifier[0]  # type: ignore[index]
        self.proj = nn.Conv2d(256, dim, 1, bias=False)
        nn.init.kaiming_normal_(self.proj.weight, mode="fan_in", nonlinearity="relu")
        self.act = nn.ReLU()

    def forward(self, x):
        return self.act(self.proj(self.aspp(self.backbone(x)["out"])))
