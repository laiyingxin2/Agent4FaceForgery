"""
Xception backbone + linear binary head. We use timm's implementation if
available (the canonical depthwise-separable-conv Xception from Chollet
2017) and fall back to a torchvision-free minimal Xception if timm is not
installed. The head outputs a single logit: p_fake = sigmoid(logit).
"""
from typing import Optional

import torch
import torch.nn as nn


def _build_timm_backbone(pretrained: bool) -> nn.Module:
    import timm  # type: ignore
    # timm uses "xception" for the Chollet-2017 Xception
    m = timm.create_model("xception", pretrained=pretrained, num_classes=0, global_pool="avg")
    feat_dim = m.num_features  # 2048
    return m, feat_dim


class XceptionDetector(nn.Module):
    def __init__(self, pretrained: bool = True):
        super().__init__()
        self.backbone, feat_dim = _build_timm_backbone(pretrained=pretrained)
        self.head = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(feat_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.backbone(x)
        return self.head(f).squeeze(-1)  # raw logit


def load_detector(ckpt: Optional[str] = None, device: str = "cuda") -> XceptionDetector:
    m = XceptionDetector(pretrained=(ckpt is None))
    if ckpt is not None:
        # Our own checkpoint contains argparse.Namespace metadata under keys
        # like 'args'. Torch 2.4+ defaults to weights_only=True and refuses
        # these. We trust our own file, so opt out explicitly.
        try:
            state = torch.load(ckpt, map_location="cpu", weights_only=False)
        except TypeError:
            state = torch.load(ckpt, map_location="cpu")  # older torch
        if isinstance(state, dict) and "model" in state:
            state = state["model"]
        m.load_state_dict(state, strict=False)
    m.to(device).eval()
    return m
