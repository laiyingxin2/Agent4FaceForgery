"""
Inference wrapper for the Xception detector used as s_disc in ARS (Eq. 4).
Produces a per-image p_fake ∈ [0, 1].
"""
from typing import List, Optional, Union

import torch
from PIL import Image
from torchvision import transforms

from .xception import load_detector


class XceptionScorer:
    def __init__(self, ckpt: Optional[str] = None, device: str = "cuda", img_size: int = 299):
        self.device = device
        self.model = load_detector(ckpt, device=device)
        self.tf = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])

    @torch.inference_mode()
    def score(self, images: Union[Image.Image, List[Image.Image]]) -> List[float]:
        if isinstance(images, Image.Image):
            images = [images]
        x = torch.stack([self.tf(im.convert("RGB")) for im in images]).to(self.device)
        logits = self.model(x)
        probs = torch.sigmoid(logits).float().cpu().tolist()
        return probs

    def score_one(self, image: Image.Image) -> float:
        return self.score([image])[0]
