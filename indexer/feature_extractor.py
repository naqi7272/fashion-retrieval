"""FashionCLIP encoder (patrickjohncyh/fashion-clip via HF CLIPModel).

Both embed_images() and embed_texts() return unit-normalised (N, D)
numpy arrays, so cosine similarity is just a dot product everywhere
downstream.
"""

from __future__ import annotations

from typing import List

import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

import config


class FashionClipEncoder:
    def __init__(self, model_name: str = config.EMBED_MODEL, device: str | None = None):
        self.device = device or (config.DEVICE if torch.cuda.is_available() else "cpu")
        self.model = CLIPModel.from_pretrained(model_name).to(self.device).eval()
        self.processor = CLIPProcessor.from_pretrained(model_name)

    @staticmethod
    def _features(out) -> torch.Tensor:
        # transformers < 5 returns the projected features as a tensor;
        # >= 5 returns a model output with them in pooler_output
        return out if torch.is_tensor(out) else out.pooler_output

    @torch.no_grad()
    def embed_images(self, image_paths: List[str], batch_size: int = config.BATCH_SIZE) -> np.ndarray:
        feats = []
        for i in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[i : i + batch_size]
            images = [Image.open(p).convert("RGB") for p in batch_paths]
            inputs = self.processor(images=images, return_tensors="pt").to(self.device)
            out = self._features(self.model.get_image_features(**inputs))
            out = out / out.norm(dim=-1, keepdim=True)
            feats.append(out.cpu().numpy())
        return np.concatenate(feats, axis=0)

    @torch.no_grad()
    def embed_texts(self, texts: List[str], batch_size: int = config.BATCH_SIZE) -> np.ndarray:
        feats = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            inputs = self.processor(
                text=batch, return_tensors="pt", padding=True, truncation=True
            ).to(self.device)
            out = self._features(self.model.get_text_features(**inputs))
            out = out / out.norm(dim=-1, keepdim=True)
            feats.append(out.cpu().numpy())
        return np.concatenate(feats, axis=0)
