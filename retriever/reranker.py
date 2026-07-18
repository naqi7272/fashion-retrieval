"""BLIP image-text-matching cross-encoder for stage-2 reranking.

CLIP embeds image and text separately, so attribute binding is lost by
the time the two vectors meet. The BLIP ITM head instead cross-attends
query tokens over image patches and can actually check that the red
thing is the tie. Way too slow to run over the whole corpus, but cheap
enough for the top ~30 ANN candidates.
"""

from __future__ import annotations

from typing import List

import torch
from PIL import Image
from transformers import BlipForImageTextRetrieval, BlipProcessor

import config


class BlipReranker:
    def __init__(self, model_name: str = config.RERANK_MODEL, device: str | None = None):
        self.device = device or (config.DEVICE if torch.cuda.is_available() else "cpu")
        self.model = (
            BlipForImageTextRetrieval.from_pretrained(model_name).to(self.device).eval()
        )
        self.processor = BlipProcessor.from_pretrained(model_name)

    @torch.no_grad()
    def score(self, query: str, image_paths: List[str], batch_size: int = 8) -> List[float]:
        """Return P(match) for the query against each candidate image."""
        probs: List[float] = []
        for i in range(0, len(image_paths), batch_size):
            batch = image_paths[i : i + batch_size]
            images = [Image.open(p).convert("RGB") for p in batch]
            inputs = self.processor(
                images=images, text=[query] * len(images),
                return_tensors="pt", padding=True, truncation=True,
            ).to(self.device)
            out = self.model(**inputs, use_itm_head=True)
            p = torch.softmax(out.itm_score, dim=1)[:, 1]  # P(text matches image)
            probs.extend(p.cpu().tolist())
        return probs
