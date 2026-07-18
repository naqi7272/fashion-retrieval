"""BLIP captioning, used at index time.

A single CLIP vector loses the binding between attributes and objects
(who is wearing which colour). A dense caption like "a man in a white
shirt and red tie standing in an office" writes that binding back out
as text, so we generate one or two captions per image, embed them with
the same FashionCLIP text tower, and store both the raw text and the
embedding next to the image vector. Comparing the query against the
caption is text-to-text, which also avoids CLIP's modality gap.
"""

from __future__ import annotations

from typing import List

import torch
from PIL import Image
from transformers import BlipForConditionalGeneration, BlipProcessor

import config


class BlipCaptioner:
    def __init__(self, model_name: str = config.CAPTION_MODEL, device: str | None = None):
        self.device = device or (config.DEVICE if torch.cuda.is_available() else "cpu")
        self.model = (
            BlipForConditionalGeneration.from_pretrained(model_name).to(self.device).eval()
        )
        self.processor = BlipProcessor.from_pretrained(model_name)

    @torch.no_grad()
    def caption(self, image_path: str) -> str:
        """Generate one caption per prompt in config and join the unique ones."""
        image = Image.open(image_path).convert("RGB")
        parts: List[str] = []
        for prompt in config.CAPTION_PROMPTS:
            inputs = self.processor(image, text=prompt, return_tensors="pt").to(self.device)
            out = self.model.generate(**inputs, max_new_tokens=40)
            text = self.processor.decode(out[0], skip_special_tokens=True)
            parts.append(text.strip())
        # the two prompts often produce near-identical sentences, keep one copy
        seen, unique = set(), []
        for p in parts:
            key = p.lower()
            if key not in seen:
                seen.add(key)
                unique.append(p)
        return ". ".join(unique)
