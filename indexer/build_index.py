"""Part A: build the index.

For each image:
    1. FashionCLIP image embedding
    2. BLIP caption (skippable with --no-captions)
    3. FashionCLIP embedding of that caption
    4. persist everything into ChromaDB with metadata {path, caption}

Usage:
    python -m indexer.build_index --image-dir data/images [--limit 1000] [--no-captions]

Ids are stable (path relative to the image dir) and the store upserts,
so the indexer can be re-run over the same folder or resumed later.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from tqdm import tqdm

import config
from indexer.captioner import BlipCaptioner
from indexer.feature_extractor import FashionClipEncoder
from indexer.vector_store import VectorStore

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def discover_images(image_dir: Path, limit: int | None = None):
    paths = sorted(p for p in image_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTS)
    return paths[:limit] if limit else paths


def build_index(image_dir: Path, limit: int | None, use_captions: bool = True) -> None:
    paths = discover_images(image_dir, limit)
    if not paths:
        raise SystemExit(f"No images found under {image_dir}")
    print(f"Indexing {len(paths)} images from {image_dir}")

    encoder = FashionClipEncoder()
    captioner = BlipCaptioner() if use_captions else None
    store = VectorStore()

    bs = config.BATCH_SIZE
    for i in tqdm(range(0, len(paths), bs), desc="batches"):
        batch = paths[i : i + bs]
        ids = [str(p.relative_to(image_dir)) for p in batch]

        img_embs = encoder.embed_images([str(p) for p in batch])

        if captioner:
            captions = [captioner.caption(str(p)) for p in batch]
        else:
            captions = ["" for _ in batch]

        # with --no-captions there is no real text, embed a neutral stub so the
        # caption collection stays aligned with the image collection
        cap_embs = encoder.embed_texts([c if c else "a photo" for c in captions])

        metadatas = [{"path": str(p), "caption": c} for p, c in zip(batch, captions)]
        store.add(ids, img_embs, cap_embs, metadatas)

    print(f"Done. Collection now holds {store.count()} images at {config.INDEX_DIR}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Build the fashion retrieval index")
    ap.add_argument("--image-dir", type=Path, default=config.IMAGE_DIR)
    ap.add_argument("--limit", type=int, default=None, help="index only the first N images")
    ap.add_argument("--no-captions", action="store_true", help="skip BLIP captioning (faster)")
    args = ap.parse_args()
    build_index(args.image_dir, args.limit, use_captions=not args.no_captions)
