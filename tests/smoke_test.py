"""Offline smoke test: runs the whole pipeline with fake models.

Replaces FashionCLIP / BLIP with deterministic stand-ins so the test
needs no GPU, no model downloads and finishes in seconds. It checks the
plumbing, not retrieval quality: indexing into Chroma, id alignment,
stage-1 fusion, stage-2 blending and the eval grid output.

    python -m tests.smoke_test
"""

from __future__ import annotations

import hashlib
import shutil
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

import config


def _unit_vec(seed: str, dim: int = 32) -> np.ndarray:
    h = hashlib.sha256(seed.encode()).digest()
    rng = np.random.default_rng(int.from_bytes(h[:8], "little"))
    v = rng.normal(size=dim)
    return v / np.linalg.norm(v)


class FakeEncoder:
    def __init__(self, *a, **kw):
        pass

    def embed_images(self, paths, batch_size=None):
        return np.stack([_unit_vec("img:" + Path(p).name) for p in paths])

    def embed_texts(self, texts, batch_size=None):
        return np.stack([_unit_vec("txt:" + t) for t in texts])


class FakeCaptioner:
    def __init__(self, *a, **kw):
        pass

    def caption(self, image_path):
        return f"a person wearing a red tie and a white shirt ({Path(image_path).name})"


class FakeReranker:
    def __init__(self, *a, **kw):
        pass

    def score(self, query, image_paths, batch_size=8):
        # deterministic pseudo-probabilities
        return [float(_unit_vec(query + p)[0] * 0.5 + 0.5) for p in image_paths]


def main():
    tmp = Path(tempfile.mkdtemp(prefix="fashion_smoke_"))
    img_dir = tmp / "images"
    img_dir.mkdir()
    rng = np.random.default_rng(0)
    for i in range(12):
        arr = rng.integers(0, 255, size=(64, 48, 3), dtype=np.uint8)
        Image.fromarray(arr).save(img_dir / f"img_{i:02d}.jpg")

    # point the index at a scratch dir and shrink the pools
    config.INDEX_DIR = tmp / "index_store"
    config.CANDIDATE_POOL, config.RERANK_POOL, config.TOP_K = 10, 5, 3

    import indexer.build_index as bi
    import retriever.search as rs

    bi.FashionClipEncoder = FakeEncoder
    bi.BlipCaptioner = FakeCaptioner
    rs.FashionClipEncoder = FakeEncoder

    bi.build_index(img_dir, limit=None, use_captions=True)

    retriever = rs.FashionRetriever(use_reranker=False)
    retriever.reranker = FakeReranker()

    results = retriever.search("a red tie and a white shirt in a formal setting", k=3)
    assert len(results) == 3, f"expected 3 results, got {len(results)}"
    assert all(r.itm_score is not None for r in results), "stage-2 did not run"
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True), "results not sorted by score"
    assert all("red tie" in r.caption for r in results), "caption metadata missing"

    # eval grid rendering
    from eval.run_eval_queries import save_grid

    out = tmp / "grid.png"
    save_grid("smoke query", results, out, k=3)
    assert out.exists() and out.stat().st_size > 0, "grid image not written"

    print("index count :", retriever.store.count())
    for rank, r in enumerate(results, 1):
        print(f"  {rank}. {Path(r.path).name}  score={r.score:.3f}  s1={r.stage1_score:.3f}")
    print("smoke test passed")
    shutil.rmtree(tmp)


if __name__ == "__main__":
    main()
