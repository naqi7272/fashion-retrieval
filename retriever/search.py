"""Part B: two-stage hybrid search.

Stage 1 runs over the whole corpus via ANN and fuses four cheap signals:

    score1 = w_g * sim(query_emb,        image_emb)      # global semantics
           + w_c * mean_i sim(subphrase_i, image_emb)    # compositional binding
           + w_t * sim(query_emb,        caption_emb)    # text-to-text, no modality gap
           + w_a * attribute_overlap(query, caption)     # exact lexical grounding

Stage 2 reranks only the top RERANK_POOL candidates with the BLIP ITM
cross-encoder:

    final = alpha * itm + (1 - alpha) * score1

Usage:
    python -m retriever.search "a red tie and a white shirt in a formal setting" --k 5
    python -m retriever.search "casual weekend outfit for a city walk" --no-rerank
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import List

import numpy as np

import config
from indexer.feature_extractor import FashionClipEncoder
from indexer.vector_store import VectorStore
from retriever.query_parser import attribute_overlap, parse_query


@dataclass
class SearchResult:
    path: str
    caption: str
    score: float
    stage1_score: float
    itm_score: float | None = None


class FashionRetriever:
    def __init__(self, use_reranker: bool = True):
        self.encoder = FashionClipEncoder()
        self.store = VectorStore()
        self.reranker = None
        if use_reranker:
            from retriever.reranker import BlipReranker  # lazy import, heavy model
            self.reranker = BlipReranker()

    def _stage1(self, query: str, pool: int) -> List[SearchResult]:
        parsed = parse_query(query)
        w = config.FUSION_WEIGHTS

        # one batched text-encoder pass: [full query, subphrase_1..n]
        texts = [query] + parsed.subphrases
        text_embs = self.encoder.embed_texts(texts)
        q_emb, sub_embs = text_embs[0], text_embs[1:]

        # ANN candidates by global image similarity
        res = self.store.query_images(q_emb, k=pool)
        ids = res["ids"][0]
        metas = res["metadatas"][0]
        global_sims = 1.0 - np.array(res["distances"][0])  # cosine distance -> similarity

        # compositional score: mean similarity over bound sub-phrases
        img_embs = self.store.get_image_embeddings(ids)
        comp_sims = (img_embs @ sub_embs.T).mean(axis=1) if len(sub_embs) else global_sims

        # caption-side score
        cap_embs = self.store.get_caption_embeddings(ids)
        cap_sims = cap_embs @ q_emb

        results = []
        for n, (id_, meta) in enumerate(zip(ids, metas)):
            attr = attribute_overlap(parsed, meta.get("caption", ""))
            s1 = (
                w["global"] * global_sims[n]
                + w["compositional"] * comp_sims[n]
                + w["caption"] * cap_sims[n]
                + w["attribute"] * attr
            )
            results.append(
                SearchResult(
                    path=meta["path"], caption=meta.get("caption", ""),
                    score=float(s1), stage1_score=float(s1),
                )
            )
        results.sort(key=lambda r: r.score, reverse=True)
        return results

    def _stage2(self, query: str, candidates: List[SearchResult]) -> List[SearchResult]:
        itm = self.reranker.score(query, [c.path for c in candidates])
        a = config.RERANK_ALPHA
        for c, p in zip(candidates, itm):
            c.itm_score = float(p)
            c.score = a * p + (1 - a) * c.stage1_score
        candidates.sort(key=lambda r: r.score, reverse=True)
        return candidates

    def search(self, query: str, k: int = config.TOP_K) -> List[SearchResult]:
        candidates = self._stage1(query, pool=config.CANDIDATE_POOL)
        if self.reranker:
            candidates = self._stage2(query, candidates[: config.RERANK_POOL])
        return candidates[:k]


def main():
    ap = argparse.ArgumentParser(description="Search the fashion index")
    ap.add_argument("query", type=str)
    ap.add_argument("--k", type=int, default=config.TOP_K)
    ap.add_argument("--no-rerank", action="store_true", help="skip stage-2 cross-encoder")
    args = ap.parse_args()

    retriever = FashionRetriever(use_reranker=not args.no_rerank)
    results = retriever.search(args.query, k=args.k)

    print(f"\nTop {args.k} for: {args.query!r}\n" + "-" * 60)
    for rank, r in enumerate(results, 1):
        itm = f"  itm={r.itm_score:.3f}" if r.itm_score is not None else ""
        print(f"{rank}. {r.path}  score={r.score:.3f}  s1={r.stage1_score:.3f}{itm}")
        if r.caption:
            print(f"   caption: {r.caption[:110]}")


if __name__ == "__main__":
    main()
