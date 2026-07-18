"""
Runs the five official evaluation queries from the assignment and saves
a qualitative result grid (top-k thumbnails per query) to eval/results/.

    python -m eval.run_eval_queries [--k 5] [--no-rerank]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

import config
from retriever.search import FashionRetriever

EVAL_QUERIES = [
    ("attribute_specific", "A person in a bright yellow raincoat"),
    ("contextual_place", "Professional business attire inside a modern office"),
    ("complex_semantic", "Someone wearing a blue shirt sitting on a park bench"),
    ("style_inference", "Casual weekend outfit for a city walk"),
    ("compositional", "A red tie and a white shirt in a formal setting"),
]


def save_grid(query: str, results, out_path: Path, k: int):
    fig, axes = plt.subplots(1, k, figsize=(3.2 * k, 4))
    if k == 1:
        axes = [axes]
    for ax, r in zip(axes, results):
        try:
            ax.imshow(Image.open(r.path).convert("RGB"))
        except Exception:
            pass
        ax.set_title(f"{r.score:.3f}", fontsize=9)
        ax.axis("off")
    fig.suptitle(query, fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=config.TOP_K)
    ap.add_argument("--no-rerank", action="store_true")
    args = ap.parse_args()

    out_dir = Path(__file__).parent / "results"
    out_dir.mkdir(exist_ok=True)

    retriever = FashionRetriever(use_reranker=not args.no_rerank)
    for slug, query in EVAL_QUERIES:
        results = retriever.search(query, k=args.k)
        print(f"\n=== {query} ===")
        for rank, r in enumerate(results, 1):
            print(f"  {rank}. {r.path}  score={r.score:.3f}")
        save_grid(query, results, out_dir / f"{slug}.png", args.k)
    print(f"\nQualitative grids saved to {out_dir}")


if __name__ == "__main__":
    main()
