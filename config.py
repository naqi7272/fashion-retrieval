"""
Central configuration for the Multimodal Fashion & Context Retrieval system.

All tunable knobs live here so the ML logic in indexer/ and retriever/
stays free of magic numbers.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
IMAGE_DIR = DATA_DIR / "images"          # put your dataset images here
INDEX_DIR = PROJECT_ROOT / "index_store" # ChromaDB persistence directory

# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
# FashionCLIP: CLIP ViT-B/32 fine-tuned on ~800k fashion product pairs.
# Substantially better than vanilla CLIP on garment/attribute vocabulary.
EMBED_MODEL = "patrickjohncyh/fashion-clip"

# BLIP captioner: used at INDEX time to generate a dense natural-language
# description of each image (garments + colors + scene). Captions are
# embedded and stored alongside the image embedding.
CAPTION_MODEL = "Salesforce/blip-image-captioning-large"

# BLIP ITM (image-text matching) cross-encoder: used at QUERY time to
# rerank the top candidates. Unlike CLIP's dual encoders, the ITM head
# jointly attends over image patches and query tokens, which is what
# fixes compositional failures ("red tie + white shirt" vs the swap).
RERANK_MODEL = "Salesforce/blip-itm-large-coco"

DEVICE = "cuda"  # falls back to cpu automatically if unavailable

# ---------------------------------------------------------------------------
# Indexing
# ---------------------------------------------------------------------------
COLLECTION_NAME = "fashion_images"
BATCH_SIZE = 32
CAPTION_PROMPTS = [
    "a photography of",                      # generic dense caption
    "the person is wearing",                 # garment-focused caption
]

# ---------------------------------------------------------------------------
# Retrieval / score fusion
# ---------------------------------------------------------------------------
# Stage 1: ANN candidate pool size fetched from the vector store
CANDIDATE_POOL = 100
# Stage 2: how many candidates get the (expensive) cross-encoder rerank
RERANK_POOL = 30
# Final results returned
TOP_K = 5

# Fusion weights for stage-1 scoring. Final stage-1 score:
#   w_global * sim(query, image_emb)
# + w_comp   * mean_i sim(subphrase_i, image_emb)
# + w_caption* sim(query, caption_emb)
# + w_attr   * lexical attribute overlap with stored caption/metadata
FUSION_WEIGHTS = {
    "global": 0.40,
    "compositional": 0.30,
    "caption": 0.20,
    "attribute": 0.10,
}

# Stage 2 blend: how much the ITM probability overrides the stage-1 score
RERANK_ALPHA = 0.65  # final = alpha * itm_score + (1 - alpha) * stage1_score
