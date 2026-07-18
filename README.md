# Multimodal Fashion & Context Retrieval

Natural-language image search over a fashion dataset that understands what a person is
wearing, where they are, and the overall style of the outfit. The motivating failure case:
for "a red tie and a white shirt in a formal setting", plain CLIP happily returns the
colour-swapped outfit. This system is built to get that right.

## How it works

**Index time (Part A):** every image gets a FashionCLIP image embedding plus a BLIP
caption; the caption is embedded with the same FashionCLIP text tower and stored in a
second ChromaDB collection, with the raw caption text kept as metadata.

**Query time (Part B):** the query is first parsed into bound sub-phrases
("a red tie", "a white shirt", "a formal setting"). Stage 1 fetches the top-100 ANN
candidates and fuses four signals:

```
score1 = 0.40 * sim(query, image)
       + 0.30 * mean_i sim(subphrase_i, image)
       + 0.20 * sim(query, caption)
       + 0.10 * attribute_overlap(query, caption)
```

Stage 2  reranks the top 30 with the BLIP-ITM cross-encoder and blends:
`final = 0.65 * itm + 0.35 * score1`.

Why each piece is there:

- **FashionCLIP**: CLIP fine-tuned on ~800k fashion pairs; much better garment and
  attribute vocabulary than vanilla CLIP.
- **Sub-phrase scoring**: CLIP text embeddings are nearly bag-of-words, so the full
  query can't tell "red tie + white shirt" from the swap. Scoring each bound phrase
  separately restores the binding.
- **Indexed BLIP captions**: a caption re-serialises "who wears what colour" as text.
  Query-vs-caption is a text-to-text comparison, which sidesteps CLIP's modality gap
  and gives exact lexical grounding for colours and context words.
- **BLIP-ITM rerank**: a cross-encoder that attends query tokens over image patches,
  the only component that can genuinely verify attribute–object binding. Runs on a
  fixed pool of 30, so its cost doesn't grow with the corpus.
- **ChromaDB**: embedded HNSW/cosine store with persistence and no ops burden; can be
  swapped for Qdrant/Milvus/FAISS-IVFPQ at 1M+ scale without touching retrieval code.

## Setup

```bash
pip install -r requirements.txt

# 1. Get data (~1,000 Fashionpedia images) (or drop your own images in data/images/)
python -m data.download_fashionpedia --n 1000

# 2. Build the index (Part A). First run downloads model weights (~2GB).
python -m indexer.build_index --image-dir data/images
#   fast CLIP-only index: add --no-captions

# 3. Search (Part B)
python -m retriever.search "a red tie and a white shirt in a formal setting" --k 5

# 4. Run the 5 official evaluation queries + save qualitative grids
python -m eval.run_eval_queries
```

GPU recommended: indexing 1,000 images with captions takes roughly 10–15 min on a T4.
CPU works too, just slower; for a quick smoke test use
`--limit 50` together with `--no-captions`.

## Repo layout

```
config.py                  # every tunable knob (models, fusion weights, pool sizes)
indexer/
  feature_extractor.py     # FashionCLIP image/text encoder
  captioner.py             # BLIP captioning (index-time enrichment)
  vector_store.py          # ChromaDB wrapper (image + caption collections)
  build_index.py           # Part A entry point
retriever/
  query_parser.py          # rule-based decomposition into bound sub-phrases
  reranker.py              # BLIP-ITM cross-encoder
  search.py                # Part B entry point, stage-1 fusion + stage-2 rerank
eval/
  run_eval_queries.py      # the 5 assignment queries, saves top-k image grids
data/
  download_fashionpedia.py # dataset helper
tests/
  smoke_test.py            # offline end-to-end test with fake models (no GPU needed)
```

To check the plumbing without downloading any model weights:

```bash
python -m tests.smoke_test
```

## Design notes

- **Modularity**: the ML code never touches storage details. `VectorStore` only exposes
  ids, similarities and metadata, so the DB is swappable without touching retrieval code.
- **Scalability**: stage 1 is a single ANN query (sub-linear via HNSW); everything
  expensive runs on a constant-size pool of 30, independent of corpus size.
- **Zero-shot**: there is no training anywhere in the pipeline, so unseen descriptions
  like "casual weekend outfit" still work through FashionCLIP's open vocabulary plus
  caption similarity.

See the accompanying PDF for the full approach comparison, tradeoffs, and future-work
plan.....