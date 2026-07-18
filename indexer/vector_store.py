"""ChromaDB wrapper.

Chroma was picked deliberately over rolling our own ANN layer: it gives
HNSW search, metadata storage and on-disk persistence with almost no
setup. Two collections are kept, one for image embeddings and one for
caption embeddings, keyed by the same id and carrying the same
metadata {path, caption}.

Retrieval code only ever sees (ids, similarities, metadatas) through
this class, so swapping Chroma for Qdrant/Milvus/FAISS at larger scale
means changing this file only.
"""

from __future__ import annotations

from typing import Dict, List

import chromadb
import numpy as np

import config


class VectorStore:
    def __init__(self, persist_dir: str | None = None, name: str = config.COLLECTION_NAME):
        self.client = chromadb.PersistentClient(path=str(persist_dir or config.INDEX_DIR))
        # cosine space; embeddings are already unit-normalised
        self.images = self.client.get_or_create_collection(
            name=name, metadata={"hnsw:space": "cosine"}
        )
        self.captions = self.client.get_or_create_collection(
            name=f"{name}_captions", metadata={"hnsw:space": "cosine"}
        )

    def add(
        self,
        ids: List[str],
        image_embs: np.ndarray,
        caption_embs: np.ndarray,
        metadatas: List[Dict],
    ) -> None:
        # upsert so re-running the indexer over the same folder is harmless
        self.images.upsert(ids=ids, embeddings=image_embs.tolist(), metadatas=metadatas)
        self.captions.upsert(ids=ids, embeddings=caption_embs.tolist(), metadatas=metadatas)

    def query_images(self, query_emb: np.ndarray, k: int) -> Dict:
        return self.images.query(query_embeddings=[query_emb.tolist()], n_results=k)

    def _get_embeddings(self, collection, ids: List[str]) -> np.ndarray:
        res = collection.get(ids=ids, include=["embeddings"])
        # Chroma returns rows in arbitrary order; re-align to the requested ids
        order = {i: n for n, i in enumerate(res["ids"])}
        embs = np.array(res["embeddings"])
        return embs[[order[i] for i in ids]]

    def get_image_embeddings(self, ids: List[str]) -> np.ndarray:
        return self._get_embeddings(self.images, ids)

    def get_caption_embeddings(self, ids: List[str]) -> np.ndarray:
        return self._get_embeddings(self.captions, ids)

    def count(self) -> int:
        return self.images.count()
