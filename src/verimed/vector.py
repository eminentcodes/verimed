from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

from .clinical import split_sentences
from .config import INDEX_DIR, Settings, settings


VECTORS_PATH = INDEX_DIR / "vectors.npy"
CHUNKS_PATH = INDEX_DIR / "chunks.json"
META_PATH = INDEX_DIR / "vector_meta.json"


@dataclass
class Chunk:
    source_id: str
    pubid: str | None
    text: str
    sentence_index: int
    n_sentences: int

    @property
    def is_conclusion(self) -> bool:
        return self.sentence_index >= max(0, self.n_sentences - 2)


@dataclass
class VectorHit:
    score: float
    chunk: Chunk


TOKEN_RE = re.compile(r"[a-z0-9]+")


def _hashed_vectors(texts: list[str], dim: int) -> np.ndarray:
    matrix = np.zeros((len(texts), dim), dtype=np.float32)
    for row, text in enumerate(texts):
        tokens = TOKEN_RE.findall(text.lower())
        grams = tokens + [
            f"{tokens[i]} {tokens[i + 1]}" for i in range(max(0, len(tokens) - 1))
        ]
        for token in grams:
            digest = hashlib.md5(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "little") % dim
            sign = 1.0 if digest[4] & 1 else -1.0
            matrix[row, index] += sign
        norm = np.linalg.norm(matrix[row])
        if norm:
            matrix[row] /= norm
    return matrix


class EmbeddingBackend:
    def __init__(self, model_name: str, dim: int) -> None:
        self.model_name = model_name
        self.dim = dim
        self._model = None
        self._failed = False

    def _load(self) -> None:
        if self._model is not None or self._failed:
            return
        try:
            from fastembed import TextEmbedding

            self._model = TextEmbedding(model_name=self.model_name)
        except Exception as exc:
            print(f"[vector] dense model unavailable ({exc}); using hashed lexical vectors")
            self._failed = True

    @property
    def name(self) -> str:
        return "hashed-lexical" if self._failed else f"fastembed:{self.model_name}"

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        self._load()
        if self._model is None:
            return _hashed_vectors(texts, self.dim)
        vectors = np.asarray(list(self._model.embed(texts)), dtype=np.float32)
        if vectors.shape[1] != self.dim:
            self.dim = int(vectors.shape[1])
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return vectors / norms


def _chunk_text(source_id: str, pubid: str | None, text: str) -> list[Chunk]:
    # One dense vector per source document. Sentence-level evidence selection happens
    # after retrieval so the baseline stays fast on CPU while using the full abstract.
    return [
        Chunk(
            source_id=source_id,
            pubid=pubid,
            text=text,
            sentence_index=0,
            n_sentences=1,
        )
    ]


class VectorIndex:
    def __init__(self, cfg: Settings | None = None) -> None:
        self.cfg = cfg or settings()
        self.backend = EmbeddingBackend(
            self.cfg.embedding_model, self.cfg.embedding_dim
        )
        self.matrix: np.ndarray | None = None
        self.chunks: list[Chunk] = []

    @property
    def backend_name(self) -> str:
        return self.backend.name

    @property
    def n_documents(self) -> int:
        return len({chunk.source_id for chunk in self.chunks})

    def build(self, documents: Iterable[tuple[str, str | None, str]]) -> None:
        chunks: list[Chunk] = []
        for source_id, pubid, text in documents:
            chunks.extend(_chunk_text(source_id, pubid, text))
        texts = [chunk.text for chunk in chunks]
        vectors = self._embed_in_batches(texts)
        self.chunks = chunks
        self.matrix = vectors
        self.save()

    def _embed_in_batches(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        rows: list[np.ndarray] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            rows.append(self.backend.embed(batch))
        if not rows:
            return np.zeros((0, self.cfg.embedding_dim), dtype=np.float32)
        return np.vstack(rows).astype(np.float32)

    def save(self) -> None:
        if self.matrix is None:
            return
        INDEX_DIR.mkdir(parents=True, exist_ok=True)
        np.save(VECTORS_PATH, self.matrix)
        CHUNKS_PATH.write_text(
            json.dumps([chunk.__dict__ for chunk in self.chunks], ensure_ascii=False),
            encoding="utf-8",
        )
        META_PATH.write_text(
            json.dumps(
                {
                    "backend": self.backend_name,
                    "model": self.cfg.embedding_model,
                    "dim": int(self.matrix.shape[1]),
                    "chunks": len(self.chunks),
                    "documents": self.n_documents,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    def load(self) -> "VectorIndex":
        if not (VECTORS_PATH.exists() and CHUNKS_PATH.exists()):
            return self
        self.matrix = np.load(VECTORS_PATH).astype(np.float32)
        raw = json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))
        self.chunks = [Chunk(**item) for item in raw]
        if META_PATH.exists():
            meta = json.loads(META_PATH.read_text(encoding="utf-8"))
            if meta.get("backend") == "hashed-lexical":
                self.backend._failed = True
        if self.matrix.shape[1] != self.backend.dim:
            self.backend.dim = int(self.matrix.shape[1])
        return self

    def search(self, query: str, k: int | None = None) -> list[VectorHit]:
        if self.matrix is None or not self.chunks:
            return []
        k = min(k or self.cfg.vector_top_k, len(self.chunks))
        vector = self.backend.embed([query])[0]
        scores = self.matrix @ vector
        if k <= 0:
            return []
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [
            VectorHit(score=float(scores[index]), chunk=self.chunks[int(index)])
            for index in top
        ]

    def add_document(self, source_id: str, pubid: str | None, text: str) -> None:
        self.remove_document(source_id)
        new_chunks = _chunk_text(source_id, pubid, text)
        if not new_chunks:
            return
        vectors = self._embed_in_batches([chunk.text for chunk in new_chunks])
        if self.matrix is None or self.matrix.size == 0:
            self.matrix = vectors
        else:
            self.matrix = np.vstack([self.matrix, vectors])
        self.chunks.extend(new_chunks)
        self.save()

    def remove_document(self, source_id: str) -> None:
        if not self.chunks:
            return
        keep = [index for index, chunk in enumerate(self.chunks) if chunk.source_id != source_id]
        if len(keep) == len(self.chunks):
            return
        self.chunks = [self.chunks[index] for index in keep]
        if self.matrix is not None:
            self.matrix = self.matrix[keep]

    def stats(self) -> dict[str, object]:
        meta = {
            "backend": self.backend_name,
            "documents": self.n_documents,
            "chunks": len(self.chunks),
        }
        if META_PATH.exists():
            try:
                meta.update(json.loads(META_PATH.read_text(encoding="utf-8")))
            except Exception:
                pass
        return meta

