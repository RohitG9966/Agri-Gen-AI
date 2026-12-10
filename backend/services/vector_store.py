"""FAISS vector store with exact cosine similarity and disk persistence."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from langchain_core.embeddings import Embeddings

if TYPE_CHECKING:
    from langchain_community.vectorstores import FAISS
    from langchain_core.documents import Document

from services.embedding_service import normalize_vector


class _UnitNormalizedEmbeddings(Embeddings):
    """Adapter guaranteeing unit-normalized vectors for exact cosine inner product."""

    def __init__(self, inner: Embeddings) -> None:
        self._inner = inner

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = self._inner.embed_documents(texts)
        return [normalize_vector(list(vec)) for vec in vectors]

    def embed_query(self, text: str) -> list[float]:
        vec = self._inner.embed_query(text)
        return normalize_vector(list(vec))


class AgrigenVectorStore:
    """Persistent FAISS store backed by L2-normalized embeddings (cosine similarity)."""

    def __init__(
        self,
        *,
        index_dir: str | Path,
        embedding_service: Embeddings,
        embedding_model_name: str = "gemini-embedding-001",
    ) -> None:
        self.index_dir = Path(index_dir).resolve()
        self.raw_embedding_service = embedding_service
        self._embeddings = _UnitNormalizedEmbeddings(embedding_service)
        self.embedding_model_name = embedding_model_name
        self._store: FAISS | None = None
        self._manifest: dict[str, Any] = self._empty_manifest()

    def _empty_manifest(self) -> dict[str, Any]:
        return {
            "embedding_model": self.embedding_model_name,
            "dimension": None,
            "total_chunks": 0,
            "documents": {},
            "updated_at": None,
        }

    @property
    def manifest_path(self) -> Path:
        return self.index_dir / "store_manifest.json"

    def exists_on_disk(self) -> bool:
        return (self.index_dir / "index.faiss").is_file() and (
            self.index_dir / "index.pkl"
        ).is_file()

    def load(self) -> bool:
        """Load persisted FAISS index and manifest from disk if present."""
        if not self.exists_on_disk():
            self._store = None
            self._manifest = self._empty_manifest()
            return False

        from langchain_community.vectorstores import FAISS

        self._store = FAISS.load_local(
            str(self.index_dir),
            self._embeddings,
            allow_dangerous_deserialization=True,
        )
        if self.manifest_path.is_file():
            try:
                loaded = json.loads(self.manifest_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    self._manifest = loaded
            except (OSError, json.JSONDecodeError):
                self._manifest = self._empty_manifest()
        else:
            self._manifest = self._empty_manifest()
        return True

    def save(self) -> None:
        """Persist FAISS index and manifest to disk."""
        if self._store is None:
            return
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self._store.save_local(str(self.index_dir))
        self._manifest["updated_at"] = datetime.now(timezone.utc).isoformat()
        self.manifest_path.write_text(
            json.dumps(self._manifest, indent=2),
            encoding="utf-8",
        )

    def add_documents(
        self,
        chunks: list[Document],
        *,
        force_reindex: bool = False,
    ) -> dict[str, Any]:
        """Index new document chunks incrementally without losing existing chunks."""
        if force_reindex:
            self._store = None
            self._manifest = self._empty_manifest()
        elif self._store is None and self.exists_on_disk():
            self.load()

        if not chunks:
            return {
                "chunks_added": 0,
                "skipped_files": [],
                "total_chunks": self._manifest.get("total_chunks", 0),
                "total_documents": len(self._manifest.get("documents", {})),
            }

        existing_docs = self._manifest.get("documents", {})
        chunks_to_add: list[Document] = []
        skipped_files: set[str] = set()

        for chunk in chunks:
            meta = chunk.metadata
            rel_path = str(meta.get("relative_path") or meta.get("source") or "unknown")
            file_hash = str(meta.get("file_hash") or "")
            existing_entry = existing_docs.get(rel_path)

            if (
                not force_reindex
                and existing_entry
                and file_hash
                and existing_entry.get("file_hash") == file_hash
            ):
                skipped_files.add(rel_path)
                continue

            chunks_to_add.append(chunk)

        if not chunks_to_add:
            return {
                "chunks_added": 0,
                "skipped_files": sorted(skipped_files),
                "total_chunks": self._manifest.get("total_chunks", 0),
                "total_documents": len(existing_docs),
            }

        texts = [doc.page_content for doc in chunks_to_add]
        metadatas = [dict(doc.metadata) for doc in chunks_to_add]
        vectors = self._embeddings.embed_documents(texts)
        dim = len(vectors[0])

        existing_dim = self._manifest.get("dimension")
        if existing_dim is not None and existing_dim != dim:
            raise ValueError(
                f"Embedding dimension mismatch: existing index uses {existing_dim}, "
                f"new embeddings use {dim}. Use force_reindex=True to rebuild."
            )

        text_embeddings = list(zip(texts, vectors))
        if self._store is None:
            from langchain_community.vectorstores import FAISS
            from langchain_community.vectorstores.utils import DistanceStrategy

            self._store = FAISS.from_embeddings(
                text_embeddings=text_embeddings,
                embedding=self._embeddings,
                metadatas=metadatas,
                distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT,
            )
            self._manifest["dimension"] = dim
            self._manifest["embedding_model"] = self.embedding_model_name
        else:
            self._store.add_embeddings(
                text_embeddings=text_embeddings,
                metadatas=metadatas,
            )

        for doc in chunks_to_add:
            meta = doc.metadata
            rel_path = str(meta.get("relative_path") or meta.get("source") or "unknown")
            doc_record = existing_docs.setdefault(
                rel_path,
                {
                    "title": meta.get("title", rel_path),
                    "category": meta.get("category", "General Agriculture"),
                    "source": meta.get("source", rel_path),
                    "publication": meta.get("publication", ""),
                    "year": meta.get("year"),
                    "is_illustrative": bool(meta.get("is_illustrative", False)),
                    "file_hash": meta.get("file_hash", ""),
                    "chunk_count": 0,
                },
            )
            doc_record["file_hash"] = meta.get("file_hash", doc_record["file_hash"])
            doc_record["chunk_count"] = int(doc_record.get("chunk_count", 0)) + 1

        self._manifest["total_chunks"] = int(self._store.index.ntotal)
        self.save()

        return {
            "chunks_added": len(chunks_to_add),
            "skipped_files": sorted(skipped_files),
            "total_chunks": self._manifest["total_chunks"],
            "total_documents": len(existing_docs),
        }

    def similarity_search(
        self,
        query: str,
        *,
        top_k: int = 4,
        score_threshold: float = 0.0,
    ) -> tuple[list[dict[str, Any]], str]:
        """Search FAISS by cosine similarity and apply relevance threshold."""
        if self._store is None:
            loaded = self.load()
            if not loaded or self._store is None:
                return [], "knowledge_base_empty"

        if int(self._store.index.ntotal) == 0:
            return [], "knowledge_base_empty"

        raw_results = self._store.similarity_search_with_score(query, k=top_k)
        matched: list[dict[str, Any]] = []

        for doc, raw_score in raw_results:
            cosine_score = float(np.clip(float(raw_score), -1.0, 1.0))
            if cosine_score < score_threshold:
                continue

            meta = dict(doc.metadata)
            snippet = doc.page_content.strip()
            if len(snippet) > 360:
                snippet = snippet[:357].rstrip() + "..."

            matched.append(
                {
                    "title": meta.get("title", "Untitled Document"),
                    "category": meta.get("category", "General Agriculture"),
                    "source": meta.get("source", meta.get("relative_path", "Unknown")),
                    "publication": meta.get("publication", ""),
                    "year": meta.get("year"),
                    "is_illustrative": bool(meta.get("is_illustrative", False)),
                    "relative_path": meta.get("relative_path", ""),
                    "page": meta.get("page", 1),
                    "chunk_index": meta.get("chunk_index", 0),
                    "similarity_score": round(cosine_score, 4),
                    "snippet": snippet,
                    "content": doc.page_content.strip(),
                }
            )

        if not matched:
            return [], "no_relevant_context"

        return matched, "grounded"

    def get_status(self) -> dict[str, Any]:
        """Return persisted vector index status and indexed document summary."""
        if self._store is None and self.exists_on_disk():
            self.load()

        docs_map = self._manifest.get("documents", {})
        categories = sorted(
            {str(item.get("category", "General Agriculture")) for item in docs_map.values()}
        )
        index_ready = self._store is not None and int(self._store.index.ntotal) > 0

        return {
            "index_ready": index_ready,
            "index_path": str(self.index_dir),
            "embedding_model": self._manifest.get(
                "embedding_model", self.embedding_model_name
            ),
            "dimension": self._manifest.get("dimension"),
            "total_documents": len(docs_map),
            "total_chunks": int(self._store.index.ntotal) if self._store else 0,
            "categories": categories,
            "updated_at": self._manifest.get("updated_at"),
            "documents": [
                {
                    "relative_path": path,
                    "title": info.get("title"),
                    "category": info.get("category"),
                    "source": info.get("source"),
                    "publication": info.get("publication"),
                    "is_illustrative": bool(info.get("is_illustrative", False)),
                    "chunk_count": info.get("chunk_count", 0),
                }
                for path, info in sorted(docs_map.items())
            ],
        }
