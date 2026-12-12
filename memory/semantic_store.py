from __future__ import annotations

import time
import uuid
import chromadb

from config.settings import Settings
from core.llm_client import GeminiClient


class SemanticStore:
    DEDUP_DISTANCE_THRESHOLD = 0.08  # Cosine similarity >= 0.92

    def __init__(self, settings: Settings, llm: GeminiClient, chroma_client: chromadb.PersistentClient) -> None:
        self.settings = settings
        self.llm = llm
        self.collection = chroma_client.get_or_create_collection(
            name="semantic_knowledge",
            metadata={"hnsw:space": "cosine"},
        )

    def upsert_fact(
        self,
        *,
        fact: str,
        topic: str,
        source_type: str,
        source_urls: str = "",
        confidence: float = 0.9,
        ttl_days: int = 60,
        tags: list[str] | None = None,
    ) -> str:
        now_ts = int(time.time())
        expires_at = 0 if ttl_days <= 0 else now_ts + (ttl_days * 86400)
        embedding = self.llm.embed_text(fact)

        existing_id = self._find_near_duplicate(embedding)
        record_id = existing_id or f"sem_{uuid.uuid4().hex[:10]}"

        metadata = {
            "topic": topic.lower()[:64],
            "source_type": source_type,
            "source_urls": source_urls[:500],
            "confidence": float(confidence),
            "created_at_ts": now_ts,
            "last_accessed_ts": now_ts,
            "access_count": 1,
            "expires_at_ts": expires_at,
            "tags": ",".join(t.strip().lower() for t in (tags or []))[:200],
        }

        self.collection.upsert(
            ids=[record_id],
            documents=[fact],
            embeddings=[embedding],
            metadatas=[metadata],
        )
        return record_id

    def retrieve(self, query: str, top_k: int = 5, query_embedding: list[float] | None = None) -> list[dict]:
        count = self.collection.count()
        if count == 0:
            return []

        now_ts = int(time.time())
        query_emb = query_embedding if query_embedding is not None else self.llm.embed_text(query)
        raw = self.collection.query(
            query_embeddings=[query_emb],
            n_results=min(top_k * 2, count),
            include=["documents", "metadatas", "distances"],
        )

        results: list[dict] = []
        expired_ids: list[str] = []

        ids = raw["ids"][0]
        docs = raw["documents"][0]
        metas = raw["metadatas"][0]
        dists = raw["distances"][0]

        for doc_id, doc, meta, dist in zip(ids, docs, metas, dists):
            exp = int(meta.get("expires_at_ts", 0))
            if exp > 0 and exp < now_ts:
                expired_ids.append(doc_id)
                continue
            results.append(
                {
                    "id": doc_id,
                    "fact": doc,
                    "topic": meta.get("topic", ""),
                    "source_type": meta.get("source_type", ""),
                    "source_urls": meta.get("source_urls", ""),
                    "confidence": meta.get("confidence", 0.0),
                    "similarity": round(1.0 - float(dist), 3),
                }
            )
            if len(results) >= top_k:
                break

        if expired_ids:
            self.collection.delete(ids=expired_ids)

        return results

    def _find_near_duplicate(self, embedding: list[float]) -> str | None:
        if self.collection.count() == 0:
            return None
        res = self.collection.query(
            query_embeddings=[embedding],
            n_results=1,
            include=["distances"],
        )
        if res["ids"] and res["ids"][0] and float(res["distances"][0][0]) <= self.DEDUP_DISTANCE_THRESHOLD:
            return str(res["ids"][0][0])
        return None
