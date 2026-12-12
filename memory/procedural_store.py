from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any
import chromadb

from config.settings import Settings
from core.llm_client import GeminiClient


class ProceduralStore:
    def __init__(self, settings: Settings, llm: GeminiClient, chroma_client: chromadb.PersistentClient) -> None:
        self.settings = settings
        self.llm = llm
        self.collection = chroma_client.get_or_create_collection(
            name="procedural_skills",
            metadata={"hnsw:space": "cosine"},
        )

    def _load_registry(self) -> dict[str, Any]:
        return json.loads(self.settings.skills_registry_path.read_text(encoding="utf-8"))

    def _save_registry(self, data: dict[str, Any]) -> None:
        self.settings.skills_registry_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    @staticmethod
    def sanitize_name(name: str) -> str:
        clean = re.sub(r"[^a-zA-Z0-9_]", "_", name.strip().lower())
        clean = re.sub(r"_+", "_", clean).strip("_")
        if not clean or clean[0].isdigit():
            clean = f"skill_{clean}"
        return clean[:50]

    def register_skill(
        self,
        *,
        name: str,
        description: str,
        python_code: str,
        input_schema: dict[str, Any],
        output_schema: dict[str, Any],
        dependencies: list[str],
        task_id: str,
    ) -> dict[str, Any]:
        safe_name = self.sanitize_name(name)
        registry = self._load_registry()
        existing = registry["skills"].get(safe_name)
        version = int(existing["version"]) + 1 if existing else 1
        skill_id = f"skill_{safe_name}_v{version}"

        skill_file = self.settings.generated_skills_dir / f"{safe_name}.py"
        skill_file.write_text(python_code, encoding="utf-8")

        now_ts = int(time.time())
        record = {
            "skill_id": skill_id,
            "name": safe_name,
            "version": version,
            "description": description,
            "file_path": str(skill_file.relative_to(self.settings.base_dir)),
            "entrypoint": "run",
            "input_schema": input_schema,
            "output_schema": output_schema,
            "dependencies": dependencies,
            "verified": True,
            "created_from_task_id": task_id,
            "success_count": 1,
            "failure_count": 0,
            "consecutive_failures": 0,
            "created_at_ts": now_ts,
            "last_used_ts": now_ts,
        }

        registry["skills"][safe_name] = record
        self._save_registry(registry)

        input_keys = ", ".join(input_schema.get("properties", {}).keys()) or "none"
        doc = f"{safe_name}: {description} | Inputs: {input_keys}"
        emb = self.llm.embed_text(doc)
        self.collection.upsert(
            ids=[safe_name],
            documents=[doc],
            embeddings=[emb],
            metadatas=[
                {
                    "name": safe_name,
                    "version": version,
                    "verified": True,
                    "success_count": 1,
                    "failure_count": 0,
                }
            ],
        )
        return record

    def get_skill(self, name: str) -> dict[str, Any] | None:
        registry = self._load_registry()
        return registry["skills"].get(name)

    def list_skills(self) -> list[dict[str, Any]]:
        registry = self._load_registry()
        return list(registry["skills"].values())

    def get_skill_file_path(self, name: str) -> Path | None:
        skill = self.get_skill(name)
        if not skill:
            return None
        return self.settings.base_dir / skill["file_path"]

    def retrieve_skills(self, query: str, top_k: int = 3, query_embedding: list[float] | None = None) -> list[dict[str, Any]]:
        count = self.collection.count()
        if count == 0:
            return []
        emb = query_embedding if query_embedding is not None else self.llm.embed_text(query)
        raw = self.collection.query(
            query_embeddings=[emb],
            n_results=min(top_k, count),
            where={"verified": True},
            include=["metadatas", "distances"],
        )
        registry = self._load_registry()
        matches: list[dict[str, Any]] = []
        if not raw["ids"] or not raw["ids"][0]:
            return []
        for skill_name, dist in zip(raw["ids"][0], raw["distances"][0]):
            rec = registry["skills"].get(skill_name)
            if rec and rec.get("verified", False):
                matches.append({**rec, "similarity": round(1.0 - float(dist), 3)})
        return matches

    def record_usage(self, name: str, succeeded: bool) -> None:
        registry = self._load_registry()
        rec = registry["skills"].get(name)
        if not rec:
            return
        rec["last_used_ts"] = int(time.time())
        if succeeded:
            rec["success_count"] = int(rec.get("success_count", 0)) + 1
            rec["consecutive_failures"] = 0
        else:
            rec["failure_count"] = int(rec.get("failure_count", 0)) + 1
            rec["consecutive_failures"] = int(rec.get("consecutive_failures", 0)) + 1
            if rec["consecutive_failures"] >= 2:
                rec["verified"] = False

        registry["skills"][name] = rec
        self._save_registry(registry)

        self.collection.update(
            ids=[name],
            metadatas=[
                {
                    "name": name,
                    "version": int(rec["version"]),
                    "verified": bool(rec["verified"]),
                    "success_count": int(rec["success_count"]),
                    "failure_count": int(rec["failure_count"]),
                }
            ],
        )
