from __future__ import annotations

from collections import OrderedDict
import json
from typing import Any
import chromadb

from config.settings import Settings
from core.llm_client import GeminiClient
from memory.episodic_store import EpisodicStore
from memory.procedural_store import ProceduralStore
from memory.semantic_store import SemanticStore


class MemoryManager:
    def __init__(self, settings: Settings, llm: GeminiClient) -> None:
        self.settings = settings
        self.chroma_client = chromadb.PersistentClient(path=str(settings.chroma_dir))
        self.semantic = SemanticStore(settings, llm, self.chroma_client)
        self.episodic = EpisodicStore(settings, llm, self.chroma_client)
        self.procedural = ProceduralStore(settings, llm, self.chroma_client)
        self._embed_cache: OrderedDict[str, list[float]] = OrderedDict()
        self._profile_cache: tuple[float, dict[str, Any]] | None = None

    def get_cached_user_profile(self) -> dict[str, Any]:
        """Returns user_profile.json without re-reading disk unless modified."""
        path = self.settings.user_profile_path
        try:
            mtime = path.stat().st_mtime if path.exists() else -1.0
        except OSError:
            mtime = -1.0
        if self._profile_cache is not None and self._profile_cache[0] == mtime:
            return self._profile_cache[1]
        profile = self.settings.load_user_profile()
        try:
            mtime = path.stat().st_mtime if path.exists() else mtime
        except OSError:
            pass
        self._profile_cache = (mtime, profile)
        return profile

    def _get_query_embedding(self, query: str) -> list[float]:
        key = " ".join(query.lower().split())[:1000]
        cached = self._embed_cache.get(key)
        if cached is not None:
            self._embed_cache.move_to_end(key)
            return cached
        emb = self.semantic.llm.embed_text(query)
        self._embed_cache[key] = emb
        if len(self._embed_cache) > 64:
            self._embed_cache.popitem(last=False)
        return emb

    def build_context_bundle(self, query: str) -> dict[str, Any]:
        """Single-embedding pre-flight retrieval across all 3 memory tiers + user profile."""
        user_profile = self.get_cached_user_profile()
        has_records = (
            self.semantic.collection.count() > 0
            or self.episodic.collection.count() > 0
            or self.procedural.collection.count() > 0
        )
        query_emb = self._get_query_embedding(query) if has_records else None
        return {
            "user_profile": user_profile,
            "semantic_facts": self.semantic.retrieve(query, top_k=5, query_embedding=query_emb),
            "episodic_lessons": self.episodic.retrieve_lessons(query, top_k=4, query_embedding=query_emb),
            "procedural_skills": self.procedural.retrieve_skills(query, top_k=3, query_embedding=query_emb),
        }

    def format_context_for_prompt(self, bundle: dict[str, Any]) -> str:
        sections: list[str] = []
        sections.append("### USER PROFILE\n" + json.dumps(bundle["user_profile"], indent=2))

        if bundle["procedural_skills"]:
            skills_lines = []
            for s in bundle["procedural_skills"]:
                skills_lines.append(
                    f"- `{s['name']}` (sim={s['similarity']}): {s['description']} | "
                    f"Input schema: {json.dumps(s['input_schema'])}"
                )
            sections.append("### VERIFIED PROCEDURAL SKILLS (REUSE THESE FIRST)\n" + "\n".join(skills_lines))
        else:
            sections.append("### VERIFIED PROCEDURAL SKILLS\nNone matching yet.")

        if bundle["episodic_lessons"]:
            lesson_lines = [
                f"- (verified={l['fix_verified']}, sim={l['similarity']}) {l['text']}"
                for l in bundle["episodic_lessons"]
            ]
            sections.append("### PAST LESSONS LEARNED (DO NOT REPEAT THESE MISTAKES)\n" + "\n".join(lesson_lines))
        else:
            sections.append("### PAST LESSONS LEARNED\nNo prior mistakes recorded for similar tasks.")

        if bundle["semantic_facts"]:
            fact_lines = [
                f"- [{f['topic']}] {f['fact']} (conf={f['confidence']}, src={f['source_urls'] or f['source_type']})"
                for f in bundle["semantic_facts"]
            ]
            sections.append("### SEMANTIC MEMORY (LEARNED KNOWLEDGE & PERSONAL FACTS)\n" + "\n".join(fact_lines))
        else:
            sections.append("### SEMANTIC MEMORY\nNo stored facts matching this task yet.")

        return "\n\n".join(sections)
