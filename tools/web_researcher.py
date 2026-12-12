from __future__ import annotations

import re
import urllib.parse
from ddgs import DDGS
import trafilatura

from config.settings import Settings
from core.llm_client import GeminiClient
from core.state import BudgetTracker, DistilledKnowledge
from memory.semantic_store import SemanticStore


class WebResearcher:
    """Autonomous Web Researcher & Multi-Page Website Explorer (zero heavy browser RAM)."""

    HREF_RE = re.compile(r'href=["\'](https?://[^"\'#\s]+|/[^"\'#\s]+)["\']', re.IGNORECASE)

    def __init__(self, settings: Settings, llm: GeminiClient, semantic_store: SemanticStore) -> None:
        self.settings = settings
        self.llm = llm
        self.semantic = semantic_store

    def search_web(self, query: str, max_results: int = 4) -> list[dict[str, str]]:
        if self.settings.tavily_api_key:
            try:
                from tavily import TavilyClient

                client = TavilyClient(api_key=self.settings.tavily_api_key)
                resp = client.search(query=query, max_results=max_results)
                return [
                    {"title": r.get("title", ""), "url": r.get("url", ""), "snippet": r.get("content", "")}
                    for r in resp.get("results", [])
                ]
            except Exception:
                pass

        results: list[dict[str, str]] = []
        try:
            with DDGS() as ddgs:
                for item in ddgs.text(query, max_results=max_results):
                    results.append(
                        {
                            "title": str(item.get("title", "")),
                            "url": str(item.get("href", item.get("url", ""))),
                            "snippet": str(item.get("body", item.get("snippet", ""))),
                        }
                    )
        except Exception as exc:
            results.append({"title": "Search Error", "url": "", "snippet": str(exc)})
        return results

    def fetch_raw_and_clean(self, url: str, max_chars: int = 4500) -> tuple[str, str]:
        if not url.startswith(("http://", "https://")):
            return "", ""
        try:
            downloaded = trafilatura.fetch_url(url)
            if not downloaded:
                return "", ""
            extracted = trafilatura.extract(
                downloaded,
                include_comments=False,
                include_tables=True,
                no_fallback=False,
            )
            return downloaded, (extracted or "")[:max_chars]
        except Exception:
            return "", ""

    def fetch_and_clean(self, url: str, max_chars: int = 4500) -> str:
        _, cleaned = self.fetch_raw_and_clean(url, max_chars=max_chars)
        return cleaned

    def _discover_relevant_links(self, base_url: str, html: str, topic_keywords: set[str], limit: int = 4) -> list[str]:
        parsed_base = urllib.parse.urlparse(base_url)
        candidates: list[tuple[int, str]] = []
        seen: set[str] = {base_url}

        for raw_href in self.HREF_RE.findall(html):
            abs_url = urllib.parse.urljoin(base_url, raw_href)
            p = urllib.parse.urlparse(abs_url)
            if p.scheme not in ("http", "https"):
                continue
            if any(abs_url.lower().endswith(ext) for ext in (".png", ".jpg", ".jpeg", ".gif", ".svg", ".css", ".js", ".ico", ".pdf", ".zip")):
                continue
            if abs_url in seen:
                continue
            seen.add(abs_url)

            score = 1 if p.netloc == parsed_base.netloc else 0
            low_url = abs_url.lower()
            for kw in topic_keywords:
                if len(kw) >= 3 and kw in low_url:
                    score += 3
            if score > 0:
                candidates.append((score, abs_url))

        candidates.sort(key=lambda pair: pair[0], reverse=True)
        return [u for _, u in candidates[:limit]]

    def explore_website_and_learn(
        self,
        *,
        start_url_or_topic: str,
        goal: str,
        max_pages: int = 4,
        budget: BudgetTracker | None = None,
    ) -> str:
        if budget is None:
            budget = BudgetTracker(max_tokens=25000, max_cost_usd=0.12)

        target = start_url_or_topic.strip()
        queue_urls: list[str] = []
        if target.startswith(("http://", "https://")):
            queue_urls.append(target)
        elif "." in target and " " not in target:
            queue_urls.append("https://" + target)
        else:
            hits = self.search_web(target, max_results=3)
            queue_urls.extend(h["url"] for h in hits if h.get("url"))

        if not queue_urls:
            return f"Could not find any reachable website for '{start_url_or_topic}'."

        keywords = set(re.findall(r"[a-zA-Z0-9]{3,}", f"{target} {goal}".lower()))
        visited: set[str] = set()
        pages_read: list[dict[str, str]] = []
        cap = max(1, min(int(max_pages), 5))

        while queue_urls and len(pages_read) < cap:
            url = queue_urls.pop(0)
            if url in visited:
                continue
            visited.add(url)
            self.llm._emit(f"[Web Explorer] Exploring page {len(pages_read)+1}/{cap}: {url}")
            raw_html, clean_text = self.fetch_raw_and_clean(url, max_chars=3800)
            if len(clean_text) >= 140:
                pages_read.append({"url": url, "content": clean_text})
                if len(pages_read) < cap and raw_html:
                    next_links = self._discover_relevant_links(url, raw_html, keywords, limit=3)
                    for nl in next_links:
                        if nl not in visited and nl not in queue_urls:
                            queue_urls.append(nl)

        if not pages_read:
            return f"Visited {len(visited)} URL(s), but the pages blocked automated extraction or had no readable text."

        corpus = "\n\n---\n\n".join(f"PAGE {i+1} ({p['url']}):\n{p['content']}" for i, p in enumerate(pages_read))
        all_urls = ", ".join(p["url"] for p in pages_read)

        distilled = self.llm.generate_structured(
            model=self.settings.critic_model,
            system_prompt=(
                "You are Carbon's Autonomous Web Learning Engine. You just explored multiple web pages on your own. "
                "Extract the highest-value, concrete, verified facts and write a clear structured briefing for the user."
            ),
            user_prompt=f"EXPLORATION GOAL: {goal}\n\nEXPLORED PAGES:\n{corpus}",
            response_schema=DistilledKnowledge,
            budget=budget,
            temperature=0.1,
        )

        stored = 0
        for item in distilled.verified_facts:
            if item.confidence >= 0.65:
                self.semantic.upsert_fact(
                    fact=item.fact,
                    topic=item.topic,
                    source_type="web_verified",
                    source_urls=all_urls,
                    confidence=item.confidence,
                    ttl_days=item.ttl_days,
                    tags=["web_explorer"] + item.tags,
                )
                stored += 1

        visited_list = "\n".join(f"  - {p['url']}" for p in pages_read)
        return (
            f"Autonomously explored {len(pages_read)} page(s) and permanently learned {stored} verified facts:\n"
            f"{visited_list}\n\n"
            f"LEARNED BRIEFING:\n{distilled.summary}"
        )

    def research_and_learn(
        self,
        *,
        queries: list[str],
        goal: str,
        budget: BudgetTracker,
    ) -> str:
        gathered_sources: list[dict[str, str]] = []
        seen_urls: set[str] = set()

        for query in queries[:3]:
            hits = self.search_web(query, max_results=3)
            for hit in hits:
                url = hit.get("url", "")
                if not url or url in seen_urls:
                    continue
                seen_urls.add(url)
                body = self.fetch_and_clean(url)
                content = body if len(body) > 150 else hit.get("snippet", "")
                if content:
                    gathered_sources.append(
                        {"query": query, "title": hit.get("title", ""), "url": url, "content": content}
                    )
                if len(gathered_sources) >= 4:
                    break

        if not gathered_sources:
            return "Web research returned no readable pages."

        corpus_blocks = [
            f"SOURCE {i+1}: {s['title']} ({s['url']})\n{s['content']}"
            for i, s in enumerate(gathered_sources)
        ]
        source_urls_joined = ", ".join(s["url"] for s in gathered_sources)

        distilled = self.llm.generate_structured(
            model=self.settings.critic_model,
            system_prompt=(
                "You are a rigorous Research Verifier. Analyze the provided web excerpts, discard ads/noise, "
                "cross-check claims across sources, and extract ONLY verifiable, concrete facts relevant to the user's goal. "
                "Assign lower confidence (<0.7) if only one weak source makes a claim."
            ),
            user_prompt=f"USER GOAL: {goal}\n\nWEB EXCERPTS:\n" + "\n\n---\n\n".join(corpus_blocks),
            response_schema=DistilledKnowledge,
            budget=budget,
            temperature=0.1,
        )

        stored_count = 0
        for item in distilled.verified_facts:
            if item.confidence >= 0.65:
                self.semantic.upsert_fact(
                    fact=item.fact,
                    topic=item.topic,
                    source_type="web_verified",
                    source_urls=source_urls_joined,
                    confidence=item.confidence,
                    ttl_days=item.ttl_days,
                    tags=item.tags,
                )
                stored_count += 1

        return f"Researched {len(gathered_sources)} sources, stored {stored_count} verified facts.\nSummary: {distilled.summary}"
