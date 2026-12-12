from __future__ import annotations

import hashlib
import io
import json
import re
import threading
import time
import wave
from typing import Callable, Type, TypeVar

import numpy as np
from google import genai
from google.genai import types
from pydantic import BaseModel

from config.settings import Settings
from core.state import BudgetTracker

T = TypeVar("T", bound=BaseModel)


class TaskCancelledError(Exception):
    """Raised immediately when the user clicks STOP / PAUSE while Carbon is thinking."""


class GeminiClient:
    """
    Carbon Mark-5 Cloud High-IQ Multi-Model Cascade (Kimi & GLM hard-blocked):
      - Instant Chat Brain:   Groq gpt-oss-20b / qwen3.8-27b / gpt-oss-120b -> Nemotron Bolt -> Gemini 3.5 Flash-Lite / 3.8 Flash
      - Smart Everyday Brain: Gemini 3.5 Flash-Lite / 3.8 Flash -> Nemotron Lightning/Bolt -> Groq
      - Hard / Coding Brain:  Nemotron 3.5 Super -> Gemini 4 Hydrogen -> Gemini 3.8 Flash -> Nemotron Lightning -> Bolt
      - Cloud STT:            Groq Whisper Large v3 Turbo -> Whisper Large v3 -> Gemini 3.5 Transcribe -> Gemini 3.5 Flash-Lite
    """

    STT_HALLUCINATIONS = {
        "thank you", "thank you.", "thanks for watching", "thanks for watching.",
        "you", "you.", "bye", "bye.", "mbc", "subtitles by", "amara.org",
        "...", ".", ",", "okay.", "ok.", "uh", "um",
    }

    def __init__(self, settings: Settings, on_log: Callable[[str], None] | None = None) -> None:
        self.settings = settings
        self.on_log = on_log
        self.timeout_sec = int(getattr(settings, "request_timeout_sec", 28))

        self.client = None
        if settings.gemini_api_key.strip():
            self.client = genai.Client(
                api_key=settings.gemini_api_key.strip(),
                http_options=types.HttpOptions(timeout=self.timeout_sec * 1000),
            )

        self.nvidia_client = None
        self.groq_client = None

        try:
            from openai import OpenAI
        except ImportError:
            OpenAI = None

        if OpenAI is not None and settings.nvidia_api_key.strip() and settings.planner_provider in ("hybrid", "nvidia"):
            self.nvidia_client = OpenAI(
                base_url=settings.nvidia_base_url,
                api_key=settings.nvidia_api_key.strip(),
                timeout=float(self.timeout_sec),
                max_retries=0,
            )

        if OpenAI is not None and settings.groq_api_key.strip():
            self.groq_client = OpenAI(
                base_url=settings.groq_base_url,
                api_key=settings.groq_api_key.strip(),
                timeout=20.0,
                max_retries=0,
            )

    @property
    def has_any_provider(self) -> bool:
        return any(c is not None for c in (self.client, self.groq_client, self.nvidia_client))

    def _emit(self, message: str) -> None:
        print(message, flush=True)
        if self.on_log:
            try:
                self.on_log(message)
            except Exception:
                pass

    @staticmethod
    def _unwrap_model(obj: object, response_schema: Type[T]) -> T:
        while isinstance(obj, tuple) and len(obj) > 0:
            obj = obj[0]
        if isinstance(obj, response_schema):
            return obj
        if isinstance(obj, dict):
            return response_schema.model_validate(obj)
        raise TypeError(f"Expected {response_schema.__name__}, got {type(obj).__name__}: {obj!r}")

    @staticmethod
    def _split_models(csv_str: str) -> list[str]:
        bad_prefixes = ("moonshotai/kimi", "z-ai/glm")
        out: list[str] = []
        for m in csv_str.split(","):
            clean = m.strip()
            if clean and not clean.lower().startswith(bad_prefixes):
                out.append(clean)
        return out

    def _build_candidate_chain(self, requested_model: str) -> list[tuple[str, str]]:
        chain: list[tuple[str, str]] = []
        seen: set[tuple[str, str]] = set()

        def add(provider: str, model_id: str) -> None:
            if not model_id or model_id.lower().startswith(("moonshotai/kimi", "z-ai/glm")):
                return
            if provider == "gemini" and self.client is None:
                return
            if provider == "nvidia" and self.nvidia_client is None:
                return
            if provider == "groq" and self.groq_client is None:
                return
            key = (provider, model_id)
            if key not in seen:
                seen.add(key)
                chain.append(key)

        nv_fast_raw = self._split_models(self.settings.nvidia_fast_models)
        nv_fast = [m for m in nv_fast_raw if "bolt" in m.lower()] + [m for m in nv_fast_raw if "bolt" not in m.lower()]
        gem_fast = self._split_models(self.settings.gemini_fast_models)
        fast_brain = getattr(self.settings, "fast_brain_model", "gemini-3.5-flash-lite")
        is_hard_call = requested_model == self.settings.planner_model and requested_model != fast_brain

        if is_hard_call:
            if self.settings.planner_provider in ("hybrid", "nvidia"):
                nv_main = self.settings.nvidia_planner_model
                if nv_main.lower().startswith(("moonshotai/kimi", "z-ai/glm")):
                    nv_main = "nvidia/nemotron-3.5-super-vl-120b-a12b"
                add("nvidia", nv_main)
            add("gemini", self.settings.planner_model)
            add("gemini", fast_brain)
            add("groq", "openai/gpt-oss-120b")
            for m in nv_fast:
                add("nvidia", m)
            for m in gem_fast:
                add("gemini", m)
            add("groq", "openai/gpt-oss-20b")
        else:
            add("gemini", requested_model)
            add("gemini", fast_brain)
            for m in gem_fast:
                add("gemini", m)
            for m in nv_fast:
                add("nvidia", m)
            add("groq", "openai/gpt-oss-120b")
            add("groq", "openai/gpt-oss-20b")
            add("gemini", self.settings.planner_model)

        return chain

    def test_connections(self) -> dict[str, dict[str, str]]:
        report: dict[str, dict[str, str]] = {}

        if self.client is None:
            report["gemini"] = {"status": "disabled", "model": "None", "detail": "GEMINI_API_KEY not set in HF Secrets"}
        else:
            gem_candidates = self._split_models(self.settings.gemini_fast_models)
            gem_ok = None
            gem_err = ""
            for gm in gem_candidates[:3]:
                t0 = time.perf_counter()
                try:
                    resp = self.client.models.generate_content(
                        model=gm,
                        contents="Reply with OK",
                        config=types.GenerateContentConfig(max_output_tokens=8, temperature=0.0),
                    )
                    ms = int((time.perf_counter() - t0) * 1000)
                    gem_ok = (gm, ms, (resp.text or "").strip()[:20])
                    break
                except Exception as exc:
                    gem_err = f"{gm}: {str(exc)[:140]}"
            report["gemini"] = (
                {"status": "ok", "model": gem_ok[0], "detail": f"Connected in {gem_ok[1]} ms ({gem_ok[2]})"}
                if gem_ok
                else {"status": "error", "model": self.settings.critic_model, "detail": gem_err or "Busy"}
            )

        if self.nvidia_client is None:
            report["nvidia"] = {"status": "disabled", "model": "None", "detail": "NVIDIA_API_KEY not set"}
        else:
            nv_primary = self.settings.nvidia_planner_model
            if nv_primary.lower().startswith(("moonshotai/kimi", "z-ai/glm")):
                nv_primary = "nvidia/nemotron-3.5-super-vl-120b-a12b"
            nv_candidates = [nv_primary] + self._split_models(self.settings.nvidia_fast_models)
            nv_ok = None
            nv_err = ""
            for nm in nv_candidates:
                t1 = time.perf_counter()
                try:
                    comp = self.nvidia_client.chat.completions.create(
                        model=nm,
                        messages=[{"role": "user", "content": "Reply with OK"}],
                        max_tokens=8,
                        temperature=0.0,
                    )
                    ms = int((time.perf_counter() - t1) * 1000)
                    txt = (comp.choices[0].message.content or "").strip()[:20]
                    nv_ok = (nm, ms, txt)
                    break
                except Exception as exc:
                    nv_err = f"{nm}: {str(exc)[:140]}"
            report["nvidia"] = (
                {"status": "ok", "model": nv_ok[0], "detail": f"Connected in {nv_ok[1]} ms ({nv_ok[2]})"}
                if nv_ok
                else {"status": "error", "model": nv_primary, "detail": nv_err or "Failed"}
            )

        if self.groq_client is None:
            report["groq"] = {"status": "disabled", "model": "None", "detail": "GROQ_API_KEY not set"}
        else:
            t2 = time.perf_counter()
            try:
                comp = self.groq_client.chat.completions.create(
                    model="openai/gpt-oss-20b",
                    messages=[{"role": "user", "content": "Reply with OK"}],
                    max_tokens=8,
                    temperature=0.0,
                    timeout=6.0,
                )
                ms = int((time.perf_counter() - t2) * 1000)
                txt = (comp.choices[0].message.content or "").strip()[:20]
                report["groq"] = {"status": "ok", "model": "openai/gpt-oss-20b", "detail": f"Connected in {ms} ms ({txt})"}
            except Exception as exc:
                report["groq"] = {"status": "error", "model": "openai/gpt-oss-20b", "detail": str(exc)[:140]}

        gem_stt = getattr(self.settings, "gemini_stt_model", "gemini-3.5-transcribe")
        report["stt"] = {
            "status": "ok" if (self.groq_client or self.client) else "disabled",
            "model": self.settings.groq_stt_model if self.groq_client else gem_stt,
            "detail": (
                f"Groq {self.settings.groq_stt_model} -> {self.settings.groq_stt_fallback_model} -> {gem_stt} ACTIVE"
                if self.groq_client
                else (f"Dedicated {gem_stt} + Gemini STT ACTIVE" if self.client else "Add GROQ_API_KEY or GEMINI_API_KEY")
            ),
        }
        return report

    def generate_chat_instant(
        self,
        *,
        prompt: str,
        system_prompt: str,
        history: list[dict[str, str]] | None = None,
        budget: BudgetTracker | None = None,
        cancel_event: threading.Event | None = None,
    ) -> tuple[str, str]:
        """Sub-second conversational path for everyday questions & chat without tool/schema overhead."""
        messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
        if history:
            for turn in history[-4:]:
                u = (turn.get("user") or "").strip()
                a = (turn.get("assistant") or "").strip()
                if u:
                    messages.append({"role": "user", "content": u[:400]})
                if a:
                    messages.append({"role": "assistant", "content": a[:500]})
        messages.append({"role": "user", "content": prompt})

        candidates: list[tuple[str, str]] = []
        if self.groq_client is not None:
            candidates.extend([
                ("groq", "openai/gpt-oss-20b"),
                ("groq", "qwen/qwen3.8-27b"),
                ("groq", "openai/gpt-oss-120b"),
            ])
        if self.nvidia_client is not None:
            candidates.append(("nvidia", "nvidia/nemotron-3.5-bolt-e4b"))
        if self.client is not None:
            candidates.extend([
                ("gemini", getattr(self.settings, "fast_brain_model", "gemini-3.5-flash-lite")),
                ("gemini", "gemini-3.8-flash"),
                ("gemini", "gemini-3.1-flash-lite"),
            ])

        last_err: Exception | None = None
        for provider, model_id in candidates:
            if cancel_event is not None and cancel_event.is_set():
                raise TaskCancelledError("Stopped by user.")
            t0 = time.perf_counter()
            try:
                if provider in ("groq", "nvidia"):
                    cli = self.groq_client if provider == "groq" else self.nvidia_client
                    assert cli is not None
                    comp = cli.chat.completions.create(
                        model=model_id,
                        messages=messages,
                        temperature=0.35,
                        max_tokens=450,
                        timeout=5.5,
                    )
                    usage = getattr(comp, "usage", None)
                    if usage is not None and budget is not None:
                        budget.record(
                            model_id,
                            int(getattr(usage, "prompt_tokens", 0) or 0),
                            int(getattr(usage, "completion_tokens", 0) or 0),
                        )
                    txt = (comp.choices[0].message.content or "").strip()
                    txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.DOTALL).strip()
                    if txt:
                        ms = int((time.perf_counter() - t0) * 1000)
                        self._emit(f"[Instant Chat] {provider.upper()} ({model_id}) answered in {ms} ms")
                        return txt, f"{provider}:{model_id}"
                else:
                    assert self.client is not None
                    contents = prompt
                    if history:
                        hist_lines = [
                            f"User: {(t.get('user') or '')[:300]}\nCarbon: {(t.get('assistant') or '')[:400]}"
                            for t in history[-4:]
                        ]
                        contents = "\n".join(hist_lines) + f"\nUser: {prompt}"
                    resp = self.client.models.generate_content(
                        model=model_id,
                        contents=contents,
                        config=types.GenerateContentConfig(
                            system_instruction=system_prompt,
                            temperature=0.35,
                            max_output_tokens=450,
                        ),
                    )
                    if budget is not None:
                        self._track_gemini_usage(model_id, resp, budget)
                    txt = (resp.text or "").strip()
                    if txt:
                        ms = int((time.perf_counter() - t0) * 1000)
                        self._emit(f"[Instant Chat] GEMINI ({model_id}) answered in {ms} ms")
                        return txt, f"gemini:{model_id}"
            except TaskCancelledError:
                raise
            except Exception as exc:
                last_err = exc
        raise RuntimeError(f"Instant chat failed across all models: {last_err}")

    def generate_text_fast(self, prompt: str, system_prompt: str = "You are Carbon, a sharp and intelligent AI assistant.") -> str:
        candidates = self._build_candidate_chain(getattr(self.settings, "fast_brain_model", "gemini-3.5-flash-lite"))
        last_err: Exception | None = None
        for provider, model_id in candidates:
            try:
                if provider in ("nvidia", "groq"):
                    cli = self.groq_client if provider == "groq" else self.nvidia_client
                    assert cli is not None
                    comp = cli.chat.completions.create(
                        model=model_id,
                        messages=[
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": prompt},
                        ],
                        temperature=0.25,
                        max_tokens=2048,
                    )
                    txt = (comp.choices[0].message.content or "").strip()
                    txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.DOTALL).strip()
                    if txt:
                        return txt
                else:
                    assert self.client is not None
                    if model_id.lower().startswith("gemma"):
                        resp = self.client.models.generate_content(
                            model=model_id,
                            contents=f"{system_prompt}\n\n{prompt}",
                            config=types.GenerateContentConfig(temperature=0.25),
                        )
                    else:
                        resp = self.client.models.generate_content(
                            model=model_id,
                            contents=prompt,
                            config=types.GenerateContentConfig(
                                system_instruction=system_prompt,
                                temperature=0.25,
                            ),
                        )
                    txt = (resp.text or "").strip()
                    if txt:
                        return txt
            except Exception as exc:
                last_err = exc
        raise RuntimeError(f"Text generation failed across all models: {last_err}")

    def generate_structured(
        self,
        *,
        model: str,
        system_prompt: str,
        user_prompt: str,
        response_schema: Type[T],
        budget: BudgetTracker,
        temperature: float = 0.2,
        cancel_event: threading.Event | None = None,
    ) -> T:
        candidates = self._build_candidate_chain(model)
        if not candidates:
            raise RuntimeError("No LLM API keys configured. Add GEMINI_API_KEY, GROQ_API_KEY, or NVIDIA_API_KEY in Space Secrets.")

        fast_brain = getattr(self.settings, "fast_brain_model", "gemini-3.5-flash-lite")
        is_hard_call = model == self.settings.planner_model and model != fast_brain
        req_timeout = float(self.timeout_sec) if is_hard_call else 10.0
        last_error: Exception | None = None

        for idx, (provider, candidate_model) in enumerate(candidates):
            if cancel_event is not None and cancel_event.is_set():
                raise TaskCancelledError("Stopped by user.")
            try:
                prefix = "[LLM]" if idx == 0 else "[LLM Failover]"
                self._emit(f"{prefix} Trying {provider.upper()} ({candidate_model})...")
                if provider in ("nvidia", "groq"):
                    cli = self.groq_client if provider == "groq" else self.nvidia_client
                    res = self._generate_openai_structured(
                        client=cli,
                        model_id=candidate_model,
                        system_prompt=system_prompt,
                        user_prompt=user_prompt,
                        response_schema=response_schema,
                        budget=budget,
                        temperature=temperature,
                        timeout_sec=req_timeout,
                    )
                else:
                    res = self._generate_gemini_structured(
                        model=candidate_model,
                        system_prompt=system_prompt,
                        user_prompt=user_prompt,
                        response_schema=response_schema,
                        budget=budget,
                        temperature=temperature,
                    )
                if cancel_event is not None and cancel_event.is_set():
                    raise TaskCancelledError("Stopped by user.")
                return self._unwrap_model(res, response_schema)
            except TaskCancelledError:
                raise
            except Exception as exc:
                last_error = exc
                short_err = str(exc).replace("\n", " ")[:130]
                self._emit(f"[LLM Busy/Error] {candidate_model} skipped ({short_err})")

        raise RuntimeError(f"All {len(candidates)} fallback models failed. Last error: {last_error}")

    def _generate_gemini_structured(
        self,
        *,
        model: str,
        system_prompt: str,
        user_prompt: str,
        response_schema: Type[T],
        budget: BudgetTracker,
        temperature: float = 0.2,
    ) -> T:
        assert self.client is not None
        is_gemma = model.lower().startswith("gemma")

        if is_gemma:
            field_names = ", ".join(response_schema.model_fields.keys())
            schema_json = json.dumps(response_schema.model_json_schema(), indent=2)
            gemma_prompt = (
                f"{system_prompt}\n\n"
                "CRITICAL: Output ONLY a single populated JSON object instance (NOT the JSON Schema definition, "
                "NO '$defs' or 'properties' wrapper) with concrete values for keys: "
                f"{field_names}.\n"
                f"Schema reference:\n{schema_json}\n\n"
                f"TASK:\n{user_prompt}"
            )
            response = self.client.models.generate_content(
                model=model,
                contents=gemma_prompt,
                config=types.GenerateContentConfig(temperature=temperature),
            )
        else:
            response = self.client.models.generate_content(
                model=model,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=temperature,
                    response_mime_type="application/json",
                    response_schema=response_schema,
                ),
            )

        self._track_gemini_usage(model, response, budget)

        parsed = getattr(response, "parsed", None)
        if parsed is not None:
            return self._unwrap_model(parsed, response_schema)

        raw_text = (response.text or "").strip()
        if not raw_text:
            raise ValueError(f"Empty structured response from {model}.")
        return response_schema.model_validate_json(self._extract_json_str(raw_text))

    def _generate_openai_structured(
        self,
        *,
        client: object,
        model_id: str,
        system_prompt: str,
        user_prompt: str,
        response_schema: Type[T],
        budget: BudgetTracker,
        temperature: float = 0.2,
        timeout_sec: float = 12.0,
    ) -> T:
        assert client is not None
        schema_json = json.dumps(response_schema.model_json_schema(), indent=2)
        strict_system = (
            f"{system_prompt}\n\n"
            "CRITICAL OUTPUT FORMAT:\n"
            "Respond with ONLY a single valid JSON object matching this exact JSON Schema. "
            "Do NOT wrap in markdown fences or include commentary outside the JSON.\n"
            f"{schema_json}"
        )

        messages = [
            {"role": "system", "content": strict_system},
            {"role": "user", "content": user_prompt},
        ]

        try:
            completion = client.chat.completions.create(
                model=model_id,
                messages=messages,
                temperature=temperature,
                max_tokens=2048,
                timeout=timeout_sec,
                response_format={"type": "json_object"},
            )
        except Exception as exc:
            err_str = str(exc).lower()
            if "400" in err_str or "422" in err_str or "response_format" in err_str:
                completion = client.chat.completions.create(
                    model=model_id,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=2048,
                    timeout=timeout_sec,
                )
            else:
                raise

        usage = getattr(completion, "usage", None)
        if usage is not None:
            budget.record(
                model_id,
                int(getattr(usage, "prompt_tokens", 0) or 0),
                int(getattr(usage, "completion_tokens", 0) or 0),
            )

        content = (completion.choices[0].message.content or "").strip()
        if not content:
            raise ValueError(f"Empty structured response from model {model_id}.")

        cleaned = self._extract_json_str(content)
        return response_schema.model_validate_json(cleaned)

    def _fallback_hash_embedding(self, text: str) -> list[float]:
        """Deterministic 768-dim local fallback vector if Gemini embedding key is unavailable."""
        dims = self.settings.embedding_dims
        vec = np.zeros(dims, dtype=np.float32)
        for token in re.findall(r"[a-z0-9]+", text.lower()):
            h = int(hashlib.blake2b(token.encode("utf-8"), digest_size=8).hexdigest(), 16)
            vec[h % dims] += 1.0
        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec /= norm
        else:
            vec[0] = 1.0
        return vec.tolist()

    def embed_text(self, text: str, budget: BudgetTracker | None = None) -> list[float]:
        cleaned = text.strip()[:6000] or "empty"
        if self.client is None:
            return self._fallback_hash_embedding(cleaned)
        try:
            result = self.client.models.embed_content(
                model=self.settings.embedding_model,
                contents=cleaned,
                config=types.EmbedContentConfig(output_dimensionality=self.settings.embedding_dims),
            )
            values = np.array(result.embeddings[0].values, dtype=np.float32)
            norm = float(np.linalg.norm(values))
            if norm > 0.0:
                values = values / norm
            if budget is not None:
                approx_tokens = max(1, len(cleaned) // 4)
                budget.record(self.settings.embedding_model, approx_tokens, 0)
            return values.tolist()
        except Exception as exc:
            self._emit(f"[Embed Fallback] Using local vector ({str(exc)[:80]})")
            return self._fallback_hash_embedding(cleaned)

    @staticmethod
    def _clean_wav_for_farfield(wav_bytes: bytes) -> bytes:
        try:
            with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
                sr = wf.getframerate()
                ch = wf.getnchannels()
                sw = wf.getsampwidth()
                raw = wf.readframes(wf.getnframes())
            if sw != 2 or not raw:
                return wav_bytes
            x = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
            if ch > 1:
                x = x.reshape(-1, ch).mean(axis=1)
            x = x - float(np.mean(x))
            if x.size < 320:
                return wav_bytes

            y = np.empty_like(x)
            y[0] = x[0]
            y[1:] = x[1:] - 0.94 * x[:-1]

            cur_rms = float(np.sqrt(np.mean(y ** 2))) + 1e-6
            gain = min(20.0, 5200.0 / cur_rms)
            out = (np.tanh((y * gain) / 28000.0) * 30000.0).astype(np.int16)

            buf = io.BytesIO()
            with wave.open(buf, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(out.tobytes())
            return buf.getvalue()
        except Exception:
            return wav_bytes

    def _clean_stt_text(self, raw_text: str) -> str:
        text = raw_text.strip()
        if not text:
            return ""
        if re.fullmatch(r"[\[\(].*[\]\)]", text):
            return ""
        if text.lower() in self.STT_HALLUCINATIONS:
            return ""
        return text

    def transcribe_audio_bytes(
        self,
        audio_bytes: bytes,
        *,
        mime_type: str = "audio/webm",
        filename: str = "command.webm",
        wake_check: bool = False,
        apply_farfield_dsp: bool = True,
    ) -> tuple[str, str]:
        """
        Upgraded Mark-5 Cloud STT supporting mobile browser recordings (webm/ogg/mp4/wav):
          Groq whisper-large-v3-turbo -> Groq whisper-large-v3 -> Gemini 3.5 Transcribe -> Gemini 3.5 Flash-Lite
        Returns (transcript, stt_provider_used).
        """
        clean_mime = (mime_type or "audio/webm").split(";")[0].strip().lower()
        is_wav = "wav" in clean_mime or filename.lower().endswith(".wav")
        payload = self._clean_wav_for_farfield(audio_bytes) if (is_wav and apply_farfield_dsp) else audio_bytes

        ext_map = {
            "audio/webm": "webm",
            "audio/ogg": "ogg",
            "audio/mp4": "m4a",
            "audio/mpeg": "mp3",
            "audio/wav": "wav",
            "audio/x-wav": "wav",
            "audio/flac": "flac",
        }
        ext = ext_map.get(clean_mime, filename.rsplit(".", 1)[-1] if "." in filename else "webm")
        upload_name = f"command.{ext}"

        if self.groq_client is not None:
            groq_models = [self.settings.groq_stt_model]
            fb = getattr(self.settings, "groq_stt_fallback_model", "whisper-large-v3")
            if fb and fb not in groq_models:
                groq_models.append(fb)

            for gm in groq_models:
                try:
                    audio_file = io.BytesIO(payload)
                    audio_file.name = upload_name
                    kwargs: dict[str, object] = {
                        "model": gm,
                        "file": audio_file,
                        "language": "en",
                        "temperature": 0.0,
                    }
                    if not wake_check:
                        kwargs["prompt"] = (
                            "Voice command to Carbon AI robot at an Indian school science exhibition. "
                            "Terms: Carbon, ESP32, OLED, Python, AI, robotics, Assam, science."
                        )
                    resp = self.groq_client.audio.transcriptions.create(**kwargs)
                    cleaned = self._clean_stt_text(getattr(resp, "text", "") or "")
                    if cleaned:
                        return cleaned, f"groq:{gm}"
                except Exception as exc:
                    self._emit(f"[STT Failover] Groq {gm} skipped ({str(exc)[:90]})")

        if self.client is not None:
            audio_part = types.Part.from_bytes(data=payload, mime_type=clean_mime)
            gem_stt = getattr(self.settings, "gemini_stt_model", "gemini-3.5-transcribe")
            stt_instruction = (
                "Transcribe ONLY clearly spoken human words in this audio. "
                "If there is only background noise, crowd chatter, or unclear mumble, output an empty string. "
                "Output plain text only."
                if wake_check
                else "Listen carefully to the speaker (Indian English accent, possibly in a noisy exhibition hall). "
                "Transcribe the exact spoken words accurately with proper punctuation. Output ONLY the transcript."
            )

            for model_id in (gem_stt, "gemini-3.5-flash-lite", "gemini-3.8-flash"):
                try:
                    response = self.client.models.generate_content(
                        model=model_id,
                        contents=[stt_instruction, audio_part],
                        config=types.GenerateContentConfig(temperature=0.0),
                    )
                    cleaned = self._clean_stt_text(response.text or "")
                    if cleaned or wake_check:
                        return cleaned, f"gemini:{model_id}"
                except Exception:
                    continue

        return "", "none"

    def transcribe_audio_wav(
        self,
        wav_bytes: bytes,
        *,
        wake_check: bool = False,
        apply_farfield_dsp: bool = True,
    ) -> str:
        text, _ = self.transcribe_audio_bytes(
            wav_bytes,
            mime_type="audio/wav",
            filename="command.wav",
            wake_check=wake_check,
            apply_farfield_dsp=apply_farfield_dsp,
        )
        return text

    @staticmethod
    def _extract_json_str(raw: str) -> str:
        text = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
        fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, flags=re.DOTALL)
        if fence_match:
            return fence_match.group(1).strip()
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            return text[start : end + 1]
        return text

    @staticmethod
    def _track_gemini_usage(model: str, response: object, budget: BudgetTracker) -> None:
        usage = getattr(response, "usage_metadata", None)
        if usage is None:
            return
        prompt_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
        cand_tok = int(getattr(usage, "candidates_token_count", 0) or 0)
        budget.record(model, prompt_tok, cand_tok)
