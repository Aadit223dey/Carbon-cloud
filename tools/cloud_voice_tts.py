from __future__ import annotations

import os
import re
from typing import Optional

import httpx


VOICE_PRESETS: dict[str, dict[str, str]] = {
    "ryan": {"voice": "en-GB-RyanNeural", "rate": "+0%", "pitch": "+0Hz", "label": "Ryan (Neutral UK)", "gender": "male", "accent": "uk"},
    "thomas": {"voice": "en-GB-ThomasNeural", "rate": "+0%", "pitch": "+0Hz", "label": "Thomas (Neutral UK)", "gender": "male", "accent": "uk"},
    "sonia": {"voice": "en-GB-SoniaNeural", "rate": "+0%", "pitch": "+0Hz", "label": "Sonia (UK)", "gender": "female", "accent": "uk"},
    "prabhat": {"voice": "en-IN-PrabhatNeural", "rate": "+0%", "pitch": "+0Hz", "label": "Prabhat (Indian EN)", "gender": "male", "accent": "in"},
    "neerja": {"voice": "en-IN-NeerjaNeural", "rate": "+0%", "pitch": "+0Hz", "label": "Neerja (Indian EN)", "gender": "female", "accent": "in"},
    "guy": {"voice": "en-US-GuyNeural", "rate": "+0%", "pitch": "+0Hz", "label": "Guy (US)", "gender": "male", "accent": "us"},
}

# Common voice-transcription aliases (e.g., "Nidus" / "Neeraj" -> Neerja)
VOICE_ALIASES: dict[str, str] = {
    "nidus": "neerja",
    "nidas": "neerja",
    "neeraj": "neerja",
    "nirja": "neerja",
    "neera": "neerja",
    "nisha": "neerja",
    "prabhath": "prabhat",
    "prabat": "prabhat",
    "sonya": "sonia",
    "tomas": "thomas",
    "brian": "ryan",
    "default": "ryan",
    "reset": "ryan",
}

VOICE_CYCLE_ORDER = ["ryan", "thomas", "sonia", "prabhat", "neerja", "guy"]


class CloudNeuralVoiceEngine:
    """
    Carbon Mark-5 Cloud Neural Voice Engine (`edge-tts` in-memory MP3 synthesis).
    Default voice is strictly Ryan Neutral (`en-GB-RyanNeural`, `+0%`, `+0Hz`).
    """

    def __init__(
        self,
        voice: str = "en-GB-RyanNeural",
        rate: str = "+0%",
        pitch: str = "+0Hz",
        groq_api_key: str = "",
    ) -> None:
        self.voice = (os.getenv("CARBON_VOICE") or voice).strip()
        self.rate = (os.getenv("CARBON_VOICE_RATE") or rate).strip()
        self.pitch = (os.getenv("CARBON_VOICE_PITCH") or pitch).strip()
        self.groq_api_key = groq_api_key.strip()

    def get_active_preset_key(self) -> str:
        low_cur = self.voice.strip().lower()
        for key, cfg in VOICE_PRESETS.items():
            if cfg["voice"].lower() == low_cur:
                return key
        return "ryan"

    def _apply_preset(self, key: str) -> tuple[str, str]:
        cfg = VOICE_PRESETS[key]
        self.voice = cfg["voice"]
        self.rate = cfg["rate"]
        self.pitch = cfg["pitch"]
        return key, f"{cfg['label']} ({self.voice})"

    def cycle_next_voice(self, candidates: Optional[list[str]] = None) -> tuple[str, str]:
        pool = candidates or VOICE_CYCLE_ORDER
        cur = self.get_active_preset_key()
        if cur in pool and len(pool) > 1:
            next_key = pool[(pool.index(cur) + 1) % len(pool)]
        else:
            next_key = pool[0]
        return self._apply_preset(next_key)

    def set_voice_by_name(self, name_or_id: str) -> str:
        low = (name_or_id or "").strip().lower()

        # 1. Exact or whole-word preset match (ryan, thomas, sonia, prabhat, neerja, guy)
        for key, cfg in VOICE_PRESETS.items():
            if re.search(r"\b" + re.escape(key) + r"\b", low) or cfg["voice"].lower() == low:
                _, desc = self._apply_preset(key)
                return desc

        # 2. Alias / STT mishearing match (e.g., "nidus" -> "neerja", "default" -> "ryan")
        for alias, target_key in VOICE_ALIASES.items():
            if re.search(r"\b" + re.escape(alias) + r"\b", low):
                _, desc = self._apply_preset(target_key)
                return desc

        # 3. Accent / gender requests
        want_indian = any(w in low for w in ("indian", "india", "hindi", "desi"))
        want_british = any(w in low for w in ("british", "uk", "jarvis", "england"))
        want_us = any(w in low for w in ("american", "us", "usa"))
        want_female = any(w in low for w in ("female", "woman", "girl", "lady"))
        want_male = any(w in low for w in ("male", "man", "boy", "deep", "deeper"))

        if want_indian and want_female:
            return self._apply_preset("neerja")[1]
        if want_indian and want_male:
            return self._apply_preset("prabhat")[1]
        if want_indian:
            return self.cycle_next_voice(["prabhat", "neerja"])[1]

        if want_british and want_female:
            return self._apply_preset("sonia")[1]
        if want_british and want_male:
            return self.cycle_next_voice(["ryan", "thomas"])[1]
        if want_british:
            return self.cycle_next_voice(["ryan", "thomas", "sonia"])[1]

        if want_us:
            return self._apply_preset("guy")[1]

        if want_female:
            return self.cycle_next_voice(["sonia", "neerja"])[1]
        if want_male:
            return self.cycle_next_voice(["ryan", "thomas", "prabhat", "guy"])[1]

        # 4. Direct Edge-TTS voice ID
        if "neural" in low:
            self.voice = name_or_id.strip()
            return self.voice

        # 5. Generic "change your voice" / "next" -> cycle to next voice
        _, desc = self.cycle_next_voice()
        return desc

    def resolve_voice_settings(self, voice_name_or_id: Optional[str]) -> tuple[str, str, str]:
        if not voice_name_or_id:
            return self.voice, self.rate, self.pitch
        low = voice_name_or_id.strip().lower()
        mapped = VOICE_ALIASES.get(low, low)
        for key, cfg in VOICE_PRESETS.items():
            if key == mapped or cfg["voice"].lower() == low:
                return cfg["voice"], cfg["rate"], cfg["pitch"]
        return voice_name_or_id.strip(), self.rate, self.pitch

    @staticmethod
    def clean_for_speech(text: str) -> str:
        no_code = re.sub(r"```.*?```", " Code block ready on screen. ", text, flags=re.DOTALL)
        no_links = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", no_code)
        cleaned = (
            no_links.replace("*", " ")
            .replace("`", " ")
            .replace("#", " ")
            .replace("_", " ")
            .replace("|", ", ")
        )
        cleaned = " ".join(cleaned.split())
        return cleaned[:650]

    async def synthesize_mp3(
        self,
        text: str,
        *,
        voice: Optional[str] = None,
        rate: Optional[str] = None,
        pitch: Optional[str] = None,
    ) -> tuple[bytes, str, str]:
        """Returns (audio_bytes, mime_type, backend_label)."""
        clean = self.clean_for_speech(text)
        if not clean:
            return b"", "audio/mpeg", "empty"

        resolved_voice, resolved_rate, resolved_pitch = self.resolve_voice_settings(voice)
        use_rate = (rate or resolved_rate).strip()
        use_pitch = (pitch or resolved_pitch).strip()

        try:
            import edge_tts

            comm = edge_tts.Communicate(clean, resolved_voice, rate=use_rate, pitch=use_pitch)
            chunks: list[bytes] = []
            async for chunk in comm.stream():
                if chunk.get("type") == "audio" and chunk.get("data"):
                    chunks.append(chunk["data"])
            audio = b"".join(chunks)
            if len(audio) > 256:
                return audio, "audio/mpeg", f"edge-tts:{resolved_voice}"
        except Exception as exc:
            print(f"[Cloud TTS] edge-tts failed ({exc}); checking Groq Orpheus fallback...", flush=True)

        if self.groq_api_key:
            try:
                snippet = clean[:195]
                async with httpx.AsyncClient(timeout=12.0) as client:
                    resp = await client.post(
                        "https://api.groq.com/openai/v1/audio/speech",
                        headers={
                            "Authorization": f"Bearer {self.groq_api_key}",
                            "Content-Type": "application/json",
                        },
                        json={
                            "model": "canopylabs/orpheus-v1-english",
                            "voice": "troy",
                            "input": snippet,
                            "response_format": "wav",
                        },
                    )
                    if resp.status_code == 200 and len(resp.content) > 256:
                        return resp.content, "audio/wav", "groq:orpheus-troy"
            except Exception as exc:
                print(f"[Cloud TTS] Groq Orpheus fallback failed ({exc})", flush=True)

        return b"", "audio/mpeg", "none"
