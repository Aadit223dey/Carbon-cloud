from __future__ import annotations

import asyncio
import base64
import threading
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from config.settings import Settings
from core.llm_client import GeminiClient
from core.loop import SelfLearningAgent
from memory.manager import MemoryManager
from sandbox.executor import SandboxExecutor
from tools.cloud_tools import CloudToolkit
from tools.cloud_voice_tts import CloudNeuralVoiceEngine, VOICE_PRESETS
from tools.web_researcher import WebResearcher
from carbon_mood_helper import CARBON_MOOD_PROMPT, VALID_MOODS, extract_mood_and_text


class CarbonCloudRuntime:
    """Singleton Mark-5 Cloud Agent container initialized safely on HF Space startup."""

    def __init__(self) -> None:
        self.settings = Settings()
        self.settings.ensure_directories()
        self.llm = GeminiClient(self.settings)
        self.memory = MemoryManager(self.settings, self.llm)
        self.sandbox = SandboxExecutor(self.settings)
        self.researcher = WebResearcher(self.settings, self.llm, self.memory.semantic)
        self.voice_engine = CloudNeuralVoiceEngine(
            voice=self.settings.carbon_voice,
            rate=self.settings.carbon_voice_rate,
            pitch=self.settings.carbon_voice_pitch,
            groq_api_key=self.settings.groq_api_key,
        )
        self.cloud_tools = CloudToolkit(
            self.settings, self.memory, self.researcher, self.voice_engine
        )
        self.agent = SelfLearningAgent(
            self.settings,
            self.llm,
            self.memory,
            self.sandbox,
            self.researcher,
            self.cloud_tools,
        )
        self._run_lock = threading.Lock()
        self._active_cancel_events: dict[str, threading.Event] = {}

    def create_cancel_event(self, session_id: str) -> threading.Event:
        prev = self._active_cancel_events.get(session_id)
        if prev is not None:
            prev.set()
        evt = threading.Event()
        self._active_cancel_events[session_id] = evt
        return evt

    def cancel_session(self, session_id: str) -> bool:
        evt = self._active_cancel_events.get(session_id)
        if evt is not None:
            evt.set()
            return True
        return False


runtime = CarbonCloudRuntime()

app = FastAPI(
    title="Carbon Cloud — Mark 5",
    description="Carbon Mark 5 Self-Learning Autonomous Agent hosted on Hugging Face Spaces for ESP32 BLE Exhibition Robot.",
    version="5.0.0",
)

# --- CARBON MARK 5 MOOD PATCH ---
from carbon_mood_engine import attach_mood_middleware as _attach_carbon_mood
_attach_carbon_mood(app)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)
    session_id: str = Field(default="exhibition-default")
    include_audio: bool = Field(default=True)
    voice: Optional[str] = Field(default=None)


class TTSRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=1200)
    voice: Optional[str] = Field(default=None)


class CancelRequest(BaseModel):
    session_id: str = Field(default="exhibition-default")


class VoiceSwitchRequest(BaseModel):
    voice: str = Field(..., min_length=1)


@app.get("/")
async def serve_qr_app() -> FileResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="static/index.html not found.")
    return FileResponse(str(index_path))


@app.get("/health")
async def health() -> dict:
    return {
        "status": "ok",
        "version": "Carbon Cloud Mark 5",
        "providers": {
            "gemini": runtime.llm.client is not None,
            "groq": runtime.llm.groq_client is not None,
            "nvidia": runtime.llm.nvidia_client is not None,
        },
        "voice": runtime.voice_engine.voice,
        "voice_key": runtime.voice_engine.get_active_preset_key(),
        "stt_primary": runtime.settings.groq_stt_model,
        "router_stats": runtime.agent.neural_router.stats(),
    }


@app.get("/api/status")
async def api_status() -> dict:
    return {
        "version": "Carbon Cloud Mark 5",
        "providers": {
            "gemini": runtime.llm.client is not None,
            "groq": runtime.llm.groq_client is not None,
            "nvidia": runtime.llm.nvidia_client is not None,
            "tavily": bool(runtime.settings.tavily_api_key.strip()),
        },
        "models": {
            "planner": runtime.settings.planner_model,
            "nvidia_planner": runtime.settings.nvidia_planner_model,
            "fast_brain": runtime.settings.fast_brain_model,
            "stt": runtime.settings.groq_stt_model if runtime.llm.groq_client else runtime.settings.gemini_stt_model,
            "tts": runtime.voice_engine.voice,
        },
        "memory": {
            "short_term_turns": len(runtime.agent.short_term_memory),
            "semantic_facts": runtime.memory.semantic.collection.count(),
            "episodic_lessons": runtime.memory.episodic.collection.count(),
            "procedural_skills": len(runtime.memory.procedural.list_skills()),
        },
        "neural_router": runtime.agent.neural_router.stats(),
        "voices": VOICE_PRESETS,
    }


@app.get("/api/skills")
async def api_skills() -> dict:
    return {"skills": runtime.memory.procedural.list_skills()}


@app.get("/api/test")
async def api_test_connections() -> dict:
    return await asyncio.to_thread(runtime.llm.test_connections)


@app.post("/api/stt")
async def api_stt(
    audio: UploadFile = File(...),
    wake_check: bool = Form(default=False),
) -> dict:
    raw = await audio.read()
    if not raw or len(raw) < 256:
        return {"text": "", "provider": "none"}

    mime = audio.content_type or "audio/webm"
    fname = audio.filename or "command.webm"
    text, provider = await asyncio.to_thread(
        runtime.llm.transcribe_audio_bytes,
        raw,
        mime_type=mime,
        filename=fname,
        wake_check=wake_check,
        apply_farfield_dsp=True,
    )
    return {"text": text, "provider": provider}


@app.post("/api/tts")
async def api_tts(req: TTSRequest) -> Response:
    audio_bytes, mime, backend = await runtime.voice_engine.synthesize_mp3(
        req.text, voice=req.voice
    )
    if not audio_bytes:
        raise HTTPException(status_code=503, detail="TTS synthesis unavailable; use browser SpeechSynthesis fallback.")
    return Response(
        content=audio_bytes,
        media_type=mime,
        headers={"X-Carbon-TTS-Backend": backend},
    )


@app.post("/api/chat")
async def api_chat(req: ChatRequest) -> dict:
    cancel_evt = runtime.create_cancel_event(req.session_id)
    events: list[dict[str, str]] = []

    def _collect(stage: str, msg: str) -> None:
        events.append({"stage": stage, "message": msg[:220]})

    def _run_sync():
        with runtime._run_lock:
            return runtime.agent.run(
                req.message,
                verbose=True,
                on_event=_collect,
                cancel_event=cancel_evt,
            )

    result = await asyncio.to_thread(_run_sync)

    audio_b64 = ""
    audio_mime = "audio/mpeg"
    tts_backend = "none"
    voice_changed = bool(runtime.cloud_tools.voice_changed_this_turn)
    effective_voice = None if voice_changed else req.voice

    if req.include_audio and result.final_response and result.status != "aborted":
        audio_bytes, audio_mime, tts_backend = await runtime.voice_engine.synthesize_mp3(
            result.final_response, voice=effective_voice
        )
        if audio_bytes:
            audio_b64 = base64.b64encode(audio_bytes).decode("ascii")

    return {
        "task_id": result.task_id,
        "status": result.status,
        "reply": result.final_response,
        "route": result.route_used,
        "model": result.model_used,
        "latency_ms": result.latency_ms,
        "attempts": result.attempts_used,
        "tokens": result.total_tokens,
        "new_skill": result.new_skill_saved,
        "robot_emotion": result.robot_emotion,
        "oled_caption": result.oled_caption,
        "audio_b64": audio_b64,
        "audio_mime": audio_mime,
        "tts_backend": tts_backend,
        "voice": runtime.voice_engine.voice,
        "voice_key": runtime.voice_engine.get_active_preset_key(),
        "voice_changed": voice_changed,
        "trace": events[-8:],
    }


@app.post("/api/cancel")
async def api_cancel(req: CancelRequest) -> dict:
    cancelled = runtime.cancel_session(req.session_id)
    return {"cancelled": cancelled, "session_id": req.session_id}


@app.post("/api/voice")
async def api_switch_voice(req: VoiceSwitchRequest) -> dict:
    desc = runtime.voice_engine.set_voice_by_name(req.voice)
    return {"voice": runtime.voice_engine.voice, "voice_key": runtime.voice_engine.get_active_preset_key(), "description": desc}


@app.post("/api/memory/clear")
async def api_clear_memory() -> dict:
    runtime.agent.clear_short_term_memory()
    return {"cleared": True}
