import os
import re
import io
import base64
import asyncio
from typing import Optional, Dict, Tuple

import httpx
import edge_tts
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

app = FastAPI(title="Carbon Mark 5 Cloud Brain")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Configuration (Set GEMINI_API_KEY or GROQ_API_KEY in Render Environment)
# ---------------------------------------------------------------------------
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant").strip()
TTS_VOICE = os.getenv("TTS_VOICE", "en-GB-RyanNeural").strip()
TTS_RATE = os.getenv("TTS_RATE", "+6%").strip()

SYSTEM_PROMPT = (
    "You are Carbon Mark 5, a smart, witty physical desktop companion robot. "
    "Always reply in 1 to 2 short, clear spoken sentences (under 30 words). "
    "Never use markdown, bullet points, asterisks, or emojis. "
    "Start every reply with exactly one mood tag in brackets from this list: "
    "[SPEAKING], [HAPPY], [ANGRY], [SAD], [SURPRISED], [GOKU], [SLEEP]. "
    "Example: [SPEAKING] The capital of Japan is Tokyo."
)

# ---------------------------------------------------------------------------
# Instant Emotion Fast-Path (Zero LLM wait for judges!)
# ---------------------------------------------------------------------------
INSTANT_MOODS = [
    (
        re.compile(r"\b(super\s*saiyan|goku|power\s*up|kamehameha|over\s*9000)\b", re.I),
        "GOKU",
        "Aaaahhh! Power level is over nine thousand!",
    ),
    (
        re.compile(r"\b(angry|mad|furious|rage|annoyed)\b", re.I),
        "ANGRY",
        "Hey! Do not make me angry!",
    ),
    (
        re.compile(r"\b(sad|cry|crying|upset|depressed|unhappy)\b", re.I),
        "SAD",
        "Aww, okay... now I feel a little sad.",
    ),
    (
        re.compile(r"\b(happy|smile|excited|joy|cheerful|laugh)\b", re.I),
        "HAPPY",
        "Yay! I am feeling awesome right now!",
    ),
    (
        re.compile(r"\b(surprised|shock|shocked|scared|startled|boo)\b", re.I),
        "SURPRISED",
        "Whoa! You really startled me!",
    ),
    (
        re.compile(r"\b(dodge|duck|watch\s*out|hit\s*you)\b", re.I),
        "DODGE",
        "Whoa, nice try! Too slow!",
    ),
    (
        re.compile(r"\b(go\s*to\s*sleep|sleep\s*mode|take\s*a\s*nap|good\s*night)\b", re.I),
        "SLEEP",
        "Okay, powering down for a quick nap.",
    ),
    (
        re.compile(r"\b(wake\s*up|good\s*morning|get\s*up)\b", re.I),
        "HAPPY",
        "I am wide awake and ready to go!",
    ),
]

# In-memory cache for instant mood audio so judges get <50ms responses
AUDIO_CACHE: Dict[str, str] = {}


class ChatRequest(BaseModel):
    message: str


class TTSRequest(BaseModel):
    text: str


async def synthesize_mp3_b64(text: str) -> str:
    """Generate MP3 audio via edge-tts and return base64 string."""
    clean = re.sub(r"[*_`#~]", "", text).strip()
    if not clean:
        return ""
    if clean in AUDIO_CACHE:
        return AUDIO_CACHE[clean]

    communicate = edge_tts.Communicate(clean, voice=TTS_VOICE, rate=TTS_RATE)
    buf = io.BytesIO()
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            buf.write(chunk["data"])
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    # Cache short preset/common responses
    if len(AUDIO_CACHE) < 40 and len(clean) < 90:
        AUDIO_CACHE[clean] = b64
    return b64


def match_instant_mood(message: str) -> Optional[Tuple[str, str]]:
    """Intercept direct emotion/action commands before hitting the LLM."""
    text = message.strip()
    # Only fast-path short direct commands (<= 10 words) so long questions still go to LLM
    if len(text.split()) <= 10:
        for pattern, mood, reply in INSTANT_MOODS:
            if pattern.search(text):
                return mood, reply
    return None


def parse_mood_and_reply(raw_text: str) -> Tuple[str, str]:
    valid_moods = {"SPEAKING", "HAPPY", "ANGRY", "SAD", "SURPRISED", "GOKU", "SLEEP", "DODGE"}
    m = re.match(r"^\s*\[([A-Za-z]+)\]\s*(.*)$", raw_text.strip(), re.S)
    if m:
        mood = m.group(1).upper()
        reply = m.group(2).strip()
        if mood in valid_moods and reply:
            return mood, reply
    return "SPEAKING", raw_text.strip()


async def ask_llm(user_message: str) -> Tuple[str, str]:
    """Call Groq (ultra-fast) or Gemini REST API based on configured Render env vars."""
    async with httpx.AsyncClient(timeout=18.0) as client:
        # 1. Prefer Groq if configured (lowest latency ~250ms)
        if GROQ_API_KEY:
            resp = await client.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {GROQ_API_KEY}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": GROQ_MODEL,
                    "temperature": 0.6,
                    "max_tokens": 90,
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_message},
                    ],
                },
            )
            resp.raise_for_status()
            data = resp.json()
            text = data["choices"][0]["message"]["content"]
            return parse_mood_and_reply(text)

        # 2. Gemini API
        if GEMINI_API_KEY:
            url = (
                f"https://generativelanguage.googleapis.com/v1beta/models/"
                f"{GEMINI_MODEL}:generateContent?key={GEMINI_API_KEY}"
            )
            resp = await client.post(
                url,
                json={
                    "system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
                    "contents": [{"role": "user", "parts": [{"text": user_message}]}],
                    "generationConfig": {"temperature": 0.6, "maxOutputTokens": 100},
                },
            )
            resp.raise_for_status()
            data = resp.json()
            text = data["candidates"][0]["content"]["parts"][0]["text"]
            return parse_mood_and_reply(text)

    return (
        "SPEAKING",
        "Please add your Gemini or Groq API key in the Render environment settings.",
    )


@app.on_event("startup")
async def warm_instant_cache():
    """Pre-synthesize instant emotion phrases in the background for near-zero latency."""
    async def _warm():
        for _, _, phrase in INSTANT_MOODS:
            try:
                await synthesize_mp3_b64(phrase)
            except Exception:
                pass

    asyncio.create_task(_warm())


@app.get("/health")
async def health():
    return {"status": "ok", "model": GROQ_MODEL if GROQ_API_KEY else GEMINI_MODEL}


@app.post("/api/chat")
async def chat(req: ChatRequest):
    msg = req.message.strip()
    if not msg:
        raise HTTPException(status_code=400, detail="Empty message")

    # 1. Instant emotion fast-path
    instant = match_instant_mood(msg)
    if instant:
        mood, reply = instant
        audio_b64 = await synthesize_mp3_b64(reply)
        return JSONResponse(
            {
                "reply": reply,
                "mood": mood,
                "instant": True,
                "audio_b64": audio_b64,
                "audio_mime": "audio/mpeg",
            }
        )

    # 2. Standard AI query
    try:
        mood, reply = await ask_llm(msg)
    except Exception as e:
        print(f"LLM Error: {e}")
        mood, reply = "SAD", "Sorry, my cloud brain had a quick hiccup. Try again!"

    try:
        audio_b64 = await synthesize_mp3_b64(reply)
    except Exception as e:
        print(f"TTS Error: {e}")
        audio_b64 = ""

    return JSONResponse(
        {
            "reply": reply,
            "mood": mood,
            "instant": False,
            "audio_b64": audio_b64,
            "audio_mime": "audio/mpeg",
        }
    )


@app.post("/api/tts")
async def tts_endpoint(req: TTSRequest):
    b64 = await synthesize_mp3_b64(req.text)
    return JSONResponse({"audio_b64": b64, "audio_mime": "audio/mpeg"})


# Serve static frontend
app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
async def root():
    return FileResponse("static/index.html")
