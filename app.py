import asyncio
import io
import os
import re
import time
import uuid
from collections import OrderedDict

import edge_tts
import miniaudio
import requests
from flask import Flask, Response, jsonify, render_template, request
from gtts import gTTS

app = Flask(__name__)

# ===================== CONFIG =====================
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "").strip()
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash-lite").strip()
TTS_VOICE = os.environ.get("TTS_VOICE", "en-GB-RyanNeural").strip()

# In-memory cache of 8-bit unsigned 8kHz mono PCM clips for ESP32 GPIO 25 DAC
AUDIO_CACHE = OrderedDict()
MAX_AUDIO_CACHE = 24
MAX_PCM_BYTES = 64000  # 8 seconds max at 8kHz 8-bit mono

# ===================== INSTANT EMOTION FAST-PATH (ZERO JUDGE WAIT) =====================
INSTANT_RULES = [
    (
        re.compile(r"\b(super\s*saiyan|goku|power\s*up|kamehameha)\b", re.I),
        "GOKU",
        "Power level over nine thousand!",
    ),
    (
        re.compile(r"\b(angry|mad|furious|annoyed|rage)\b", re.I),
        "ANGRY",
        "Hey! Do not make me angry!",
    ),
    (
        re.compile(r"\b(sad|cry|upset|unhappy|depressed)\b", re.I),
        "SAD",
        "Aww... okay, now I feel sad.",
    ),
    (
        re.compile(r"\b(love|heart|cute|adorable)\b", re.I),
        "LOVE",
        "Aww, thank you! I appreciate you!",
    ),
    (
        re.compile(r"\b(happy|smile|excited|cheerful|joy)\b", re.I),
        "HAPPY",
        "Yay! Feeling awesome!",
    ),
    (
        re.compile(r"\b(surprised|shocked|boo|scare|startle)\b", re.I),
        "SURPRISED",
        "Whoa! You startled me!",
    ),
    (
        re.compile(r"\b(sleep|sleepy|nap|good\s*night|rest)\b", re.I),
        "SLEEPY",
        "Okay... going to sleep now.",
    ),
    (
        re.compile(r"\b(dodge|duck|watch\s*out)\b", re.I),
        "DODGE",
        "Whoa! Nice try!",
    ),
]


def check_instant_mood(user_text: str):
    """Instantly match direct emotion/action commands without calling the LLM."""
    text = user_text.strip()
    if len(text) > 85:
        return None
    for pattern, mood, reply in INSTANT_RULES:
        if pattern.search(text):
            return {"mood": mood, "reply": reply, "instant": True}
    return None


# ===================== TTS -> 8-BIT 8KHZ PCM FOR ESP32 PAM8403 =====================
async def _edge_tts_mp3(text: str) -> bytes:
    communicate = edge_tts.Communicate(text=text, voice=TTS_VOICE, rate="+4%")
    chunks = []
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            chunks.append(chunk["data"])
    return b"".join(chunks)


def _gtts_mp3(text: str) -> bytes:
    buf = io.BytesIO()
    gTTS(text=text, lang="en").write_to_fp(buf)
    return buf.getvalue()


def synthesize_esp32_pcm(text: str):
    """Convert reply text into 8-bit unsigned 8kHz mono PCM and return its cache ID."""
    clean = re.sub(r"[*_`#\[\]()]+", " ", text).strip()
    clean = re.sub(r"\s+", " ", clean)
    if not clean:
        return None
    if len(clean) > 190:
        clean = clean[:190].rsplit(" ", 1)[0] + "."

    mp3_bytes = b""
    try:
        mp3_bytes = asyncio.run(_edge_tts_mp3(clean))
    except Exception as exc:
        print(f"[EDGE-TTS WARN] Falling back to gTTS: {exc}", flush=True)

    if not mp3_bytes:
        try:
            mp3_bytes = _gtts_mp3(clean)
        except Exception as exc:
            print(f"[GTTS ERROR] {exc}", flush=True)
            return None

    try:
        decoded = miniaudio.decode(
            mp3_bytes,
            output_format=miniaudio.SampleFormat.UNSIGNED8,
            nchannels=1,
            sample_rate=8000,
        )
        pcm = bytes(decoded.samples)[:MAX_PCM_BYTES]
        audio_id = uuid.uuid4().hex[:10]
        AUDIO_CACHE[audio_id] = (pcm, time.time())
        while len(AUDIO_CACHE) > MAX_AUDIO_CACHE:
            AUDIO_CACHE.popitem(last=False)
        return audio_id
    except Exception as exc:
        print(f"[PCM DECODE ERROR] {exc}", flush=True)
        return None


# ===================== LLM BRAIN (CONCISE ROBOT REPLIES) =====================
SYSTEM_PROMPT = (
    "You are Carbon, a friendly, clever ESP32 desktop companion robot. "
    "Answer clearly in 1 short sentence (max 22 words) suitable for spoken voice output. "
    "Do not use markdown, emojis, or bullet points. "
    "Start your response with a single mood tag in brackets from this list: "
    "[IDLE], [HAPPY], [ANGRY], [SAD], [SURPRISED], [LOVE]. "
    "Example: [IDLE] The capital of Japan is Tokyo."
)


def parse_mood_reply(raw: str):
    raw = (raw or "").strip()
    m = re.match(r"^\[(IDLE|HAPPY|ANGRY|SAD|SURPRISED|LOVE|GOKU|SLEEPY)\]\s*(.*)$", raw, re.I | re.S)
    if m:
        return m.group(1).upper(), m.group(2).strip()
    return "IDLE", raw


def ask_llm(prompt: str):
    if GEMINI_API_KEY:
        try:
            url = (
                f"https://generativelanguage.googleapis.com/v1beta/models/"
                f"{GEMINI_MODEL}:generateContent?key={GEMINI_API_KEY}"
            )
            payload = {
                "system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
                "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": 0.5, "maxOutputTokens": 90},
            }
            resp = requests.post(url, json=payload, timeout=12)
            resp.raise_for_status()
            data = resp.json()
            text = data["candidates"][0]["content"]["parts"][0]["text"]
            return parse_mood_reply(text)
        except Exception as exc:
            print(f"[GEMINI ERROR] {exc}", flush=True)

    if GROQ_API_KEY:
        try:
            resp = requests.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {GROQ_API_KEY}"},
                json={
                    "model": "llama-3.1-8b-instant",
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                    ],
                    "max_tokens": 90,
                    "temperature": 0.5,
                },
                timeout=12,
            )
            resp.raise_for_status()
            text = resp.json()["choices"][0]["message"]["content"]
            return parse_mood_reply(text)
        except Exception as exc:
            print(f"[GROQ ERROR] {exc}", flush=True)

    return "SAD", "Please set GEMINI_API_KEY or GROQ_API_KEY in Render environment variables."


# ===================== ROUTES =====================
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/health")
def health():
    return jsonify({"status": "ok", "cached_clips": len(AUDIO_CACHE)})


@app.route("/api/chat", methods=["POST"])
def api_chat():
    body = request.get_json(silent=True) or {}
    message = (body.get("message") or "").strip()
    if not message:
        return jsonify({"error": "Empty message"}), 400

    # 1. Instant emotion fast-path (zero LLM delay)
    fast = check_instant_mood(message)
    if fast:
        audio_id = synthesize_esp32_pcm(fast["reply"])
        return jsonify({
            "reply": fast["reply"],
            "mood": fast["mood"],
            "instant": True,
            "audio_id": audio_id,
        })

    # 2. Full LLM response + ESP32 voice synthesis
    mood, reply = ask_llm(message)
    audio_id = synthesize_esp32_pcm(reply)
    return jsonify({
        "reply": reply,
        "mood": mood,
        "instant": False,
        "audio_id": audio_id,
    })


@app.route("/api/audio/<audio_id>")
def api_audio(audio_id):
    entry = AUDIO_CACHE.get(audio_id)
    if not entry:
        return Response(b"", status=404)
    pcm, _ = entry
    return Response(
        pcm,
        mimetype="application/octet-stream",
        headers={
            "Content-Length": str(len(pcm)),
            "Cache-Control": "no-store",
        },
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
