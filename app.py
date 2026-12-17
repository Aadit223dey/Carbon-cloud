import asyncio
import io
import os
import re
import time
import uuid
from collections import OrderedDict

import requests
from flask import Flask, Response, jsonify, render_template, request, send_from_directory

try:
    import edge_tts
except Exception:
    edge_tts = None

try:
    from gtts import gTTS
except Exception:
    gTTS = None

try:
    import miniaudio
except Exception:
    miniaudio = None

app = Flask(__name__)

# ============================================================
# CONFIG & IN-MEMORY CACHES (KEEP GUNICORN AT --workers 1)
# ============================================================
VALID_MOODS = {
    "IDLE", "LISTENING", "THINKING", "SPEAKING",
    "HAPPY", "ANGRY", "SAD", "SURPRISED",
    "DODGE", "SLEEP", "GOKU",
}

SYSTEM_PROMPT = (
    "You are Carbon (Mark 5), a witty, friendly desktop AI companion robot built with an ESP32 and OLED face "
    "for a school science exhibition. Keep every reply concise (1 to 3 short spoken sentences, under 45 words), "
    "natural to speak aloud, and free of markdown, bullet points, or emojis. "
    "Always start your response with a mood tag in square brackets chosen from: "
    "[HAPPY], [SURPRISED], [ANGRY], [SAD], [THINKING], [GOKU], or [IDLE]. "
    "Example: [HAPPY] Hi! I am Carbon Mark 5, ready to help."
)

AUDIO_CACHE = OrderedDict()   # audio_id -> {"mp3": bytes, "pcm": bytes, "ts": float}
MAX_CACHE_ITEMS = 30
CHAT_SESSIONS = OrderedDict() # session_id -> list of {"role": str, "content": str}
MAX_SESSIONS = 25


# ============================================================
# HELPER FUNCTIONS
# ============================================================
def get_keys():
    gemini = (os.getenv("GEMINI_API_KEY") or "").strip()
    groq = (os.getenv("GROQ_API_KEY") or "").strip()
    return gemini, groq


def clean_for_speech(text: str) -> str:
    text = re.sub(r"[*_`#~>|]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def parse_mood_and_reply(raw: str):
    raw = (raw or "").strip()
    mood = "HAPPY"
    m = re.match(r"^\[(?:MOOD:)?([A-Za-z]+)\]\s*(.*)$", raw, flags=re.DOTALL)
    if m:
        candidate = m.group(1).upper()
        if candidate in VALID_MOODS:
            mood = candidate
        reply = m.group(2).strip()
    else:
        reply = raw

    reply = clean_for_speech(reply)
    if not reply:
        reply = "Systems online and ready!"
    return mood, reply


def ask_gemini(history, api_key: str) -> str:
    models = ["gemini-2.5-flash", "gemini-2.0-flash", "gemini-1.5-flash"]
    contents = []
    for turn in history:
        role = "model" if turn["role"] == "assistant" else "user"
        contents.append({"role": role, "parts": [{"text": turn["content"]}]})

    payload = {
        "system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": contents,
        "generationConfig": {"temperature": 0.7, "maxOutputTokens": 160},
    }

    last_err = None
    for model in models:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model}:generateContent?key={api_key}"
        )
        try:
            resp = requests.post(url, json=payload, timeout=18)
            if resp.status_code == 200:
                data = resp.json()
                text = data["candidates"][0]["content"]["parts"][0]["text"]
                if text:
                    return text
            last_err = f"Gemini {model} HTTP {resp.status_code}"
        except Exception as exc:
            last_err = str(exc)
    raise RuntimeError(last_err or "Gemini request failed")


def ask_groq(history, api_key: str) -> str:
    models = ["llama-3.3-70b-versatile", "llama-3.1-8b-instant"]
    messages = [{"role": "system", "content": SYSTEM_PROMPT}] + history
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    last_err = None
    for model in models:
        payload = {
            "model": model,
            "messages": messages,
            "temperature": 0.7,
            "max_tokens": 160,
        }
        try:
            resp = requests.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers=headers,
                json=payload,
                timeout=18,
            )
            if resp.status_code == 200:
                data = resp.json()
                text = data["choices"][0]["message"]["content"]
                if text:
                    return text
            last_err = f"Groq {model} HTTP {resp.status_code}"
        except Exception as exc:
            last_err = str(exc)
    raise RuntimeError(last_err or "Groq request failed")


def synthesize_mp3(text: str) -> bytes:
    # 1. Primary: Edge-TTS neural voice
    if edge_tts is not None:
        try:
            async def _gen():
                voice = os.getenv("CARBON_VOICE", "en-US-AriaNeural")
                comm = edge_tts.Communicate(text, voice=voice, rate="+6%")
                buf = bytearray()
                async for chunk in comm.stream():
                    if chunk["type"] == "audio":
                        buf.extend(chunk["data"])
                return bytes(buf)

            loop = asyncio.new_event_loop()
            try:
                mp3_bytes = loop.run_until_complete(_gen())
            finally:
                loop.close()
            if mp3_bytes:
                return mp3_bytes
        except Exception as exc:
            app.logger.warning(f"Edge-TTS fallback triggered: {exc}")

    # 2. Fallback: gTTS
    if gTTS is not None:
        buf = io.BytesIO()
        gTTS(text=text, lang="en").write_to_fp(buf)
        return buf.getvalue()

    return b""


def mp3_to_esp32_pcm(mp3_bytes: bytes) -> bytes:
    """Convert MP3 to 8-bit unsigned 8000 Hz mono PCM for ESP32 GPIO 25 DAC."""
    if not mp3_bytes or miniaudio is None:
        return b""
    try:
        decoded = miniaudio.decode(
            mp3_bytes,
            output_format=miniaudio.SampleFormat.SIGNED16,
            nchannels=1,
            sample_rate=8000,
        )
        samples = decoded.samples
        if not samples:
            return b""

        # Normalize loudness cleanly so the PAM8403 sounds clear without clipping
        peak = max(abs(s) for s in samples) or 1
        gain = min(2.2, 29000.0 / peak)
        out = bytearray(len(samples))
        for i, s in enumerate(samples):
            val = int(s * gain)
            if val > 32767:
                val = 32767
            elif val < -32768:
                val = -32768
            out[i] = (val >> 8) + 128
        return bytes(out)
    except Exception as exc:
        app.logger.warning(f"PCM conversion failed: {exc}")
        return b""


def store_audio(mp3_bytes: bytes, pcm_bytes: bytes) -> str:
    audio_id = uuid.uuid4().hex[:10]
    AUDIO_CACHE[audio_id] = {
        "mp3": mp3_bytes,
        "pcm": pcm_bytes,
        "ts": time.time(),
    }
    while len(AUDIO_CACHE) > MAX_CACHE_ITEMS:
        AUDIO_CACHE.popitem(last=False)
    return audio_id


# ============================================================
# ROUTES
# ============================================================
@app.route("/")
def index():
    # Works whether index.html is inside templates/ OR in the repo root
    if os.path.exists(os.path.join(app.root_path, "templates", "index.html")):
        return render_template("index.html")
    return send_from_directory(app.root_path, "index.html")


@app.route("/api/health")
def health():
    gemini, groq = get_keys()
    return jsonify({
        "status": "ok",
        "gemini_ready": bool(gemini),
        "groq_ready": bool(groq),
        "pcm_ready": miniaudio is not None,
        "cached_clips": len(AUDIO_CACHE),
    })


@app.route("/api/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True) or {}
    message = (data.get("message") or "").strip()
    session_id = (data.get("session_id") or "default").strip()[:32]
    need_pcm = bool(data.get("need_pcm", True))

    if not message:
        return jsonify({"error": "Message is empty."}), 400

    gemini_key, groq_key = get_keys()
    if not gemini_key and not groq_key:
        return jsonify({
            "error": "No API keys found! Set GEMINI_API_KEY and/or GROQ_API_KEY in Render -> Environment."
        }), 500

    history = CHAT_SESSIONS.get(session_id, [])
    history.append({"role": "user", "content": message})
    history = history[-10:]  # Keep last 5 exchanges

    raw_reply = None
    provider = None
    errors = []

    if gemini_key:
        try:
            raw_reply = ask_gemini(history, gemini_key)
            provider = "Gemini"
        except Exception as exc:
            errors.append(str(exc))

    if raw_reply is None and groq_key:
        try:
            raw_reply = ask_groq(history, groq_key)
            provider = "Groq"
        except Exception as exc:
            errors.append(str(exc))

    if raw_reply is None:
        return jsonify({"error": "AI failed: " + " | ".join(errors)}), 502

    mood, reply = parse_mood_and_reply(raw_reply)
    history.append({"role": "assistant", "content": reply})
    CHAT_SESSIONS[session_id] = history[-10:]
    while len(CHAT_SESSIONS) > MAX_SESSIONS:
        CHAT_SESSIONS.popitem(last=False)

    # Generate audio
    mp3_bytes = synthesize_mp3(reply)
    pcm_bytes = mp3_to_esp32_pcm(mp3_bytes) if (need_pcm and mp3_bytes) else b""
    audio_id = store_audio(mp3_bytes, pcm_bytes) if mp3_bytes else ""

    return jsonify({
        "reply": reply,
        "mood": mood,
        "provider": provider,
        "audio_id": audio_id,
        "has_mp3": bool(mp3_bytes),
        "has_pcm": bool(pcm_bytes),
        "mp3_url": f"/api/audio_mp3/{audio_id}" if mp3_bytes else "",
        "pcm_url": f"/api/audio/{audio_id}" if pcm_bytes else "",
    })


@app.route("/api/audio/<audio_id>")
def get_esp32_pcm(audio_id):
    item = AUDIO_CACHE.get(audio_id)
    if not item or not item.get("pcm"):
        return Response("Audio clip not found", status=404)
    return Response(
        item["pcm"],
        mimetype="application/octet-stream",
        headers={"Content-Length": str(len(item["pcm"])), "Cache-Control": "no-store"},
    )


@app.route("/api/audio_mp3/<audio_id>")
def get_phone_mp3(audio_id):
    item = AUDIO_CACHE.get(audio_id)
    if not item or not item.get("mp3"):
        return Response("Audio clip not found", status=404)
    return Response(
        item["mp3"],
        mimetype="audio/mpeg",
        headers={"Content-Length": str(len(item["mp3"])), "Cache-Control": "no-store"},
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port)
