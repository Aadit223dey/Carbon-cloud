import os
import re
import io
import math
import time
import wave
import array
import shutil
import threading
import subprocess
import requests
from collections import OrderedDict
from flask import Flask, jsonify, request, Response, render_template_string
from gtts import gTTS

app = Flask(__name__)

VALID_MOODS = {
    "idle", "dodge", "shy", "happy", "love", "sad", "angry", "goku",
    "surprised", "listening", "thinking", "speaking",
    "drowsy1", "drowsy2", "drowsy3", "sleepy",
}

PRESET_CLIPS = {
    "boot": ("Carbon is online and ready!", "happy"),
    "tap0": ("Ouch! Hey, why did you hit my head?", "dodge"),
    "tap1": ("Ow! Hey, watch the head!", "dodge"),
    "tap2": ("Oof! That actually hurt a little.", "dodge"),
    "ang0": ("Hey, stop hitting me! I am getting angry now.", "angry"),
    "ang1": ("Seriously, stop poking my head! You are testing my patience.", "angry"),
    "wrn0": ("Final warning! Tap me one more time and you will regret it.", "angry"),
    "wrn1": ("Last warning! Do not push me to seven!", "angry"),
    "gok0": ("Alright, you asked for this. Super Saiyan mode activated!", "goku"),
    "gok1": ("My power level is rising! You have unlocked my final form!", "goku"),
    "clp0": ("Whoa! Who is there? What was that sound?", "dodge"),
    "clp1": ("Yikes! What was that loud noise?", "dodge"),
    "shy0": ("Oh, hey, you are making me shy.", "shy"),
    "shy1": ("Aww, stop it, I am blushing right now.", "shy"),
    "hap0": ("Hehe, thank you for petting me! That feels nice.", "happy"),
    "hap1": ("Yay, I love that! You are pretty cool.", "happy"),
    "lov0": ("Aww, you are so good to me! Best human ever.", "love"),
    "lov1": ("You are so kind! I really appreciate you.", "love"),
    "dr10": ("Mmm, that is actually really relaxing.", "drowsy1"),
    "dr20": ("Yawn, my eyelids are getting kinda heavy.", "drowsy2"),
    "dr30": ("Mmm, almost asleep.", "drowsy3"),
    "slp0": ("Goodnight, wake me up if you need me.", "sleepy"),
    "hwk0": ("Whoa! Wait, I almost fell asleep right there!", "surprised"),
    "swk0": ("Whoa! Okay, okay, I am up!", "surprised"),
}

state_lock = threading.Lock()
carbon_state = {
    "mode": "idle",
    "post_mood": "idle",
    "reply": "",
    "reply_id": 0,
    "audio_id": 0,
    "audio_url": "",
    "audio_output": "hardware",  # "hardware" (ESP32 PAM8403) | "phone" (Mobile browser)
    "server_seq": 0,
    "speech_only": False,
    "updated_at": time.time(),
}
robot_status = {"esp_last_seen": 0.0}

audio_lock = threading.Lock()
prewarm_lock = threading.Lock()
prewarm_started = False
preset_audio = {}
audio_by_id = OrderedDict()
MAX_CHAT_AUDIO = 15
FFMPEG_BIN = None
last_tts_error = ""


def get_ffmpeg_bin():
    global FFMPEG_BIN
    if FFMPEG_BIN:
        return FFMPEG_BIN
    path = shutil.which("ffmpeg")
    if path:
        FFMPEG_BIN = path
        return path
    try:
        import imageio_ffmpeg
        FFMPEG_BIN = imageio_ffmpeg.get_ffmpeg_exe()
        return FFMPEG_BIN
    except Exception:
        return None


def build_goku_powerup_pcm16(sr=22050, duration=1.35):
    """Realistic human vocal-tract Goku 'HAAAAAHHHHH!!' climbing scream + aura echo."""
    n = int(sr * duration)
    raw = [0.0] * n
    phase = 0.0
    prev_g = 0.0
    cycles = 0
    seed = 733199

    f_st = [[0.0, 0.0, 0.0, 0.0] for _ in range(3)]
    f_co = [(0.0, 0.0, 0.0, 0.0)] * 3

    def set_formant(idx, fc, bw):
        w0 = 2.0 * math.pi * fc / sr
        q = max(1.5, fc / bw)
        alpha = math.sin(w0) / (2.0 * q)
        inv = 1.0 / (1.0 + alpha)
        f_co[idx] = (alpha * inv, -alpha * inv, (-2.0 * math.cos(w0)) * inv, (1.0 - alpha) * inv)

    for i in range(n):
        p = i / n
        if (i & 63) == 0:
            set_formant(0, 760.0 + 170.0 * p, 115.0)
            set_formant(1, 1180.0 + 210.0 * p, 145.0)
            set_formant(2, 2650.0 + 320.0 * p, 240.0)

        if p < 0.08:
            env = p / 0.08
        elif p > 0.90:
            env = (1.0 - p) / 0.10
        else:
            env = 0.72 + 0.28 * ((p - 0.08) / 0.82)

        seed = (1103515245 * seed + 12345) & 0x7FFFFFFF
        noise = (seed / 0x7FFFFFFF) * 2.0 - 1.0

        vib = (5.5 + 8.0 * p) * math.sin(2.0 * math.pi * (5.8 + 1.8 * p) * (i / sr))
        f0 = 205.0 + 230.0 * (p ** 1.15) + vib + noise * (3.5 + 6.0 * p)

        phase += f0 / sr
        if phase >= 1.0:
            phase -= 1.0
            cycles += 1

        if phase < 0.42:
            g = 0.5 * (1.0 - math.cos(math.pi * phase / 0.42))
        elif phase < 0.58:
            g = math.cos(0.5 * math.pi * (phase - 0.42) / 0.16)
        else:
            g = 0.0

        grit = 1.0 if (cycles & 1) == 0 else (1.0 - 0.42 * p)
        glottal_deriv = (g - prev_g) * 6.5 * grit
        prev_g = g

        breath_amt = 0.55 * math.exp(-p * 18.0) + 0.14 * (0.4 + 0.6 * p)
        src = glottal_deriv + noise * breath_amt

        voiced = 0.0
        gains = (1.0, 0.78, 0.52)
        for k in range(3):
            b0, b2, a1, a2 = f_co[k]
            x1, x2, y1, y2 = f_st[k]
            y = b0 * src + b2 * x2 - a1 * y1 - a2 * y2
            f_st[k][0], f_st[k][1], f_st[k][2], f_st[k][3] = src, x1, y, y1
            voiced += y * gains[k]

        raw[i] = math.tanh(voiced * (1.25 + 0.85 * p)) * env * 0.78

    d1, d2 = int(sr * 0.065), int(sr * 0.130)
    out = array.array("h", [0] * n)
    for i in range(n):
        s = raw[i]
        if i >= d1:
            s += 0.24 * raw[i - d1]
        if i >= d2:
            s += 0.11 * raw[i - d2]
        out[i] = int(max(-0.90, min(0.90, s)) * 32767)
    return out


def pcm16_to_wav_bytes(samples_i16, sr=22050):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(samples_i16.tobytes())
    return buf.getvalue()


def pcm16_22k_to_u8_11k(samples_i16):
    """Box-filtered 2:1 downsample: 22,050 Hz 16-bit -> 11,025 Hz unsigned 8-bit."""
    n_out = len(samples_i16) // 2
    out = bytearray(n_out)
    for i in range(n_out):
        avg = (samples_i16[2 * i] + samples_i16[2 * i + 1]) >> 1
        val = int((avg * 0.88) / 256.0) + 128
        if val < 0:
            val = 0
        elif val > 255:
            val = 255
        out[i] = val
    return bytes(out)


def mood_ffmpeg_filter(mood, simple=False):
    """Small-speaker EQ: cuts bass rattle (<220Hz), levels speech, stops clipping."""
    m = (mood or "idle").lower()
    if simple:
        tail = "highpass=f=220,lowpass=f=3800,volume=0.88"
    else:
        tail = (
            "highpass=f=220,lowpass=f=3800,"
            "acompressor=threshold=0.16:ratio=3:attack=5:release=60:makeup=2,"
            "alimiter=limit=0.86:level=disabled"
        )
    if m == "goku":
        return f"aresample=24000,asetrate=24000*0.92,aresample=24000,atempo=1.08,{tail}"
    if m == "angry":
        return f"aresample=24000,asetrate=24000*0.96,aresample=24000,atempo=1.10,{tail}"
    if m in ("sad", "sleepy", "drowsy1", "drowsy2", "drowsy3"):
        return f"aresample=24000,asetrate=24000*0.98,aresample=24000,atempo=0.95,{tail}"
    if m in ("shy", "happy", "love"):
        return f"aresample=24000,asetrate=24000*1.16,aresample=24000,atempo=0.92,{tail}"
    return f"aresample=24000,asetrate=24000*1.12,aresample=24000,atempo=0.94,{tail}"


def synthesize_voice(text, mood="idle", max_duration=None):
    """Synthesize clean 22.05k WAV (phone) + 11.025k 8-bit PCM (ESP32 speaker).
    max_duration=None allows full-length unlimited streaming replies.
    """
    global last_tts_error
    clean_text = re.sub(r"[*_`#~\[\]]+", "", str(text or "")).strip()
    if not clean_text:
        return None
    ffmpeg_bin = get_ffmpeg_bin()
    if not ffmpeg_bin:
        last_tts_error = "ffmpeg binary not found"
        return None
    m = (mood or "idle").lower()

    try:
        mp3_buf = io.BytesIO()
        gTTS(text=clean_text, lang="en", tld="com", slow=False).write_to_fp(mp3_buf)
        mp3_bytes = mp3_buf.getvalue()

        proc = None
        for simple_mode in (False, True):
            cmd = [
                ffmpeg_bin, "-hide_banner", "-loglevel", "error",
                "-f", "mp3", "-i", "pipe:0",
                "-af", mood_ffmpeg_filter(m, simple=simple_mode),
            ]
            if max_duration is not None:
                cmd.extend(["-t", str(max_duration)])
            cmd.extend([
                "-f", "s16le", "-acodec", "pcm_s16le", "-ar", "22050", "-ac", "1",
                "pipe:1",
            ])
            proc = subprocess.run(cmd, input=mp3_bytes, capture_output=True, timeout=35)
            if proc.returncode == 0 and proc.stdout:
                break
            last_tts_error = (proc.stderr.decode("utf-8", errors="ignore") or f"rc={proc.returncode}").strip()

        if not proc or proc.returncode != 0 or not proc.stdout:
            return None

        last_tts_error = ""
        speech_i16 = array.array("h")
        speech_i16.frombytes(proc.stdout)

        if m == "goku":
            intro = build_goku_powerup_pcm16(sr=22050, duration=1.35)
            pause = array.array("h", [0] * int(22050 * 0.10))
            combined = array.array("h")
            combined.extend(intro)
            combined.extend(pause)
            combined.extend(speech_i16)
            if max_duration is not None:
                max_samples = int(22050 * max_duration)
                if len(combined) > max_samples:
                    combined = combined[:max_samples]
            final_i16 = combined
        else:
            final_i16 = speech_i16

        return {
            "wav22": pcm16_to_wav_bytes(final_i16, sr=22050),
            "pcm11": pcm16_22k_to_u8_11k(final_i16),
        }
    except Exception as exc:
        last_tts_error = str(exc)
        print(f"[TTS ERROR] {exc}", flush=True)
        return None


def get_or_build_preset(cid):
    if cid not in PRESET_CLIPS:
        return None
    with audio_lock:
        if cid in preset_audio:
            return preset_audio[cid]
    text, mood = PRESET_CLIPS[cid]
    # Keep short flash-cached presets within the 48 KB ESP32 preset buffer
    bundle = synthesize_voice(text, mood=mood, max_duration=4.4)
    if bundle:
        with audio_lock:
            preset_audio[cid] = bundle
    return bundle


def prewarm_presets():
    global prewarm_started
    get_ffmpeg_bin()
    for cid in PRESET_CLIPS:
        try:
            get_or_build_preset(cid)
        except Exception:
            pass
    print(f"[PREWARM] Ready: {len(preset_audio)}/{len(PRESET_CLIPS)} reaction voices cached.", flush=True)
    if len(preset_audio) < len(PRESET_CLIPS):
        with prewarm_lock:
            prewarm_started = False


def ensure_prewarm_started():
    """Starts background pre-caching safely inside the live Gunicorn worker (never duplicates)."""
    global prewarm_started
    if len(preset_audio) >= len(PRESET_CLIPS):
        return
    with prewarm_lock:
        if prewarm_started:
            return
        prewarm_started = True
    threading.Thread(target=prewarm_presets, daemon=True).start()


def store_chat_audio(bundle):
    if not bundle:
        return 0
    with state_lock:
        carbon_state["audio_id"] += 1
        aid = carbon_state["audio_id"]
    with audio_lock:
        audio_by_id[aid] = bundle
        if len(audio_by_id) > MAX_CHAT_AUDIO:
            audio_by_id.popitem(last=False)
    return aid


def set_state(mode=None, reply=None, post_mood=None, speech_only=False,
              bump_seq=True, audio_output=None, voice_mood=None, preset_cid=None):
    aid = None
    aurl = None

    if preset_cid and preset_cid in PRESET_CLIPS:
        get_or_build_preset(preset_cid)
        aurl = f"/preset/{preset_cid}.wav"
    elif reply is not None:
        # Unlimited speech duration for chat and /speak
        bundle = synthesize_voice(reply, mood=voice_mood or mode or "idle", max_duration=None)
        if bundle:
            aid = store_chat_audio(bundle)
            aurl = f"/audio/{aid}.wav"

    with state_lock:
        if mode is not None:
            m = str(mode).strip().lower()
            if m in VALID_MOODS:
                carbon_state["mode"] = m
        if post_mood is not None:
            pm = str(post_mood).strip().lower()
            carbon_state["post_mood"] = pm if pm in VALID_MOODS else "idle"
        if audio_output in ("hardware", "phone"):
            carbon_state["audio_output"] = audio_output
        if reply is not None:
            carbon_state["reply"] = str(reply)
            carbon_state["reply_id"] += 1
            carbon_state["speech_only"] = bool(speech_only)
        if aurl is not None:
            carbon_state["audio_url"] = aurl
        if bump_seq:
            carbon_state["server_seq"] += 1
        carbon_state["updated_at"] = time.time()
        snap = dict(carbon_state)
        if aid is not None:
            snap["audio_id"] = aid
        return snap


@app.route("/health", methods=["GET"])
def health():
    ensure_prewarm_started()
    return jsonify({
        "status": "ok",
        "ffmpeg_ready": bool(get_ffmpeg_bin()),
        "presets_cached": len(preset_audio),
        "presets_total": len(PRESET_CLIPS),
        "last_error": last_tts_error,
    })


@app.route("/robot/status", methods=["GET"])
def get_robot_status():
    now = time.time()
    with state_lock:
        last_seen = robot_status["esp_last_seen"]
        mode = carbon_state["mode"]
        out = carbon_state["audio_output"]
    age = (now - last_seen) if last_seen > 0 else None
    return jsonify({
        "online": (age is not None and age <= 12.0),
        "last_seen_sec": round(age, 1) if age is not None else None,
        "mode": mode,
        "audio_output": out,
    })


@app.route("/audio/output", methods=["POST"])
def set_audio_output():
    data = request.get_json(silent=True) or {}
    target = (data.get("output") or "").strip().lower()
    if target not in ("hardware", "phone"):
        return jsonify({"error": "output must be 'hardware' or 'phone'"}), 400
    return jsonify(set_state(audio_output=target, bump_seq=False))


@app.route("/preset/<cid>.pcm", methods=["GET"])
def serve_preset_pcm(cid):
    item = get_or_build_preset(cid)
    if not item:
        return jsonify({"error": "Preset not found", "last_error": last_tts_error}), 404
    return Response(
        item["pcm11"],
        mimetype="application/octet-stream",
        headers={"Content-Length": str(len(item["pcm11"])), "Cache-Control": "no-store"},
    )


@app.route("/preset/<cid>.wav", methods=["GET"])
def serve_preset_wav(cid):
    item = get_or_build_preset(cid)
    if not item:
        return jsonify({"error": "Preset not found", "last_error": last_tts_error}), 404
    return Response(
        item["wav22"],
        mimetype="audio/wav",
        headers={"Content-Length": str(len(item["wav22"])), "Cache-Control": "no-store"},
    )


@app.route("/audio/<int:aid>.pcm", methods=["GET"])
def serve_pcm11(aid):
    with audio_lock:
        item = audio_by_id.get(aid)
    if not item:
        return jsonify({"error": "Audio clip expired"}), 404
    return Response(
        item["pcm11"],
        mimetype="application/octet-stream",
        headers={"Content-Length": str(len(item["pcm11"])), "Cache-Control": "no-store"},
    )


@app.route("/audio/<int:aid>.wav", methods=["GET"])
def serve_wav22(aid):
    with audio_lock:
        item = audio_by_id.get(aid)
    if not item:
        return jsonify({"error": "Audio clip expired"}), 404
    return Response(
        item["wav22"],
        mimetype="audio/wav",
        headers={"Content-Length": str(len(item["wav22"])), "Cache-Control": "no-store"},
    )


@app.route("/state", methods=["GET", "POST"])
def state():
    if request.method == "POST":
        data = request.get_json(silent=True) or {}
        return jsonify(set_state(
            mode=data.get("mode"),
            reply=data.get("reply"),
            post_mood=data.get("post_mood"),
            audio_output=data.get("audio_output"),
            speech_only=False,
            bump_seq=True,
        ))

    ensure_prewarm_started()
    ua = (request.headers.get("User-Agent") or "").lower()
    src = (request.args.get("device") or request.headers.get("X-Device") or "").lower()
    if "esp32" in ua or src == "esp32":
        with state_lock:
            robot_status["esp_last_seen"] = time.time()

    with state_lock:
        return jsonify(dict(carbon_state))


@app.route("/react", methods=["POST"])
def react():
    data = request.get_json(silent=True) or {}
    cid = (data.get("clip_id") or "").strip()
    mode = (data.get("mode") or "idle").strip().lower()
    text = (data.get("text") or "").strip()

    with state_lock:
        robot_status["esp_last_seen"] = time.time()

    if cid in PRESET_CLIPS:
        p_text, p_mood = PRESET_CLIPS[cid]
        return jsonify(set_state(
            mode=mode or p_mood,
            reply=p_text,
            post_mood=mode or p_mood,
            speech_only=True,
            bump_seq=False,
            preset_cid=cid,
        ))
    return jsonify(set_state(
        mode=mode,
        reply=text if text else None,
        post_mood=mode,
        voice_mood=mode,
        speech_only=True,
        bump_seq=False,
    ))


@app.route("/speak", methods=["POST"])
def speak():
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or data.get("reply") or "").strip()
    mood = (data.get("mode") or "idle").strip().lower()
    if not text:
        return jsonify({"error": "Missing 'text' field"}), 400
    return jsonify(set_state(
        mode="speaking",
        reply=text,
        post_mood=mood,
        voice_mood=mood,
        speech_only=False,
        bump_seq=True,
    ))


@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True) or {}
    prompt = (data.get("prompt") or "").strip()
    if not prompt:
        return jsonify({"error": "Missing 'prompt' field"}), 400

    set_state(mode="thinking", post_mood="idle", bump_seq=True)

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        fallback = f"I heard {prompt}. Add your Gemini API key in Render to unlock full answers."
        return jsonify(set_state(mode="speaking", reply=fallback, post_mood="idle", voice_mood="idle", bump_seq=True))

    primary_model = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"
    candidate_models = [primary_model]
    if primary_model != "gemini-3.6-flash":
        candidate_models.append("gemini-3.6-flash")

    system_prompt = (
        "You are Carbon, a lively, warm desktop companion robot like EMO. "
        "Start EVERY reply with exactly ONE mood tag from this list based on the user's message: "
        "[MOOD:idle] for normal questions or facts, "
        "[MOOD:happy] for thank you, greetings, excitement, or good news, "
        "[MOOD:shy] for compliments like 'you are cute', 'you are awesome', or praise, "
        "[MOOD:love] for deep affection like 'I love you' or 'best friend', "
        "[MOOD:sad] for insults or mean remarks like 'you are bad' or 'you know nothing', "
        "[MOOD:surprised] for shocking facts, "
        "[MOOD:angry] only if playfully provoked. "
        "After the tag, reply naturally for speaking aloud with no markdown, bullet points, asterisks, or emojis. "
        "For normal chat or quick questions, answer in 1 to 2 complete spoken sentences. "
        "If the user asks for details, an explanation, a story, or a step-by-step answer, give a clear, complete spoken answer "
        "and always finish your final sentence cleanly.\n\n"
        f"User: {prompt}"
    )

    last_error = ""
    for model_name in candidate_models:
        try:
            gen_cfg = {
                "temperature": 0.7,
                "maxOutputTokens": 1024,
            }
            payload = {
                "contents": [{"parts": [{"text": system_prompt}]}],
                "generationConfig": gen_cfg,
            }
            url = (
                "https://generativelanguage.googleapis.com/v1beta/models/"
                f"{model_name}:generateContent?key={api_key}"
            )
            resp = requests.post(url, json=payload, timeout=25)
            if resp.status_code == 404:
                last_error = f"Model {model_name} unavailable"
                continue
            resp.raise_for_status()
            body = resp.json()
            parts = (
                body.get("candidates", [{}])[0]
                .get("content", {})
                .get("parts", [])
            )
            raw_text = "".join(
                p.get("text", "") for p in parts if isinstance(p, dict) and not p.get("thought")
            ).strip()

            detected_mood = "idle"
            match = re.match(r"^\[MOOD:([a-zA-Z]+)\]\s*", raw_text)
            if match:
                tag = match.group(1).lower()
                if tag in VALID_MOODS:
                    detected_mood = tag
                reply_text = raw_text[match.end():].strip()
            else:
                reply_text = raw_text
            if not reply_text:
                reply_text = "I heard you, but did not get a clear response."
            return jsonify(set_state(
                mode="speaking",
                reply=reply_text,
                post_mood=detected_mood,
                voice_mood=detected_mood,
                speech_only=False,
                bump_seq=True,
            ))
        except Exception as exc:
            last_error = str(exc)

    err_reply = "I ran into a brief network hiccup reaching the AI server."
    updated = set_state(mode="speaking", reply=err_reply, post_mood="sad", voice_mood="sad", bump_seq=True)
    updated["detail"] = last_error
    return jsonify(updated), 502


CARBON_UI_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no" />
  <title>CARBON — Autonomous AI Companion</title>
  <style>
    :root {
      --bg-0: #060709;
      --border: rgba(255, 255, 255, 0.09);
      --border-strong: rgba(255, 255, 255, 0.16);
      --text-primary: #f4f5f7;
      --text-secondary: #98a0ad;
      --text-muted: #5d6470;
      --silver: #d4d8e0;
    }

    * { box-sizing: border-box; margin: 0; padding: 0; -webkit-tap-highlight-color: transparent; }

    html, body {
      height: 100%; width: 100%; background: var(--bg-0); color: var(--text-primary);
      font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "Inter", "Segoe UI", Roboto, sans-serif;
      overflow: hidden; -webkit-font-smoothing: antialiased;
    }

    .backdrop {
      position: fixed; inset: 0; pointer-events: none; z-index: 0;
      background:
        radial-gradient(60% 45% at 50% 42%, rgba(220, 226, 238, 0.075) 0%, rgba(120, 128, 145, 0.025) 42%, transparent 75%),
        radial-gradient(90% 70% at 50% 100%, rgba(190, 198, 214, 0.04) 0%, transparent 60%),
        linear-gradient(180deg, #060709 0%, #0a0b0f 55%, #060709 100%);
    }

    .grid-overlay {
      position: fixed; inset: 0; pointer-events: none; z-index: 0;
      background-image:
        linear-gradient(rgba(255, 255, 255, 0.022) 1px, transparent 1px),
        linear-gradient(90deg, rgba(255, 255, 255, 0.022) 1px, transparent 1px);
      background-size: 56px 56px;
      mask-image: radial-gradient(circle at 50% 44%, rgba(0,0,0,0.65) 0%, transparent 72%);
      -webkit-mask-image: radial-gradient(circle at 50% 44%, rgba(0,0,0,0.65) 0%, transparent 72%);
    }

    .app {
      position: relative; z-index: 1; height: 100dvh; width: 100%; max-width: 980px; margin: 0 auto;
      display: flex; flex-direction: column; justify-content: space-between; padding: 18px 22px 22px;
      transition: filter 0.45s cubic-bezier(0.2, 0.8, 0.2, 1), opacity 0.45s ease;
    }

    .app.locked header, .app.locked footer, .app.locked .status-stack {
      opacity: 0.14; filter: blur(10px); pointer-events: none; user-select: none;
    }
    .app.locked .orb-stage { opacity: 0.55; filter: blur(3px); pointer-events: none; }

    .connect-gate {
      position: fixed; inset: 0; z-index: 50; display: flex; align-items: center; justify-content: center;
      padding: 20px; background: rgba(6, 7, 9, 0.52); backdrop-filter: blur(10px); -webkit-backdrop-filter: blur(10px);
      transition: opacity 0.4s ease, visibility 0.4s ease;
    }
    .connect-gate.hidden { opacity: 0; visibility: hidden; pointer-events: none; }

    .gate-card {
      width: 100%; max-width: 410px; padding: 28px 24px 22px; border-radius: 24px;
      background: linear-gradient(180deg, rgba(24, 26, 33, 0.92) 0%, rgba(12, 14, 19, 0.95) 100%);
      border: 1px solid rgba(255, 255, 255, 0.13);
      box-shadow: 0 32px 80px rgba(0, 0, 0, 0.78), inset 0 1px 0 rgba(255, 255, 255, 0.12);
      text-align: center; display: flex; flex-direction: column; align-items: center; gap: 15px;
    }

    .gate-emblem {
      width: 52px; height: 52px; border-radius: 50%; position: relative;
      background: radial-gradient(circle at 32% 28%, #ffffff 0%, #c6ccd8 30%, #3a3f4b 72%, #0e1015 100%);
      box-shadow: 0 0 0 1px rgba(255,255,255,0.22), 0 12px 32px rgba(0,0,0,0.7);
    }
    .gate-emblem::after {
      content: ""; position: absolute; inset: -7px; border-radius: 50%;
      border: 1px solid rgba(255, 255, 255, 0.12); animation: ringPulse 2.8s ease-out infinite;
    }
    @keyframes ringPulse { 0% { transform: scale(0.96); opacity: 0.75; } 100% { transform: scale(1.24); opacity: 0; } }

    .gate-eyebrow {
      font-size: 10.5px; font-weight: 600; letter-spacing: 0.22em; text-transform: uppercase;
      color: var(--text-secondary); padding: 4px 11px; border-radius: 999px;
      background: rgba(255, 255, 255, 0.04); border: 1px solid var(--border);
    }
    .gate-title { font-size: 22px; font-weight: 600; letter-spacing: -0.02em; color: #ffffff; }
    .gate-desc { font-size: 13.5px; line-height: 1.5; color: var(--text-secondary); max-width: 320px; }

    .telemetry-box {
      width: 100%; padding: 12px 14px; border-radius: 14px; background: rgba(255, 255, 255, 0.03);
      border: 1px solid var(--border); display: flex; flex-direction: column; gap: 8px; text-align: left;
    }
    .telemetry-row { display: flex; align-items: center; justify-content: space-between; font-size: 12px; color: var(--text-secondary); }
    .telemetry-val { display: inline-flex; align-items: center; gap: 7px; font-weight: 500; color: var(--text-primary); }

    .output-switch {
      display: inline-flex; align-items: center; padding: 3px; border-radius: 999px;
      background: rgba(255, 255, 255, 0.05); border: 1px solid var(--border-strong);
      backdrop-filter: blur(16px); -webkit-backdrop-filter: blur(16px);
    }
    .output-opt {
      border: none; background: transparent; color: var(--text-secondary);
      font-size: 11.5px; font-weight: 600; padding: 6px 12px; border-radius: 999px;
      cursor: pointer; transition: all 0.2s ease; white-space: nowrap;
    }
    .output-opt.active {
      background: linear-gradient(180deg, #ffffff 0%, #d4d8e0 100%);
      color: #090a0d; box-shadow: 0 2px 10px rgba(0,0,0,0.4);
    }

    .connect-btn {
      width: 100%; height: 46px; border-radius: 14px; border: 1px solid rgba(255, 255, 255, 0.85);
      background: linear-gradient(180deg, #ffffff 0%, #d2d7e0 100%); color: #08090c;
      font-size: 14px; font-weight: 600; cursor: pointer; display: inline-flex; align-items: center; justify-content: center;
      box-shadow: 0 10px 30px rgba(0, 0, 0, 0.45);
    }
    .connect-btn:disabled { opacity: 0.65; cursor: wait; }
    .gate-feedback { font-size: 12px; min-height: 18px; color: var(--text-secondary); line-height: 1.45; }
    .demo-bypass {
      background: transparent; border: none; color: var(--text-muted); font-size: 12px;
      text-decoration: underline; text-underline-offset: 3px; cursor: pointer; padding: 4px 8px; display: none;
    }
    .demo-bypass.visible { display: inline-block; }

    header { display: flex; align-items: center; justify-content: space-between; gap: 10px; flex-wrap: wrap; }
    .brand { display: flex; align-items: center; gap: 10px; }
    .brand-mark {
      width: 26px; height: 26px; border-radius: 50%;
      background: radial-gradient(circle at 32% 28%, #ffffff 0%, #b5bcc8 36%, #343842 75%, #111318 100%);
      box-shadow: 0 0 0 1px rgba(255,255,255,0.18), 0 4px 14px rgba(0,0,0,0.6);
    }
    .brand-name { font-size: 13px; font-weight: 600; letter-spacing: 0.22em; }
    .brand-sub { font-size: 10.5px; color: var(--text-muted); letter-spacing: 0.04em; }
    .header-controls { display: flex; align-items: center; gap: 8px; }

    .esp-pill {
      display: inline-flex; align-items: center; gap: 7px; padding: 7px 11px; border-radius: 999px;
      background: rgba(255, 255, 255, 0.035); border: 1px solid var(--border); font-size: 11px; font-weight: 500;
      color: var(--text-secondary); cursor: pointer;
    }
    .dot { width: 6px; height: 6px; border-radius: 50%; background: #6b7280; transition: all 0.25s ease; }
    .dot.live { background: #f4f5f7; box-shadow: 0 0 10px rgba(255, 255, 255, 0.9); }

    main { flex: 1; min-height: 0; display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 10px; }
    .orb-stage { position: relative; width: min(340px, 68vw, 40vh); height: min(340px, 68vw, 40vh); display: flex; align-items: center; justify-content: center; }
    #orbCanvas { width: 100%; height: 100%; display: block; }
    .orb-shadow {
      position: absolute; bottom: 4%; width: 54%; height: 14px; border-radius: 50%;
      background: radial-gradient(ellipse at center, rgba(0,0,0,0.85) 0%, rgba(0,0,0,0.25) 55%, transparent 80%);
      filter: blur(7px); pointer-events: none;
    }

    .status-stack { display: flex; flex-direction: column; align-items: center; text-align: center; gap: 9px; max-width: 620px; width: 100%; padding: 0 8px; }
    .state-badge {
      display: inline-flex; align-items: center; gap: 8px; padding: 5px 13px; border-radius: 999px;
      background: rgba(255, 255, 255, 0.04); border: 1px solid var(--border);
      font-size: 11px; font-weight: 600; letter-spacing: 0.16em; text-transform: uppercase; color: var(--silver);
    }
    .reply-text { font-size: clamp(14px, 2vw, 16px); line-height: 1.5; color: #d6dae2; min-height: 44px; max-height: 120px; overflow-y: auto; }
    .reply-text.muted { color: var(--text-muted); font-size: 13px; }

    footer { display: flex; flex-direction: column; align-items: center; gap: 11px; width: 100%; }
    .mood-strip { display: flex; align-items: center; justify-content: center; flex-wrap: wrap; gap: 6px; max-width: 720px; }
    .mood-chip {
      padding: 5px 11px; border-radius: 999px; border: 1px solid var(--border); background: rgba(255, 255, 255, 0.025);
      color: var(--text-secondary); font-size: 11.5px; font-weight: 500; cursor: pointer;
    }
    .mood-chip.active { background: rgba(244, 245, 247, 0.14); color: #ffffff; border-color: rgba(255, 255, 255, 0.34); }

    .command-bar {
      width: 100%; max-width: 640px; display: flex; align-items: center; gap: 8px; padding: 7px 8px 7px 14px;
      border-radius: 18px; background: linear-gradient(180deg, rgba(26, 28, 35, 0.86) 0%, rgba(15, 17, 22, 0.92) 100%);
      border: 1px solid var(--border-strong); box-shadow: 0 18px 48px rgba(0, 0, 0, 0.65);
    }
    .command-input { flex: 1; background: transparent; border: none; outline: none; color: var(--text-primary); font-size: 14.5px; font-family: inherit; padding: 6px 2px; }
    .command-input::placeholder { color: var(--text-muted); }
    .icon-btn {
      width: 38px; height: 38px; border-radius: 12px; border: 1px solid var(--border); background: rgba(255, 255, 255, 0.04);
      color: var(--silver); display: inline-flex; align-items: center; justify-content: center; cursor: pointer; flex-shrink: 0;
    }
    .icon-btn.recording { background: #f4f5f7; color: #090a0d; border-color: #ffffff; }
    .send-btn {
      height: 38px; padding: 0 16px; border-radius: 12px; border: 1px solid rgba(255, 255, 255, 0.75);
      background: linear-gradient(180deg, #ffffff 0%, #cfd4de 100%); color: #090a0d; font-size: 13px; font-weight: 600; cursor: pointer;
    }

    @media (max-width: 560px) {
      .app { padding: 12px 12px 16px; }
      .brand-sub, .esp-pill { display: none; }
      .output-opt { font-size: 11px; padding: 6px 9px; }
    }
  </style>
</head>
<body>
  <div class="backdrop"></div>
  <div class="grid-overlay"></div>

  <div id="connectGate" class="connect-gate" role="dialog" aria-modal="true">
    <div class="gate-card">
      <div class="gate-emblem"></div>
      <div class="gate-eyebrow">CARBON MARK 5 · HARDWARE LINK</div>
      <h1 class="gate-title">Connect to Carbon Robot</h1>
      <p class="gate-desc">Pair with your Carbon ESP32 over Cloud Sync for zero-lag hardware voice and live OLED emotions.</p>

      <div class="telemetry-box">
        <div class="telemetry-row">
          <span>Cloud Voice Cache</span>
          <span class="telemetry-val"><span class="dot live"></span>Active</span>
        </div>
        <div class="telemetry-row">
          <span>Carbon ESP32</span>
          <span class="telemetry-val"><span id="gateEspDot" class="dot"></span><span id="gateEspText">Scanning...</span></span>
        </div>
      </div>

      <div class="output-switch" aria-label="Default Speaker Output">
        <button id="gateOutHw" class="output-opt active" type="button">Carbon Speaker</button>
        <button id="gateOutPhone" class="output-opt" type="button">Phone Speaker</button>
      </div>

      <button id="connectBtn" class="connect-btn" type="button">
        <span id="connectBtnText">Connect to Carbon Robot</span>
      </button>

      <div id="gateFeedback" class="gate-feedback">Power on Carbon Robot to establish a live hardware link.</div>
      <button id="demoBypassBtn" class="demo-bypass" type="button">Continue in Preview Mode (without ESP32)</button>
    </div>
  </div>

  <div id="appShell" class="app locked">
    <header>
      <div class="brand">
        <div class="brand-mark"></div>
        <div>
          <div class="brand-name">CARBON</div>
          <div class="brand-sub">MARK 5 · NEURAL COMPANION</div>
        </div>
      </div>

      <div class="header-controls">
        <button id="linkPill" class="esp-pill" type="button" title="Click to disconnect">
          <span id="syncDot" class="dot live"></span>
          <span id="linkPillText">CARBON LINKED</span>
        </button>

        <div class="output-switch" role="group" aria-label="Voice Output Destination">
          <button id="btnOutHw" class="output-opt active" type="button">Carbon Speaker</button>
          <button id="btnOutPhone" class="output-opt" type="button">Phone Speaker</button>
        </div>
      </div>
    </header>

    <main>
      <div class="orb-stage">
        <canvas id="orbCanvas"></canvas>
        <div class="orb-shadow"></div>
      </div>

      <div class="status-stack">
        <div class="state-badge"><span class="dot live"></span><span id="modeText">IDLE</span></div>
        <div id="replyText" class="reply-text muted">Carbon Speaker active. Reactions play instantly from Carbon flash.</div>
      </div>
    </main>

    <footer>
      <div class="mood-strip">
        <button class="mood-chip active" data-mode="idle">Idle</button>
        <button class="mood-chip" data-mode="shy">Shy</button>
        <button class="mood-chip" data-mode="happy">Happy</button>
        <button class="mood-chip" data-mode="love">Love</button>
        <button class="mood-chip" data-mode="sad">Sad</button>
        <button class="mood-chip" data-mode="angry">Angry</button>
        <button class="mood-chip" data-mode="goku">Goku</button>
        <button class="mood-chip" data-mode="sleepy">Sleep</button>
      </div>

      <div class="command-bar">
        <input id="promptInput" class="command-input" type="text" placeholder="Talk to Carbon..." autocomplete="off" />
        <button id="micBtn" class="icon-btn" type="button" title="Speak to Carbon">
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
            <path d="M12 1a3 3 0 0 0-3 3v8a3 3 0 0 0 6 0V4a3 3 0 0 0-3-3z"></path>
            <path d="M19 10v2a7 7 0 0 1-14 0v-2"></path>
            <line x1="12" y1="19" x2="12" y2="23"></line>
            <line x1="8" y1="23" x2="16" y2="23"></line>
          </svg>
        </button>
        <button id="sendBtn" class="send-btn" type="button">Send</button>
      </div>
    </footer>
  </div>

  <audio id="phonePlayer" preload="auto"></audio>

  <script>
  (() => {
    let isConnected = false, isHardwareLive = false, currentMode = "idle";
    let audioOutput = "hardware", lastReplyId = -1, isPlayingPhone = false, postMoodTimer = null;

    const appShell       = document.getElementById("appShell");
    const connectGate    = document.getElementById("connectGate");
    const connectBtn     = document.getElementById("connectBtn");
    const connectBtnText = document.getElementById("connectBtnText");
    const gateEspDot     = document.getElementById("gateEspDot");
    const gateEspText    = document.getElementById("gateEspText");
    const gateFeedback   = document.getElementById("gateFeedback");
    const demoBypassBtn  = document.getElementById("demoBypassBtn");
    const linkPill       = document.getElementById("linkPill");
    const linkPillText   = document.getElementById("linkPillText");
    const syncDot        = document.getElementById("syncDot");
    const gateOutHw      = document.getElementById("gateOutHw");
    const gateOutPhone   = document.getElementById("gateOutPhone");
    const btnOutHw       = document.getElementById("btnOutHw");
    const btnOutPhone    = document.getElementById("btnOutPhone");
    const modeText       = document.getElementById("modeText");
    const replyText      = document.getElementById("replyText");
    const promptInput    = document.getElementById("promptInput");
    const sendBtn        = document.getElementById("sendBtn");
    const micBtn         = document.getElementById("micBtn");
    const phonePlayer    = document.getElementById("phonePlayer");
    const moodChips      = Array.from(document.querySelectorAll(".mood-chip"));

    function stopPhoneSpeech() {
      phonePlayer.pause();
      if ("speechSynthesis" in window) window.speechSynthesis.cancel();
      isPlayingPhone = false;
    }

    function syncOutputButtons(target) {
      audioOutput = target;
      const isHw = (target === "hardware");
      gateOutHw.classList.toggle("active", isHw);
      gateOutPhone.classList.toggle("active", !isHw);
      btnOutHw.classList.toggle("active", isHw);
      btnOutPhone.classList.toggle("active", !isHw);
    }

    async function setAudioOutput(target, announce = true) {
      syncOutputButtons(target);
      try {
        await fetch("/audio/output", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ output: target }),
        });
      } catch (e) {}

      if (target === "phone") {
        try { phonePlayer.play().catch(() => {}); } catch (e) {}
        if (announce) {
          replyText.classList.remove("muted");
          replyText.textContent = "Voice routed to Phone Speaker (HD audio).";
        }
      } else {
        stopPhoneSpeech();
        if (announce) {
          replyText.classList.remove("muted");
          replyText.textContent = "Voice routed to Carbon Hardware Speaker.";
        }
      }
    }

    gateOutHw.onclick    = () => setAudioOutput("hardware", false);
    gateOutPhone.onclick = () => setAudioOutput("phone", false);
    btnOutHw.onclick     = () => setAudioOutput("hardware", true);
    btnOutPhone.onclick  = () => setAudioOutput("phone", true);

    function setVisualMode(mode) {
      const m = (mode || "idle").toLowerCase();
      currentMode = m;
      modeText.textContent = m.toUpperCase();
      moodChips.forEach((chip) => chip.classList.toggle("active", chip.dataset.mode === m));
    }

    async function postState(payload) {
      try {
        await fetch("/state", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
      } catch (e) {}
    }

    function applyPostMood(mood) {
      clearTimeout(postMoodTimer);
      const target = (mood && mood !== "idle") ? mood : "idle";
      setVisualMode(target);
      postState({ mode: target });
      if (target !== "idle") {
        postMoodTimer = setTimeout(() => {
          if (!isPlayingPhone) { setVisualMode("idle"); postState({ mode: "idle" }); }
        }, 4500);
      }
    }

    function playOnPhone(audioUrl, fallbackText, opts = {}) {
      if (audioOutput !== "phone") return;
      const { speechOnly = false, postMood = "idle" } = opts;
      clearTimeout(postMoodTimer);
      stopPhoneSpeech();

      const onStart = () => {
        if (!speechOnly) { isPlayingPhone = true; setVisualMode("speaking"); postState({ mode: "speaking" }); }
      };
      const onEnd = () => {
        if (!speechOnly) { isPlayingPhone = false; applyPostMood(postMood); }
      };

      if (audioUrl) {
        phonePlayer.src = `${audioUrl}?t=${Date.now()}`;
        phonePlayer.onplay = onStart;
        phonePlayer.onended = onEnd;
        phonePlayer.onerror = () => {
          if (fallbackText && "speechSynthesis" in window) {
            window.speechSynthesis.cancel();
            const u = new SpeechSynthesisUtterance(fallbackText);
            u.onstart = onStart; u.onend = onEnd; u.onerror = onEnd;
            window.speechSynthesis.speak(u);
          } else onEnd();
        };
        phonePlayer.play().catch(() => phonePlayer.onerror());
      }
    }

    async function checkRobotHeartbeat() {
      try {
        const res = await fetch("/robot/status");
        const data = await res.json();
        isHardwareLive = Boolean(data.online);
        gateEspDot.classList.toggle("live", isHardwareLive);
        gateEspText.textContent = isHardwareLive ? "Online (ESP32 Ready)" : "Waiting for ESP32...";
        if (isConnected) {
          syncDot.classList.toggle("live", isHardwareLive);
          linkPillText.textContent = isHardwareLive ? "CARBON LINKED" : "PREVIEW MODE";
        }
        return isHardwareLive;
      } catch (e) { gateEspText.textContent = "Offline"; return false; }
    }

    async function unlockInterface(hardwareMatched) {
      isConnected = true;
      connectGate.classList.add("hidden");
      appShell.classList.remove("locked");
      syncDot.classList.toggle("live", hardwareMatched);
      linkPillText.textContent = hardwareMatched ? "CARBON LINKED" : "PREVIEW MODE";

      if (!hardwareMatched && audioOutput === "hardware") await setAudioOutput("phone", false);
      else await setAudioOutput(audioOutput, false);

      try {
        const res = await fetch("/state");
        const data = await res.json();
        lastReplyId = typeof data.reply_id === "number" ? data.reply_id : 0;
      } catch (e) { lastReplyId = 0; }

      const greeting = hardwareMatched ? "Hey! Carbon is connected and ready." : "Carbon preview mode connected.";
      replyText.classList.remove("muted");
      replyText.textContent = greeting;

      try {
        const res = await fetch("/speak", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ text: greeting, mode: "happy" }),
        });
        const data = await res.json();
        if (typeof data.reply_id === "number") lastReplyId = data.reply_id;
        if (audioOutput === "phone") playOnPhone(data.audio_url, greeting, { speechOnly: false, postMood: "happy" });
      } catch (e) {}
    }

    function lockInterface() {
      isConnected = false; clearTimeout(postMoodTimer);
      stopPhoneSpeech();
      appShell.classList.add("locked");
      connectGate.classList.remove("hidden");
      connectBtn.disabled = false;
      connectBtnText.textContent = "Connect to Carbon Robot";
      gateFeedback.textContent = "Disconnected. Tap Connect to pair again.";
      demoBypassBtn.classList.remove("visible");
      checkRobotHeartbeat();
    }

    connectBtn.addEventListener("click", async () => {
      connectBtn.disabled = true;
      connectBtnText.textContent = "Handshaking with Carbon...";
      gateFeedback.textContent = "Checking live ESP32 heartbeat...";
      const [online] = await Promise.all([checkRobotHeartbeat(), new Promise((r) => setTimeout(r, 700))]);
      if (online) {
        connectBtnText.textContent = "Connected!";
        setTimeout(() => unlockInterface(true), 220);
      } else {
        connectBtn.disabled = false;
        connectBtnText.textContent = "Retry Robot Connection";
        gateFeedback.textContent = "Carbon Robot ESP32 not detected on Wi-Fi yet. Power on Carbon and tap Retry.";
        demoBypassBtn.classList.add("visible");
      }
    });

    demoBypassBtn.addEventListener("click", () => unlockInterface(false));
    linkPill.addEventListener("click", () => lockInterface());
    checkRobotHeartbeat();
    setInterval(checkRobotHeartbeat, 2000);

    moodChips.forEach((chip) => {
      chip.addEventListener("click", async () => {
        if (!isConnected) return;
        clearTimeout(postMoodTimer);
        stopPhoneSpeech();
        const mode = chip.dataset.mode;
        setVisualMode(mode);
        if (mode === "goku") {
          const line = "Alright, you asked for this. Super Saiyan mode activated!";
          replyText.classList.remove("muted");
          replyText.textContent = line;
          if (audioOutput === "phone") playOnPhone("/preset/gok0.wav", line, { speechOnly: true, postMood: "goku" });
          postState({ mode: "goku" });
        } else {
          postState({ mode });
        }
      });
    });

    async function sendPrompt(text) {
      if (!isConnected) return;
      const prompt = (text || "").trim();
      if (!prompt) return;
      clearTimeout(postMoodTimer);
      stopPhoneSpeech();
      replyText.classList.remove("muted");
      replyText.textContent = "Thinking...";
      setVisualMode("thinking");

      try {
        const res = await fetch("/chat", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ prompt }),
        });
        const data = await res.json();
        const postMood = data.post_mood || "idle";
        if (data.reply) {
          replyText.textContent = data.reply;
          if (typeof data.reply_id === "number") lastReplyId = data.reply_id;
          if (audioOutput === "phone") {
            playOnPhone(data.audio_url, data.reply, { speechOnly: false, postMood });
          } else {
            setVisualMode("speaking");
            postMoodTimer = setTimeout(() => {
              if (!isPlayingPhone) setVisualMode(postMood);
            }, Math.min(60000, Math.max(1800, data.reply.length * 65)));
          }
        }
      } catch (e) { replyText.textContent = "Could not reach Carbon backend."; setVisualMode("idle"); }
    }

    sendBtn.addEventListener("click", () => { const v = promptInput.value; promptInput.value = ""; sendPrompt(v); });
    promptInput.addEventListener("keydown", (e) => { if (e.key === "Enter") sendBtn.click(); });

    const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (SpeechRec) {
      const recog = new SpeechRec();
      recog.lang = "en-IN"; recog.interimResults = false;
      micBtn.addEventListener("click", () => {
        if (!isConnected) return;
        stopPhoneSpeech();
        micBtn.classList.add("recording");
        setVisualMode("listening"); postState({ mode: "listening" });
        replyText.classList.remove("muted"); replyText.textContent = "Listening...";
        try { recog.start(); } catch (e) {}
      });
      recog.onresult = (e) => { micBtn.classList.remove("recording"); sendPrompt(e.results[0][0].transcript); };
      recog.onerror = () => { micBtn.classList.remove("recording"); setVisualMode("idle"); postState({ mode: "idle" }); };
      recog.onend = () => micBtn.classList.remove("recording");
    } else micBtn.style.display = "none";

    setInterval(async () => {
      if (!isConnected) return;
      try {
        const res = await fetch("/state");
        const data = await res.json();
        if (data.audio_output && data.audio_output !== audioOutput) syncOutputButtons(data.audio_output);
        if (!isPlayingPhone && data.mode && data.mode !== currentMode) setVisualMode(data.mode);
        if (typeof data.reply_id === "number" && data.reply_id > lastReplyId && data.reply) {
          lastReplyId = data.reply_id;
          replyText.classList.remove("muted");
          replyText.textContent = data.reply;
          if (audioOutput === "phone" && data.audio_url) {
            playOnPhone(data.audio_url, data.reply, {
              speechOnly: Boolean(data.speech_only),
              postMood: data.post_mood || "idle",
            });
          }
        }
      } catch (e) {}
    }, 300);

    // ================= 3D LIQUID-SILVER WEBGL ORB =================
    const canvas = document.getElementById("orbCanvas");
    const gl = canvas.getContext("webgl", { alpha: true, antialias: true, powerPreference: "high-performance" });
    let pointerX = 0, pointerY = 0, targetPtrX = 0, targetPtrY = 0;
    window.addEventListener("pointermove", (e) => {
      targetPtrX = ((e.clientX / window.innerWidth) - 0.5) * 2.0;
      targetPtrY = ((e.clientY / window.innerHeight) - 0.5) * 2.0;
    });
    function resizeCanvas() {
      const rect = canvas.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = Math.max(1, Math.floor(rect.width * dpr));
      canvas.height = Math.max(1, Math.floor(rect.height * dpr));
      if (gl) gl.viewport(0, 0, canvas.width, canvas.height);
    }
    window.addEventListener("resize", resizeCanvas);
    resizeCanvas();

    if (gl) {
      const vsSrc = `attribute vec2 aPos; varying vec2 vUv; void main() { vUv = aPos; gl_Position = vec4(aPos, 0.0, 1.0); }`;
      const fsSrc = `
        precision highp float; varying vec2 vUv;
        uniform float uTime; uniform vec2 uMouse; uniform float uAmp; uniform float uSpeed; uniform float uGlow;
        vec4 permute(vec4 x){return mod(((x*34.0)+1.0)*x,289.0);}
        vec4 taylorInvSqrt(vec4 r){return 1.79284291400159-0.85373472095314*r;}
        float snoise(vec3 v){
          const vec2 C=vec2(1.0/6.0,1.0/3.0); const vec4 D=vec4(0.0,0.5,1.0,2.0);
          vec3 i=floor(v+dot(v,C.yyy)), x0=v-i+dot(i,C.xxx), g=step(x0.yzx,x0.xyz), l=1.0-g;
          vec3 i1=min(g.xyz,l.zxy), i2=max(g.xyz,l.zxy), x1=x0-i1+C.xxx, x2=x0-i2+C.yyy, x3=x0-D.yyy;
          i=mod(i,289.0);
          vec4 p=permute(permute(permute(i.z+vec4(0.0,i1.z,i2.z,1.0))+i.y+vec4(0.0,i1.y,i2.y,1.0))+i.x+vec4(0.0,i1.x,i2.x,1.0));
          float n_=1.0/7.0; vec3 ns=n_*D.wyz-D.xzx;
          vec4 j=p-49.0*floor(p*ns.z*ns.z), x_=floor(j*ns.z), y_=floor(j-7.0*x_);
          vec4 x=x_*ns.x+ns.yyyy, y=y_*ns.x+ns.yyyy, h=1.0-abs(x)-abs(y);
          vec4 b0=vec4(x.xy,y.xy), b1=vec4(x.zw,y.zw), s0=floor(b0)*2.0+1.0, s1=floor(b1)*2.0+1.0, sh=-step(h,vec4(0.0));
          vec4 a0=b0.xzyw+s0.xzyw*sh.xxyy, a1=b1.xzyw+s1.xzyw*sh.zzww;
          vec3 p0=vec3(a0.xy,h.x), p1=vec3(a0.zw,h.y), p2=vec3(a1.xy,h.z), p3=vec3(a1.zw,h.w);
          vec4 norm=taylorInvSqrt(vec4(dot(p0,p0),dot(p1,p1),dot(p2,p2),dot(p3,p3)));
          p0*=norm.x; p1*=norm.y; p2*=norm.z; p3*=norm.w;
          vec4 m=max(0.6-vec4(dot(x0,x0),dot(x1,x1),dot(x2,x2),dot(x3,x3)),0.0); m=m*m;
          return 42.0*dot(m*m,vec4(dot(p0,x0),dot(p1,x1),dot(p2,x2),dot(p3,x3)));
        }
        mat2 rot2(float a){float c=cos(a),s=sin(a);return mat2(c,-s,s,c);}
        float mapOrb(vec3 p){
          vec3 q=p; q.xz*=rot2(uTime*0.22+uMouse.x*0.45); q.yz*=rot2(uTime*0.14-uMouse.y*0.35);
          float t=uTime*uSpeed;
          return length(p)-(0.96+(snoise(q*1.45+vec3(0.0,t*0.45,t*0.28))+snoise(q*2.95-vec3(t*0.55,0.0,t*0.42))*0.42)*uAmp);
        }
        vec3 calcNormal(vec3 p){
          vec2 e=vec2(0.0028,-0.0028);
          return normalize(e.xyy*mapOrb(p+e.xyy)+e.yyx*mapOrb(p+e.yyx)+e.yxy*mapOrb(p+e.yxy)+e.xxx*mapOrb(p+e.xxx));
        }
        vec3 studioEnv(vec3 r){
          vec3 col=mix(vec3(0.04,0.043,0.052),vec3(0.16,0.17,0.20),smoothstep(-0.6,0.7,r.y));
          col+=vec3(0.95,0.96,0.99)*smoothstep(0.58,0.92,r.y)*smoothstep(0.75,0.1,abs(r.x))*1.35;
          col+=vec3(0.76,0.79,0.85)*smoothstep(0.42,0.88,-r.x)*smoothstep(0.65,0.0,abs(r.y-0.12))*0.85;
          col+=vec3(0.62,0.65,0.72)*smoothstep(0.55,0.94,r.x)*smoothstep(0.55,0.0,abs(r.y+0.08))*0.55;
          col+=vec3(0.30,0.32,0.37)*exp(-pow((r.y+0.14)*6.5,2.0));
          return col;
        }
        void main(){
          vec2 uv=vUv; float rad=length(uv);
          float bgHalo=exp(-rad*rad*3.2)*(0.14+uGlow*0.12);
          vec3 bgCol=vec3(0.78,0.81,0.88)*bgHalo;
          if(rad>0.96){gl_FragColor=vec4(bgCol,clamp(bgHalo*1.4,0.0,1.0));return;}
          vec3 ro=vec3(0.0,0.0,3.05), rd=normalize(vec3(uv*1.18,-2.05));
          float t=0.0; bool hit=false;
          for(int i=0;i<44;i++){float d=mapOrb(ro+rd*t); if(d<0.0022){hit=true;break;} t+=d*0.76; if(t>4.8)break;}
          if(!hit){gl_FragColor=vec4(bgCol,clamp(bgHalo*1.4,0.0,1.0));return;}
          vec3 pos=ro+rd*t, N=calcNormal(pos), V=normalize(-rd), R=reflect(-V,N);
          float ndotv=clamp(dot(N,V),0.0,1.0), fresnel=pow(1.0-ndotv,3.2);
          vec3 L1=normalize(vec3(-0.65,0.82,0.72)), L2=normalize(vec3(0.78,-0.35,0.65));
          float diff1=clamp(dot(N,L1),0.0,1.0);
          float spec1=pow(clamp(dot(N,normalize(L1+V)),0.0,1.0),48.0);
          float spec2=pow(clamp(dot(N,normalize(L2+V)),0.0,1.0),22.0);
          float ao=clamp((length(pos)-0.86)*4.2,0.35,1.08);
          vec3 col=mix(mix(vec3(0.075,0.08,0.095),vec3(0.24,0.255,0.29),diff1),studioEnv(R),0.62+fresnel*0.34)*ao;
          col+=vec3(0.96,0.97,1.0)*spec1*1.15+vec3(0.72,0.76,0.84)*spec2*0.42+vec3(0.88,0.90,0.95)*fresnel*(0.58+uGlow*0.45);
          col=pow(col/(col+vec3(0.72)),vec3(0.92));
          float ea=smoothstep(0.0,0.14,ndotv);
          gl_FragColor=vec4(mix(bgCol,col,ea),max(ea,clamp(bgHalo*1.4,0.0,1.0)));
        }
      `;
      function compile(type, src){ const s=gl.createShader(type); gl.shaderSource(s,src); gl.compileShader(s); return s; }
      const prog=gl.createProgram(); gl.attachShader(prog,compile(gl.VERTEX_SHADER,vsSrc)); gl.attachShader(prog,compile(gl.FRAGMENT_SHADER,fsSrc)); gl.linkProgram(prog); gl.useProgram(prog);
      const buf=gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER,buf); gl.bufferData(gl.ARRAY_BUFFER,new Float32Array([-1,-1,1,-1,-1,1,1,1]),gl.STATIC_DRAW);
      const loc=gl.getAttribLocation(prog,"aPos"); gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc,2,gl.FLOAT,false,0,0);
      const uTime=gl.getUniformLocation(prog,"uTime"), uMouse=gl.getUniformLocation(prog,"uMouse");
      const uAmp=gl.getUniformLocation(prog,"uAmp"), uSpeed=gl.getUniformLocation(prog,"uSpeed"), uGlow=gl.getUniformLocation(prog,"uGlow");
      let curAmp=0.045, curSpeed=0.65, curGlow=0.14, startMs=performance.now();

      function drawFrame(now){
        const t=(now-startMs)*0.001;
        pointerX+=(targetPtrX-pointerX)*0.06; pointerY+=(targetPtrY-pointerY)*0.06;
        let tgtAmp=0.052, tgtSpeed=0.72, tgtGlow=0.18;
        if(!isConnected){ tgtAmp=0.036; tgtSpeed=0.45; tgtGlow=0.10; }
        else if(currentMode==="listening"){ tgtAmp=0.082; tgtSpeed=1.35; tgtGlow=0.62; }
        else if(currentMode==="thinking"){ tgtAmp=0.095; tgtSpeed=2.05; tgtGlow=0.55; }
        else if(currentMode==="speaking"){
          const c=0.55+0.45*Math.abs(Math.sin(t*7.2)*Math.cos(t*3.9));
          tgtAmp=0.075+c*0.075; tgtSpeed=2.35; tgtGlow=0.55+c*0.45;
        } else if(currentMode==="angry"||currentMode==="goku"){ tgtAmp=0.135; tgtSpeed=3.1; tgtGlow=0.85; }
        else if(currentMode==="happy"||currentMode==="love"||currentMode==="shy"){ tgtAmp=0.078; tgtSpeed=1.45; tgtGlow=0.50; }
        else if(currentMode==="sad"||currentMode==="sleepy"||currentMode.startsWith("drowsy")){ tgtAmp=0.028; tgtSpeed=0.35; tgtGlow=0.07; }

        curAmp+=(tgtAmp-curAmp)*0.08; curSpeed+=(tgtSpeed-curSpeed)*0.06; curGlow+=(tgtGlow-curGlow)*0.08;
        gl.clearColor(0,0,0,0); gl.clear(gl.COLOR_BUFFER_BIT);
        gl.uniform1f(uTime,t); gl.uniform2f(uMouse,pointerX,pointerY);
        gl.uniform1f(uAmp,curAmp); gl.uniform1f(uSpeed,curSpeed); gl.uniform1f(uGlow,curGlow);
        gl.drawArrays(gl.TRIANGLE_STRIP,0,4);
        requestAnimationFrame(drawFrame);
      }
      requestAnimationFrame(drawFrame);
    }
  })();
  </script>
</body>
</html>
"""


@app.route("/", methods=["GET"])
@app.route("/speaker", methods=["GET"])
def index():
    ensure_prewarm_started()
    return render_template_string(CARBON_UI_HTML)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
