import os
import time
import threading
import requests
from flask import Flask, jsonify, request, render_template_string

app = Flask(__name__)

state_lock = threading.Lock()
carbon_state = {
    "mode": "idle",       # idle | listening | thinking | speaking | happy | love | angry | goku | sleepy | surprised
    "reply": "",
    "reply_id": 0,
    "updated_at": time.time(),
}
robot_status = {
    "esp_last_seen": 0.0,
}


def set_state(mode=None, reply=None):
    with state_lock:
        if mode is not None:
            carbon_state["mode"] = str(mode).strip().lower()
        if reply is not None:
            carbon_state["reply"] = str(reply)
            carbon_state["reply_id"] += 1
        carbon_state["updated_at"] = time.time()
        return dict(carbon_state)


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "service": "Carbon Cloud 3D Interface & ESP32 Sync",
        "endpoints": ["/", "/speaker", "/health", "/robot/status", "/state", "/speak", "/chat"],
    })


@app.route("/robot/status", methods=["GET"])
def get_robot_status():
    """Reports whether the Carbon ESP32 has polled /state recently."""
    now = time.time()
    with state_lock:
        last_seen = robot_status["esp_last_seen"]
        mode = carbon_state["mode"]
    age = (now - last_seen) if last_seen > 0 else None
    online = (age is not None and age <= 12.0)
    return jsonify({
        "online": online,
        "last_seen_sec": round(age, 1) if age is not None else None,
        "mode": mode,
    })


@app.route("/state", methods=["GET", "POST"])
def state():
    if request.method == "POST":
        data = request.get_json(silent=True) or {}
        mode = data.get("mode")
        reply = data.get("reply")
        return jsonify(set_state(mode=mode, reply=reply))

    # Automatically detect ESP32 HTTPClient polling to mark Carbon Robot ONLINE
    ua = (request.headers.get("User-Agent") or "").lower()
    src = (request.args.get("device") or request.headers.get("X-Device") or "").lower()
    if "esp32" in ua or src == "esp32":
        with state_lock:
            robot_status["esp_last_seen"] = time.time()

    with state_lock:
        return jsonify(dict(carbon_state))


@app.route("/speak", methods=["POST"])
def speak():
    """Push any text directly to the mobile phone speaker."""
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or data.get("reply") or "").strip()
    if not text:
        return jsonify({"error": "Missing 'text' field"}), 400
    return jsonify(set_state(mode="speaking", reply=text))


@app.route("/chat", methods=["POST"])
def chat():
    """Handle prompt with Gemini API and sync state to ESP32 + phone speaker."""
    data = request.get_json(silent=True) or {}
    prompt = (data.get("prompt") or "").strip()
    if not prompt:
        return jsonify({"error": "Missing 'prompt' field"}), 400

    set_state(mode="thinking")

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        fallback = f"I heard {prompt}. Add GEMINI_API_KEY in Render environment variables to enable full AI responses."
        return jsonify(set_state(mode="speaking", reply=fallback))

    primary_model = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"
    candidate_models = [primary_model]
    if primary_model != "gemini-3.6-flash":
        candidate_models.append("gemini-3.6-flash")

    system_prompt = (
        "You are Carbon, a sharp, warm, futuristic AI desktop companion. "
        "Reply clearly in 1 to 3 short spoken sentences with no markdown, asterisks, or bullet points.\n\n"
        f"User: {prompt}"
    )
    payload = {"contents": [{"parts": [{"text": system_prompt}]}]}

    last_error = ""
    for model_name in candidate_models:
        try:
            url = (
                "https://generativelanguage.googleapis.com/v1beta/models/"
                f"{model_name}:generateContent?key={api_key}"
            )
            resp = requests.post(url, json=payload, timeout=22)
            if resp.status_code == 404:
                last_error = f"Model {model_name} unavailable"
                continue
            resp.raise_for_status()
            body = resp.json()
            reply_text = (
                body.get("candidates", [{}])[0]
                .get("content", {})
                .get("parts", [{}])[0]
                .get("text", "")
                .strip()
            )
            if not reply_text:
                reply_text = "I received your message, but did not get a text reply."
            return jsonify(set_state(mode="speaking", reply=reply_text))
        except Exception as exc:
            last_error = str(exc)

    err_reply = "I ran into a brief network issue reaching the AI server."
    updated = set_state(mode="speaking", reply=err_reply)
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
      --bg-1: #0c0d11;
      --surface: rgba(20, 22, 27, 0.72);
      --surface-hover: rgba(34, 37, 45, 0.85);
      --border: rgba(255, 255, 255, 0.085);
      --border-strong: rgba(255, 255, 255, 0.16);
      --text-primary: #f4f5f7;
      --text-secondary: #98a0ad;
      --text-muted: #5d6470;
      --silver: #d4d8e0;
    }

    * {
      box-sizing: border-box;
      margin: 0;
      padding: 0;
      -webkit-tap-highlight-color: transparent;
    }

    html, body {
      height: 100%;
      width: 100%;
      background: var(--bg-0);
      color: var(--text-primary);
      font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "Inter", "Segoe UI", Roboto, sans-serif;
      overflow: hidden;
      -webkit-font-smoothing: antialiased;
    }

    /* Ambient monochrome studio backdrop + Linear/Stripe grid */
    .backdrop {
      position: fixed;
      inset: 0;
      pointer-events: none;
      background:
        radial-gradient(60% 45% at 50% 42%, rgba(220, 226, 238, 0.075) 0%, rgba(120, 128, 145, 0.025) 42%, transparent 75%),
        radial-gradient(90% 70% at 50% 100%, rgba(190, 198, 214, 0.04) 0%, transparent 60%),
        linear-gradient(180deg, #060709 0%, #0a0b0f 55%, #060709 100%);
      z-index: 0;
    }

    .grid-overlay {
      position: fixed;
      inset: 0;
      pointer-events: none;
      background-image:
        linear-gradient(rgba(255, 255, 255, 0.022) 1px, transparent 1px),
        linear-gradient(90deg, rgba(255, 255, 255, 0.022) 1px, transparent 1px);
      background-size: 56px 56px;
      mask-image: radial-gradient(circle at 50% 44%, rgba(0,0,0,0.65) 0%, transparent 72%);
      -webkit-mask-image: radial-gradient(circle at 50% 44%, rgba(0,0,0,0.65) 0%, transparent 72%);
      z-index: 0;
    }

    .app {
      position: relative;
      z-index: 1;
      height: 100dvh;
      width: 100%;
      max-width: 980px;
      margin: 0 auto;
      display: flex;
      flex-direction: column;
      justify-content: space-between;
      padding: 18px 22px 22px;
      transition: filter 0.45s cubic-bezier(0.2, 0.8, 0.2, 1), opacity 0.45s ease;
    }

    /* Locked state before connecting to Carbon Robot */
    .app.locked header,
    .app.locked footer,
    .app.locked .status-stack {
      opacity: 0.14;
      filter: blur(10px);
      pointer-events: none;
      user-select: none;
    }

    .app.locked .orb-stage {
      opacity: 0.55;
      filter: blur(3px);
      pointer-events: none;
    }

    /* ================= CONNECT TO CARBON ROBOT GATE ================= */
    .connect-gate {
      position: fixed;
      inset: 0;
      z-index: 50;
      display: flex;
      align-items: center;
      justify-content: center;
      padding: 20px;
      background: rgba(6, 7, 9, 0.52);
      backdrop-filter: blur(10px);
      -webkit-backdrop-filter: blur(10px);
      transition: opacity 0.4s ease, visibility 0.4s ease;
    }

    .connect-gate.hidden {
      opacity: 0;
      visibility: hidden;
      pointer-events: none;
    }

    .gate-card {
      width: 100%;
      max-width: 410px;
      padding: 30px 26px 24px;
      border-radius: 24px;
      background: linear-gradient(180deg, rgba(24, 26, 33, 0.90) 0%, rgba(12, 14, 19, 0.94) 100%);
      border: 1px solid rgba(255, 255, 255, 0.13);
      box-shadow: 0 32px 80px rgba(0, 0, 0, 0.78), inset 0 1px 0 rgba(255, 255, 255, 0.12);
      text-align: center;
      display: flex;
      flex-direction: column;
      align-items: center;
      gap: 16px;
    }

    .gate-emblem {
      width: 54px;
      height: 54px;
      border-radius: 50%;
      background: radial-gradient(circle at 32% 28%, #ffffff 0%, #c6ccd8 30%, #3a3f4b 72%, #0e1015 100%);
      box-shadow: 0 0 0 1px rgba(255,255,255,0.22), 0 12px 32px rgba(0,0,0,0.7), 0 0 36px rgba(220,226,238,0.16);
      position: relative;
    }

    .gate-emblem::after {
      content: "";
      position: absolute;
      inset: -7px;
      border-radius: 50%;
      border: 1px solid rgba(255, 255, 255, 0.12);
      animation: ringPulse 2.8s ease-out infinite;
    }

    @keyframes ringPulse {
      0% { transform: scale(0.96); opacity: 0.75; }
      100% { transform: scale(1.24); opacity: 0; }
    }

    .gate-eyebrow {
      font-size: 10.5px;
      font-weight: 600;
      letter-spacing: 0.22em;
      text-transform: uppercase;
      color: var(--text-secondary);
      padding: 4px 11px;
      border-radius: 999px;
      background: rgba(255, 255, 255, 0.04);
      border: 1px solid var(--border);
    }

    .gate-title {
      font-size: 22px;
      font-weight: 600;
      letter-spacing: -0.02em;
      color: #ffffff;
      line-height: 1.2;
    }

    .gate-desc {
      font-size: 13.5px;
      line-height: 1.5;
      color: var(--text-secondary);
      max-width: 320px;
    }

    .telemetry-box {
      width: 100%;
      padding: 12px 14px;
      border-radius: 14px;
      background: rgba(255, 255, 255, 0.03);
      border: 1px solid var(--border);
      display: flex;
      flex-direction: column;
      gap: 8px;
      text-align: left;
    }

    .telemetry-row {
      display: flex;
      align-items: center;
      justify-content: space-between;
      font-size: 12px;
      color: var(--text-secondary);
    }

    .telemetry-val {
      display: inline-flex;
      align-items: center;
      gap: 7px;
      font-weight: 500;
      color: var(--text-primary);
    }

    .gate-audio-opt {
      width: 100%;
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 10px 14px;
      border-radius: 12px;
      background: rgba(255, 255, 255, 0.025);
      border: 1px solid var(--border);
      font-size: 12.5px;
      color: var(--silver);
      cursor: pointer;
    }

    .gate-audio-opt input {
      accent-color: #e5e7eb;
      width: 15px;
      height: 15px;
      cursor: pointer;
    }

    .connect-btn {
      width: 100%;
      height: 46px;
      border-radius: 14px;
      border: 1px solid rgba(255, 255, 255, 0.85);
      background: linear-gradient(180deg, #ffffff 0%, #d2d7e0 100%);
      color: #08090c;
      font-size: 14px;
      font-weight: 600;
      letter-spacing: -0.01em;
      cursor: pointer;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      gap: 9px;
      box-shadow: 0 10px 30px rgba(0, 0, 0, 0.45), 0 0 24px rgba(255, 255, 255, 0.14);
      transition: transform 0.12s ease, opacity 0.2s ease;
    }

    .connect-btn:hover { opacity: 0.94; }
    .connect-btn:active { transform: scale(0.985); }
    .connect-btn:disabled { opacity: 0.65; cursor: wait; }

    .gate-feedback {
      font-size: 12px;
      min-height: 18px;
      color: var(--text-secondary);
      line-height: 1.45;
    }

    .demo-bypass {
      background: transparent;
      border: none;
      color: var(--text-muted);
      font-size: 12px;
      text-decoration: underline;
      text-underline-offset: 3px;
      cursor: pointer;
      padding: 4px 8px;
      display: none;
      transition: color 0.18s ease;
    }

    .demo-bypass.visible {
      display: inline-block;
    }

    .demo-bypass:hover {
      color: var(--silver);
    }

    /* ================= HEADER BAR ================= */
    header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      transition: opacity 0.4s ease, filter 0.4s ease;
    }

    .brand {
      display: flex;
      align-items: center;
      gap: 11px;
    }

    .brand-mark {
      width: 26px;
      height: 26px;
      border-radius: 50%;
      background: radial-gradient(circle at 32% 28%, #ffffff 0%, #b5bcc8 36%, #343842 75%, #111318 100%);
      box-shadow: 0 0 0 1px rgba(255,255,255,0.18), 0 4px 14px rgba(0,0,0,0.6);
    }

    .brand-text {
      display: flex;
      flex-direction: column;
      gap: 1px;
    }

    .brand-name {
      font-size: 13px;
      font-weight: 600;
      letter-spacing: 0.22em;
      color: var(--text-primary);
    }

    .brand-sub {
      font-size: 10.5px;
      color: var(--text-muted);
      letter-spacing: 0.04em;
    }

    .header-controls {
      display: flex;
      align-items: center;
      gap: 10px;
    }

    .esp-pill {
      display: inline-flex;
      align-items: center;
      gap: 7px;
      padding: 7px 12px;
      border-radius: 999px;
      background: rgba(255, 255, 255, 0.035);
      border: 1px solid var(--border);
      font-size: 11.5px;
      font-weight: 500;
      color: var(--text-secondary);
      backdrop-filter: blur(14px);
      -webkit-backdrop-filter: blur(14px);
      cursor: pointer;
      transition: all 0.2s ease;
    }

    .esp-pill:hover {
      background: rgba(255, 255, 255, 0.08);
      color: var(--text-primary);
      border-color: var(--border-strong);
    }

    .dot {
      width: 6px;
      height: 6px;
      border-radius: 50%;
      background: #6b7280;
      transition: background 0.25s ease, box-shadow 0.25s ease;
    }

    .dot.live {
      background: #f4f5f7;
      box-shadow: 0 0 10px rgba(255, 255, 255, 0.9);
    }

    /* Speaker Toggle Pill */
    .speaker-btn {
      display: inline-flex;
      align-items: center;
      gap: 9px;
      padding: 7px 14px 7px 12px;
      border-radius: 999px;
      border: 1px solid var(--border-strong);
      background: var(--surface);
      color: var(--text-secondary);
      font-size: 12px;
      font-weight: 500;
      letter-spacing: 0.01em;
      cursor: pointer;
      backdrop-filter: blur(18px);
      -webkit-backdrop-filter: blur(18px);
      transition: all 0.22s cubic-bezier(0.2, 0.8, 0.2, 1);
      box-shadow: 0 4px 18px rgba(0, 0, 0, 0.35), inset 0 1px 0 rgba(255, 255, 255, 0.08);
    }

    .speaker-btn:hover {
      background: var(--surface-hover);
      color: var(--text-primary);
      border-color: rgba(255, 255, 255, 0.24);
    }

    .speaker-btn.active {
      background: linear-gradient(180deg, #f5f6f8 0%, #d4d8e0 100%);
      color: #0b0c10;
      border-color: #ffffff;
      box-shadow: 0 0 24px rgba(255, 255, 255, 0.22), 0 6px 20px rgba(0, 0, 0, 0.45);
    }

    .speaker-btn svg {
      width: 14px;
      height: 14px;
      flex-shrink: 0;
    }

    .toggle-track {
      width: 26px;
      height: 15px;
      border-radius: 999px;
      background: rgba(255, 255, 255, 0.14);
      position: relative;
      transition: background 0.22s ease;
    }

    .speaker-btn.active .toggle-track {
      background: rgba(11, 12, 16, 0.22);
    }

    .toggle-thumb {
      width: 11px;
      height: 11px;
      border-radius: 50%;
      background: #9ca3af;
      position: absolute;
      top: 2px;
      left: 2px;
      transition: transform 0.22s cubic-bezier(0.2, 0.8, 0.2, 1), background 0.22s ease;
    }

    .speaker-btn.active .toggle-thumb {
      transform: translateX(11px);
      background: #0b0c10;
    }

    /* ================= CENTER 3D ORB STAGE ================= */
    main {
      flex: 1;
      min-height: 0;
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      position: relative;
      gap: 10px;
    }

    .orb-stage {
      position: relative;
      width: min(360px, 72vw, 44vh);
      height: min(360px, 72vw, 44vh);
      display: flex;
      align-items: center;
      justify-content: center;
      transition: opacity 0.45s ease, filter 0.45s ease;
    }

    #orbCanvas {
      width: 100%;
      height: 100%;
      display: block;
      cursor: grab;
    }

    #orbCanvas:active {
      cursor: grabbing;
    }

    .orb-shadow {
      position: absolute;
      bottom: 4%;
      width: 54%;
      height: 14px;
      border-radius: 50%;
      background: radial-gradient(ellipse at center, rgba(0, 0, 0, 0.85) 0%, rgba(0, 0, 0, 0.25) 55%, transparent 80%);
      filter: blur(7px);
      pointer-events: none;
      animation: shadowBreathe 4.2s ease-in-out infinite;
    }

    @keyframes shadowBreathe {
      0%, 100% { transform: scale(1); opacity: 0.75; }
      50% { transform: scale(0.88); opacity: 0.52; }
    }

    .status-stack {
      display: flex;
      flex-direction: column;
      align-items: center;
      text-align: center;
      gap: 10px;
      max-width: 620px;
      width: 100%;
      padding: 0 8px;
      transition: opacity 0.4s ease, filter 0.4s ease;
    }

    .state-badge {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      padding: 5px 13px;
      border-radius: 999px;
      background: rgba(255, 255, 255, 0.04);
      border: 1px solid var(--border);
      font-size: 11px;
      font-weight: 600;
      letter-spacing: 0.16em;
      text-transform: uppercase;
      color: var(--silver);
    }

    .reply-text {
      font-size: clamp(14px, 2vw, 16px);
      line-height: 1.55;
      color: #d6dae2;
      font-weight: 400;
      min-height: 46px;
      max-height: 92px;
      overflow-y: auto;
      letter-spacing: -0.005em;
      transition: opacity 0.25s ease;
    }

    .reply-text.muted {
      color: var(--text-muted);
      font-size: 13.5px;
    }

    /* ================= BOTTOM DOCK ================= */
    footer {
      display: flex;
      flex-direction: column;
      align-items: center;
      gap: 12px;
      width: 100%;
      transition: opacity 0.4s ease, filter 0.4s ease;
    }

    .mood-strip {
      display: flex;
      align-items: center;
      justify-content: center;
      flex-wrap: wrap;
      gap: 6px;
      max-width: 680px;
    }

    .mood-chip {
      padding: 5px 11px;
      border-radius: 999px;
      border: 1px solid var(--border);
      background: rgba(255, 255, 255, 0.025);
      color: var(--text-secondary);
      font-size: 11.5px;
      font-weight: 500;
      cursor: pointer;
      transition: all 0.18s ease;
    }

    .mood-chip:hover {
      background: rgba(255, 255, 255, 0.08);
      color: var(--text-primary);
      border-color: rgba(255, 255, 255, 0.2);
    }

    .mood-chip.active {
      background: rgba(244, 245, 247, 0.14);
      color: #ffffff;
      border-color: rgba(255, 255, 255, 0.34);
    }

    .command-bar {
      width: 100%;
      max-width: 640px;
      display: flex;
      align-items: center;
      gap: 8px;
      padding: 7px 8px 7px 14px;
      border-radius: 18px;
      background: linear-gradient(180deg, rgba(26, 28, 35, 0.86) 0%, rgba(15, 17, 22, 0.92) 100%);
      border: 1px solid var(--border-strong);
      box-shadow: 0 18px 48px rgba(0, 0, 0, 0.65), inset 0 1px 0 rgba(255, 255, 255, 0.09);
      backdrop-filter: blur(22px);
      -webkit-backdrop-filter: blur(22px);
      transition: border-color 0.2s ease, box-shadow 0.2s ease;
    }

    .command-bar:focus-within {
      border-color: rgba(255, 255, 255, 0.3);
      box-shadow: 0 18px 50px rgba(0, 0, 0, 0.72), 0 0 0 3px rgba(255, 255, 255, 0.05);
    }

    .command-input {
      flex: 1;
      background: transparent;
      border: none;
      outline: none;
      color: var(--text-primary);
      font-size: 14.5px;
      font-family: inherit;
      padding: 6px 2px;
    }

    .command-input::placeholder {
      color: var(--text-muted);
    }

    .icon-btn {
      width: 38px;
      height: 38px;
      border-radius: 12px;
      border: 1px solid var(--border);
      background: rgba(255, 255, 255, 0.04);
      color: var(--silver);
      display: inline-flex;
      align-items: center;
      justify-content: center;
      cursor: pointer;
      transition: all 0.18s ease;
      flex-shrink: 0;
    }

    .icon-btn:hover {
      background: rgba(255, 255, 255, 0.11);
      color: #ffffff;
    }

    .icon-btn.recording {
      background: #f4f5f7;
      color: #090a0d;
      border-color: #ffffff;
      box-shadow: 0 0 18px rgba(255, 255, 255, 0.45);
    }

    .send-btn {
      height: 38px;
      padding: 0 16px;
      border-radius: 12px;
      border: 1px solid rgba(255, 255, 255, 0.75);
      background: linear-gradient(180deg, #ffffff 0%, #cfd4de 100%);
      color: #090a0d;
      font-size: 13px;
      font-weight: 600;
      cursor: pointer;
      transition: transform 0.12s ease, opacity 0.18s ease;
      flex-shrink: 0;
    }

    .send-btn:hover { opacity: 0.92; }
    .send-btn:active { transform: scale(0.97); }

    @media (max-width: 540px) {
      .app { padding: 14px 14px 18px; }
      .brand-sub { display: none; }
      .mood-chip { font-size: 11px; padding: 4px 9px; }
      .gate-card { padding: 26px 20px 20px; }
    }
  </style>
</head>
<body>
  <div class="backdrop"></div>
  <div class="grid-overlay"></div>

  <!-- ================= ENTRY CONNECTION GATE ================= -->
  <div id="connectGate" class="connect-gate" role="dialog" aria-modal="true" aria-labelledby="gateTitle">
    <div class="gate-card">
      <div class="gate-emblem"></div>
      <div class="gate-eyebrow">CARBON MARK 5 · HARDWARE LINK</div>
      <h1 id="gateTitle" class="gate-title">Connect to Carbon Robot</h1>
      <p class="gate-desc">
        Pair with your Carbon ESP32 unit over Cloud Sync to unlock the neural AI interface and live OLED expressions.
      </p>

      <div class="telemetry-box">
        <div class="telemetry-row">
          <span>Cloud Relay</span>
          <span class="telemetry-val"><span class="dot live"></span>Render Active</span>
        </div>
        <div class="telemetry-row">
          <span>Carbon ESP32</span>
          <span class="telemetry-val">
            <span id="gateEspDot" class="dot"></span>
            <span id="gateEspText">Scanning...</span>
          </span>
        </div>
      </div>

      <label class="gate-audio-opt">
        <span>Enable Phone Speaker on Connect</span>
        <input id="gateSpeakerCheck" type="checkbox" checked />
      </label>

      <button id="connectBtn" class="connect-btn" type="button">
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
          <path d="M5 12.55a11 11 0 0 1 14.08 0"></path>
          <path d="M8.53 16.11a6 6 0 0 1 6.95 0"></path>
          <line x1="12" y1="20" x2="12.01" y2="20"></line>
        </svg>
        <span id="connectBtnText">Connect to Carbon Robot</span>
      </button>

      <div id="gateFeedback" class="gate-feedback">Power on Carbon Robot to establish a live hardware link.</div>
      <button id="demoBypassBtn" class="demo-bypass" type="button">
        Continue in Preview Mode (without ESP32)
      </button>
    </div>
  </div>

  <!-- ================= MAIN AI INTERFACE (LOCKED UNTIL CONNECTED) ================= -->
  <div id="appShell" class="app locked">
    <header>
      <div class="brand">
        <div class="brand-mark"></div>
        <div class="brand-text">
          <div class="brand-name">CARBON</div>
          <div class="brand-sub">MARK 5 · NEURAL COMPANION</div>
        </div>
      </div>

      <div class="header-controls">
        <button id="linkPill" class="esp-pill" type="button" title="Click to disconnect and return to lock screen">
          <span id="syncDot" class="dot live"></span>
          <span id="linkPillText">CARBON LINKED</span>
        </button>

        <button id="speakerToggle" class="speaker-btn" type="button" aria-pressed="false">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
            <polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"></polygon>
            <path id="spkWave1" d="M15.54 8.46a5 5 0 0 1 0 7.07" opacity="0.35"></path>
            <path id="spkWave2" d="M19.07 4.93a10 10 0 0 1 0 14.14" opacity="0.2"></path>
          </svg>
          <span id="speakerLabel">Speaker Off</span>
          <span class="toggle-track"><span class="toggle-thumb"></span></span>
        </button>
      </div>
    </header>

    <main>
      <div class="orb-stage">
        <canvas id="orbCanvas"></canvas>
        <div class="orb-shadow"></div>
      </div>

      <div class="status-stack">
        <div id="stateBadge" class="state-badge">
          <span class="dot live"></span>
          <span id="modeText">IDLE</span>
        </div>
        <div id="replyText" class="reply-text muted">
          Carbon Robot connected. Speak or type a command below.
        </div>
      </div>
    </main>

    <footer>
      <div class="mood-strip" id="moodStrip">
        <button class="mood-chip active" data-mode="idle">Idle</button>
        <button class="mood-chip" data-mode="listening">Listening</button>
        <button class="mood-chip" data-mode="thinking">Thinking</button>
        <button class="mood-chip" data-mode="happy">Happy</button>
        <button class="mood-chip" data-mode="love">Love</button>
        <button class="mood-chip" data-mode="angry">Angry</button>
        <button class="mood-chip" data-mode="goku">Goku</button>
        <button class="mood-chip" data-mode="sleepy">Sleep</button>
      </div>

      <div class="command-bar">
        <input id="promptInput" class="command-input" type="text" placeholder="Ask Carbon anything..." autocomplete="off" />
        <button id="micBtn" class="icon-btn" type="button" title="Speak to Carbon">
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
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

  <script>
  (() => {
    // =========================================================================
    // 1. CONNECTION GATE & HARDWARE HANDSHAKE
    // =========================================================================
    let isConnected = false;
    let isHardwareLive = false;
    let currentMode = "idle";
    let speakerOn = false;
    let lastReplyId = -1;
    let isSpeakingLocal = false;

    const appShell         = document.getElementById("appShell");
    const connectGate      = document.getElementById("connectGate");
    const connectBtn       = document.getElementById("connectBtn");
    const connectBtnText   = document.getElementById("connectBtnText");
    const gateEspDot       = document.getElementById("gateEspDot");
    const gateEspText      = document.getElementById("gateEspText");
    const gateFeedback     = document.getElementById("gateFeedback");
    const gateSpeakerCheck = document.getElementById("gateSpeakerCheck");
    const demoBypassBtn    = document.getElementById("demoBypassBtn");

    const linkPill      = document.getElementById("linkPill");
    const linkPillText  = document.getElementById("linkPillText");
    const syncDot       = document.getElementById("syncDot");
    const speakerToggle = document.getElementById("speakerToggle");
    const speakerLabel  = document.getElementById("speakerLabel");
    const spkWave1      = document.getElementById("spkWave1");
    const spkWave2      = document.getElementById("spkWave2");
    const modeText      = document.getElementById("modeText");
    const replyText     = document.getElementById("replyText");
    const promptInput   = document.getElementById("promptInput");
    const sendBtn       = document.getElementById("sendBtn");
    const micBtn        = document.getElementById("micBtn");
    const moodChips     = Array.from(document.querySelectorAll(".mood-chip"));

    function setSpeakerUI(enabled) {
      speakerOn = enabled;
      speakerToggle.classList.toggle("active", speakerOn);
      speakerToggle.setAttribute("aria-pressed", String(speakerOn));
      speakerLabel.textContent = speakerOn ? "Speaker On" : "Speaker Off";
      spkWave1.setAttribute("opacity", speakerOn ? "1" : "0.35");
      spkWave2.setAttribute("opacity", speakerOn ? "1" : "0.2");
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
      } catch (e) {
        gateEspText.textContent = "Offline";
        return false;
      }
    }

    async function unlockInterface(hardwareMatched) {
      isConnected = true;
      connectGate.classList.add("hidden");
      appShell.classList.remove("locked");

      syncDot.classList.toggle("live", hardwareMatched);
      linkPillText.textContent = hardwareMatched ? "CARBON LINKED" : "PREVIEW MODE";

      try {
        const res = await fetch("/state");
        const data = await res.json();
        lastReplyId = typeof data.reply_id === "number" ? data.reply_id : 0;
      } catch (e) {
        lastReplyId = 0;
      }

      if (gateSpeakerCheck.checked) {
        setSpeakerUI(true);
        replyText.classList.remove("muted");
        replyText.textContent = hardwareMatched
          ? "Carbon Robot linked. OLED sync and phone speaker are active."
          : "Connected in Preview Mode. Phone speaker is active.";
        speakText(hardwareMatched ? "Carbon robot connected." : "Carbon preview mode connected.");
      } else {
        setSpeakerUI(false);
        replyText.classList.remove("muted");
        replyText.textContent = hardwareMatched
          ? "Carbon Robot linked. Toggle Speaker On anytime to hear voice replies."
          : "Connected in Preview Mode.";
      }

      // Brief happy greeting on the physical OLED when connected
      if (hardwareMatched) {
        postState({ mode: "happy" });
        setVisualMode("happy");
        setTimeout(() => {
          if (!isSpeakingLocal) {
            setVisualMode("idle");
            postState({ mode: "idle" });
          }
        }, 2000);
      }
    }

    function lockInterface() {
      isConnected = false;
      if ("speechSynthesis" in window) window.speechSynthesis.cancel();
      isSpeakingLocal = false;
      setSpeakerUI(false);
      appShell.classList.add("locked");
      connectGate.classList.remove("hidden");
      connectBtn.disabled = false;
      connectBtnText.textContent = "Connect to Carbon Robot";
      gateFeedback.textContent = "Disconnected. Tap Connect to pair with Carbon Robot again.";
      demoBypassBtn.classList.remove("visible");
      checkRobotHeartbeat();
    }

    connectBtn.addEventListener("click", async () => {
      connectBtn.disabled = true;
      connectBtnText.textContent = "Handshaking with Carbon...";
      gateFeedback.textContent = "Checking live ESP32 heartbeat on Carbon Cloud...";

      // Short visual handshake + live status check
      const [online] = await Promise.all([
        checkRobotHeartbeat(),
        new Promise((r) => setTimeout(r, 950)),
      ]);

      if (online) {
        connectBtnText.textContent = "Connected!";
        gateFeedback.textContent = "Carbon Robot detected. Unlocking interface...";
        setTimeout(() => unlockInterface(true), 320);
      } else {
        connectBtn.disabled = false;
        connectBtnText.textContent = "Retry Robot Connection";
        gateFeedback.textContent = "Carbon Robot ESP32 not detected on Wi-Fi yet. Power on Carbon and tap Retry.";
        demoBypassBtn.classList.add("visible");
      }
    });

    demoBypassBtn.addEventListener("click", () => {
      unlockInterface(false);
    });

    linkPill.addEventListener("click", () => {
      lockInterface();
    });

    // Poll robot status periodically on the lock screen (and to keep pill updated)
    checkRobotHeartbeat();
    setInterval(checkRobotHeartbeat, 2000);

    // =========================================================================
    // 2. AI INTERFACE, MOOD SYNC & PHONE SPEAKER ENGINE
    // =========================================================================
    function setVisualMode(mode) {
      const m = (mode || "idle").toLowerCase();
      currentMode = m;
      modeText.textContent = m.toUpperCase();
      moodChips.forEach((chip) => {
        chip.classList.toggle("active", chip.dataset.mode === m);
      });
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

    function speakText(text) {
      if (!speakerOn || !text || !("speechSynthesis" in window)) return;
      window.speechSynthesis.cancel();
      const utter = new SpeechSynthesisUtterance(text);
      utter.rate = 1.02;
      utter.pitch = 0.98;

      utter.onstart = () => {
        isSpeakingLocal = true;
        setVisualMode("speaking");
        postState({ mode: "speaking" });
      };
      const finish = () => {
        isSpeakingLocal = false;
        setVisualMode("idle");
        postState({ mode: "idle" });
      };
      utter.onend = finish;
      utter.onerror = finish;
      window.speechSynthesis.speak(utter);
    }

    speakerToggle.addEventListener("click", async () => {
      if (!isConnected) return;
      const next = !speakerOn;
      setSpeakerUI(next);

      if (next) {
        try {
          const res = await fetch("/state");
          const data = await res.json();
          lastReplyId = typeof data.reply_id === "number" ? data.reply_id : 0;
        } catch (e) {
          lastReplyId = 0;
        }
        speakText("Phone speaker enabled.");
      } else {
        if ("speechSynthesis" in window) window.speechSynthesis.cancel();
        isSpeakingLocal = false;
        setVisualMode("idle");
        postState({ mode: "idle" });
      }
    });

    moodChips.forEach((chip) => {
      chip.addEventListener("click", () => {
        if (!isConnected) return;
        const mode = chip.dataset.mode;
        setVisualMode(mode);
        postState({ mode });
      });
    });

    async function sendPrompt(text) {
      if (!isConnected) return;
      const prompt = (text || "").trim();
      if (!prompt) return;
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
        if (data.reply) {
          replyText.textContent = data.reply;
          if (typeof data.reply_id === "number") lastReplyId = data.reply_id;
          if (speakerOn) {
            speakText(data.reply);
          } else {
            setVisualMode("speaking");
            setTimeout(() => {
              if (!isSpeakingLocal) {
                setVisualMode("idle");
                postState({ mode: "idle" });
              }
            }, Math.min(6000, Math.max(1800, data.reply.length * 48)));
          }
        }
      } catch (e) {
        replyText.textContent = "Could not reach Carbon backend.";
        setVisualMode("idle");
      }
    }

    sendBtn.addEventListener("click", () => {
      const val = promptInput.value;
      promptInput.value = "";
      sendPrompt(val);
    });

    promptInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter") sendBtn.click();
    });

    const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (SpeechRec) {
      const recog = new SpeechRec();
      recog.lang = "en-IN";
      recog.interimResults = false;

      micBtn.addEventListener("click", () => {
        if (!isConnected) return;
        if (!speakerOn) setSpeakerUI(true);
        micBtn.classList.add("recording");
        setVisualMode("listening");
        postState({ mode: "listening" });
        replyText.classList.remove("muted");
        replyText.textContent = "Listening...";
        try { recog.start(); } catch (e) {}
      });

      recog.onresult = (event) => {
        micBtn.classList.remove("recording");
        const transcript = event.results[0][0].transcript;
        sendPrompt(transcript);
      };

      recog.onerror = () => {
        micBtn.classList.remove("recording");
        setVisualMode("idle");
        postState({ mode: "idle" });
      };
      recog.onend = () => micBtn.classList.remove("recording");
    } else {
      micBtn.style.display = "none";
    }

    setInterval(async () => {
      if (!isConnected) return;
      try {
        const res = await fetch("/state");
        const data = await res.json();
        if (!isSpeakingLocal && data.mode && data.mode !== currentMode) {
          setVisualMode(data.mode);
        }
        if (typeof data.reply_id === "number" && data.reply_id > lastReplyId && data.reply) {
          lastReplyId = data.reply_id;
          replyText.classList.remove("muted");
          replyText.textContent = data.reply;
          if (speakerOn) speakText(data.reply);
        }
      } catch (e) {}
    }, 600);

    // =========================================================================
    // 3. REALISTIC RAYMARCHED 3D LIQUID-SILVER / OBSIDIAN ORB (PURE WEBGL GLSL)
    // =========================================================================
    const canvas = document.getElementById("orbCanvas");
    const gl = canvas.getContext("webgl", { alpha: true, antialias: true, powerPreference: "high-performance" });

    let pointerX = 0.0, pointerY = 0.0;
    let targetPtrX = 0.0, targetPtrY = 0.0;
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
      const vsSrc = `
        attribute vec2 aPos;
        varying vec2 vUv;
        void main() {
          vUv = aPos;
          gl_Position = vec4(aPos, 0.0, 1.0);
        }
      `;

      const fsSrc = `
        precision highp float;
        varying vec2 vUv;
        uniform float uTime;
        uniform vec2 uMouse;
        uniform float uAmp;
        uniform float uSpeed;
        uniform float uGlow;

        vec4 permute(vec4 x) { return mod(((x * 34.0) + 1.0) * x, 289.0); }
        vec4 taylorInvSqrt(vec4 r) { return 1.79284291400159 - 0.85373472095314 * r; }

        float snoise(vec3 v) {
          const vec2 C = vec2(1.0 / 6.0, 1.0 / 3.0);
          const vec4 D = vec4(0.0, 0.5, 1.0, 2.0);
          vec3 i  = floor(v + dot(v, C.yyy));
          vec3 x0 = v - i + dot(i, C.xxx);
          vec3 g  = step(x0.yzx, x0.xyz);
          vec3 l  = 1.0 - g;
          vec3 i1 = min(g.xyz, l.zxy);
          vec3 i2 = max(g.xyz, l.zxy);
          vec3 x1 = x0 - i1 + C.xxx;
          vec3 x2 = x0 - i2 + C.yyy;
          vec3 x3 = x0 - D.yyy;
          i = mod(i, 289.0);
          vec4 p = permute(permute(permute(
                    i.z + vec4(0.0, i1.z, i2.z, 1.0))
                  + i.y + vec4(0.0, i1.y, i2.y, 1.0))
                  + i.x + vec4(0.0, i1.x, i2.x, 1.0));
          float n_ = 1.0 / 7.0;
          vec3 ns = n_ * D.wyz - D.xzx;
          vec4 j = p - 49.0 * floor(p * ns.z * ns.z);
          vec4 x_ = floor(j * ns.z);
          vec4 y_ = floor(j - 7.0 * x_);
          vec4 x = x_ * ns.x + ns.yyyy;
          vec4 y = y_ * ns.x + ns.yyyy;
          vec4 h = 1.0 - abs(x) - abs(y);
          vec4 b0 = vec4(x.xy, y.xy);
          vec4 b1 = vec4(x.zw, y.zw);
          vec4 s0 = floor(b0) * 2.0 + 1.0;
          vec4 s1 = floor(b1) * 2.0 + 1.0;
          vec4 sh = -step(h, vec4(0.0));
          vec4 a0 = b0.xzyw + s0.xzyw * sh.xxyy;
          vec4 a1 = b1.xzyw + s1.xzyw * sh.zzww;
          vec3 p0 = vec3(a0.xy, h.x);
          vec3 p1 = vec3(a0.zw, h.y);
          vec3 p2 = vec3(a1.xy, h.z);
          vec3 p3 = vec3(a1.zw, h.w);
          vec4 norm = taylorInvSqrt(vec4(dot(p0,p0), dot(p1,p1), dot(p2,p2), dot(p3,p3)));
          p0 *= norm.x; p1 *= norm.y; p2 *= norm.z; p3 *= norm.w;
          vec4 m = max(0.6 - vec4(dot(x0,x0), dot(x1,x1), dot(x2,x2), dot(x3,x3)), 0.0);
          m = m * m;
          return 42.0 * dot(m * m, vec4(dot(p0,x0), dot(p1,x1), dot(p2,x2), dot(p3,x3)));
        }

        mat2 rot2(float a) {
          float c = cos(a), s = sin(a);
          return mat2(c, -s, s, c);
        }

        float mapOrb(vec3 p) {
          vec3 q = p;
          q.xz *= rot2(uTime * 0.22 + uMouse.x * 0.45);
          q.yz *= rot2(uTime * 0.14 - uMouse.y * 0.35);
          float t = uTime * uSpeed;
          float n1 = snoise(q * 1.45 + vec3(0.0, t * 0.45, t * 0.28));
          float n2 = snoise(q * 2.95 - vec3(t * 0.55, 0.0, t * 0.42)) * 0.42;
          float ridge = sin(q.y * 5.0 + t * 2.1) * 0.015 * uAmp;
          return length(p) - (0.96 + (n1 + n2) * uAmp + ridge);
        }

        vec3 calcNormal(vec3 p) {
          vec2 e = vec2(0.0028, -0.0028);
          return normalize(
            e.xyy * mapOrb(p + e.xyy) +
            e.yyx * mapOrb(p + e.yyx) +
            e.yxy * mapOrb(p + e.yxy) +
            e.xxx * mapOrb(p + e.xxx)
          );
        }

        vec3 studioEnv(vec3 r) {
          vec3 col = mix(vec3(0.04, 0.043, 0.052), vec3(0.16, 0.17, 0.20), smoothstep(-0.6, 0.7, r.y));
          float topBox = smoothstep(0.58, 0.92, r.y) * smoothstep(0.75, 0.1, abs(r.x));
          col += vec3(0.95, 0.96, 0.99) * topBox * 1.35;
          float leftStrip = smoothstep(0.42, 0.88, -r.x) * smoothstep(0.65, 0.0, abs(r.y - 0.12));
          col += vec3(0.76, 0.79, 0.85) * leftStrip * 0.85;
          float rightRim = smoothstep(0.55, 0.94, r.x) * smoothstep(0.55, 0.0, abs(r.y + 0.08));
          col += vec3(0.62, 0.65, 0.72) * rightRim * 0.55;
          float band = exp(-pow((r.y + 0.14) * 6.5, 2.0));
          col += vec3(0.30, 0.32, 0.37) * band;
          return col;
        }

        void main() {
          vec2 uv = vUv;
          float rad = length(uv);
          float bgHalo = exp(-rad * rad * 3.2) * (0.14 + uGlow * 0.12);
          vec3 bgCol = vec3(0.78, 0.81, 0.88) * bgHalo;

          if (rad > 0.96) {
            gl_FragColor = vec4(bgCol, clamp(bgHalo * 1.4, 0.0, 1.0));
            return;
          }

          vec3 ro = vec3(0.0, 0.0, 3.05);
          vec3 rd = normalize(vec3(uv * 1.18, -2.05));

          float t = 0.0;
          bool hit = false;
          for (int i = 0; i < 44; i++) {
            vec3 p = ro + rd * t;
            float d = mapOrb(p);
            if (d < 0.0022) { hit = true; break; }
            t += d * 0.76;
            if (t > 4.8) break;
          }

          if (!hit) {
            gl_FragColor = vec4(bgCol, clamp(bgHalo * 1.4, 0.0, 1.0));
            return;
          }

          vec3 pos = ro + rd * t;
          vec3 N = calcNormal(pos);
          vec3 V = normalize(-rd);
          vec3 R = reflect(-V, N);

          float ndotv = clamp(dot(N, V), 0.0, 1.0);
          float fresnel = pow(1.0 - ndotv, 3.2);

          vec3 L1 = normalize(vec3(-0.65, 0.82, 0.72));
          vec3 L2 = normalize(vec3(0.78, -0.35, 0.65));
          vec3 H1 = normalize(L1 + V);
          vec3 H2 = normalize(L2 + V);

          float diff1 = clamp(dot(N, L1), 0.0, 1.0);
          float spec1 = pow(clamp(dot(N, H1), 0.0, 1.0), 48.0);
          float spec2 = pow(clamp(dot(N, H2), 0.0, 1.0), 22.0);
          float heightAO = clamp((length(pos) - 0.86) * 4.2, 0.35, 1.08);

          vec3 baseMetal = mix(vec3(0.075, 0.08, 0.095), vec3(0.24, 0.255, 0.29), diff1);
          vec3 envRefl = studioEnv(R);
          vec3 col = mix(baseMetal, envRefl, 0.62 + fresnel * 0.34) * heightAO;

          col += vec3(0.96, 0.97, 1.0) * spec1 * 1.15;
          col += vec3(0.72, 0.76, 0.84) * spec2 * 0.42;
          col += vec3(0.88, 0.90, 0.95) * fresnel * (0.58 + uGlow * 0.45);

          float pulseWave = 0.5 + 0.5 * sin(pos.y * 7.0 - uTime * 4.5);
          col += vec3(0.85, 0.88, 0.95) * fresnel * pulseWave * uGlow * 0.25;

          col = col / (col + vec3(0.72));
          col = pow(col, vec3(0.92));

          float edgeAlpha = smoothstep(0.0, 0.14, ndotv);
          vec3 finalCol = mix(bgCol, col, edgeAlpha);
          float finalAlpha = max(edgeAlpha, clamp(bgHalo * 1.4, 0.0, 1.0));
          gl_FragColor = vec4(finalCol, finalAlpha);
        }
      `;

      function compile(type, src) {
        const s = gl.createShader(type);
        gl.shaderSource(s, src);
        gl.compileShader(s);
        return s;
      }

      const prog = gl.createProgram();
      gl.attachShader(prog, compile(gl.VERTEX_SHADER, vsSrc));
      gl.attachShader(prog, compile(gl.FRAGMENT_SHADER, fsSrc));
      gl.linkProgram(prog);
      gl.useProgram(prog);

      const buf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, buf);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1,-1, 1,-1, -1,1, 1,1]), gl.STATIC_DRAW);
      const loc = gl.getAttribLocation(prog, "aPos");
      gl.enableVertexAttribArray(loc);
      gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);

      const uTime  = gl.getUniformLocation(prog, "uTime");
      const uMouse = gl.getUniformLocation(prog, "uMouse");
      const uAmp   = gl.getUniformLocation(prog, "uAmp");
      const uSpeed = gl.getUniformLocation(prog, "uSpeed");
      const uGlow  = gl.getUniformLocation(prog, "uGlow");

      let curAmp = 0.045, curSpeed = 0.65, curGlow = 0.14;
      let startMs = performance.now();

      function drawFrame(now) {
        const t = (now - startMs) * 0.001;
        pointerX += (targetPtrX - pointerX) * 0.06;
        pointerY += (targetPtrY - pointerY) * 0.06;

        let tgtAmp = 0.052, tgtSpeed = 0.72, tgtGlow = 0.18;
        if (!isConnected) {
          tgtAmp = 0.036; tgtSpeed = 0.45; tgtGlow = 0.10;
        } else if (currentMode === "listening") {
          tgtAmp = 0.082; tgtSpeed = 1.35; tgtGlow = 0.62;
        } else if (currentMode === "thinking") {
          tgtAmp = 0.095; tgtSpeed = 2.05; tgtGlow = 0.55;
        } else if (currentMode === "speaking") {
          const cadence = 0.55 + 0.45 * Math.abs(Math.sin(t * 7.2) * Math.cos(t * 3.9));
          tgtAmp = 0.075 + cadence * 0.075;
          tgtSpeed = 2.35;
          tgtGlow = 0.55 + cadence * 0.45;
        } else if (currentMode === "angry" || currentMode === "goku") {
          tgtAmp = 0.135; tgtSpeed = 3.1; tgtGlow = 0.85;
        } else if (currentMode === "happy" || currentMode === "love") {
          tgtAmp = 0.078; tgtSpeed = 1.45; tgtGlow = 0.50;
        } else if (currentMode === "sleepy") {
          tgtAmp = 0.028; tgtSpeed = 0.35; tgtGlow = 0.06;
        }

        curAmp   += (tgtAmp   - curAmp)   * 0.08;
        curSpeed += (tgtSpeed - curSpeed) * 0.06;
        curGlow  += (tgtGlow  - curGlow)  * 0.08;

        gl.clearColor(0, 0, 0, 0);
        gl.clear(gl.COLOR_BUFFER_BIT);
        gl.uniform1f(uTime, t);
        gl.uniform2f(uMouse, pointerX, pointerY);
        gl.uniform1f(uAmp, curAmp);
        gl.uniform1f(uSpeed, curSpeed);
        gl.uniform1f(uGlow, curGlow);
        gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

        requestAnimationFrame(drawFrame);
      }
      requestAnimationFrame(drawFrame);
    } else {
      const ctx = canvas.getContext("2d");
      function drawFallback(now) {
        const w = canvas.width, h = canvas.height;
        const cx = w / 2, cy = h / 2;
        const r = Math.min(w, h) * (0.34 + Math.sin(now * 0.002) * 0.015);
        ctx.clearRect(0, 0, w, h);
        const grad = ctx.createRadialGradient(cx - r * 0.35, cy - r * 0.35, r * 0.08, cx, cy, r);
        grad.addColorStop(0, "#ffffff");
        grad.addColorStop(0.28, "#c2c8d4");
        grad.addColorStop(0.68, "#2b2f38");
        grad.addColorStop(1, "#0d0f14");
        ctx.beginPath();
        ctx.arc(cx, cy, r, 0, Math.PI * 2);
        ctx.fillStyle = grad;
        ctx.fill();
        requestAnimationFrame(drawFallback);
      }
      requestAnimationFrame(drawFallback);
    }
  })();
  </script>
</body>
</html>
"""


@app.route("/", methods=["GET"])
@app.route("/speaker", methods=["GET"])
def index():
    return render_template_string(CARBON_UI_HTML)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
