import os
import time
import threading
import requests
from flask import Flask, jsonify, request, render_template_string

app = Flask(__name__)

state_lock = threading.Lock()
carbon_state = {
    "mode": "idle",       # idle | listening | thinking | speaking
    "reply": "",
    "reply_id": 0,
    "updated_at": time.time(),
}


def set_state(mode=None, reply=None):
    with state_lock:
        if mode is not None:
            carbon_state["mode"] = mode
        if reply is not None:
            carbon_state["reply"] = reply
            carbon_state["reply_id"] += 1
        carbon_state["updated_at"] = time.time()
        return dict(carbon_state)


@app.route("/", methods=["GET"])
@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "service": "Carbon Audio & OLED Sync Backend",
        "endpoints": ["/state", "/speak", "/chat", "/speaker"],
    })


@app.route("/state", methods=["GET", "POST"])
def state():
    if request.method == "POST":
        data = request.get_json(silent=True) or {}
        mode = data.get("mode")
        reply = data.get("reply")
        return jsonify(set_state(mode=mode, reply=reply))
    with state_lock:
        return jsonify(dict(carbon_state))


@app.route("/speak", methods=["POST"])
def speak():
    """Push any text string to the mobile phone speaker."""
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or data.get("reply") or "").strip()
    if not text:
        return jsonify({"error": "Missing 'text' field"}), 400
    updated = set_state(mode="speaking", reply=text)
    return jsonify(updated)


@app.route("/chat", methods=["POST"])
def chat():
    """Optional end-to-end prompt handler using Gemini API + phone speaker output."""
    data = request.get_json(silent=True) or {}
    prompt = (data.get("prompt") or "").strip()
    if not prompt:
        return jsonify({"error": "Missing 'prompt' field"}), 400

    set_state(mode="thinking")

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        fallback = f"You said: {prompt}. Set GEMINI_API_KEY on Render to enable full AI replies."
        return jsonify(set_state(mode="speaking", reply=fallback))

    try:
        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"gemini-2.5-flash:generateContent?key={api_key}"
        )
        payload = {
            "contents": [
                {
                    "parts": [
                        {
                            "text": (
                                "You are Carbon, a concise, friendly desktop AI companion. "
                                "Reply in 1 to 3 short spoken sentences without markdown symbols.\n\n"
                                f"User: {prompt}"
                            )
                        }
                    ]
                }
            ]
        }
        resp = requests.post(url, json=payload, timeout=20)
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
            reply_text = "I received your message, but had no text to speak."
        return jsonify(set_state(mode="speaking", reply=reply_text))
    except Exception as exc:
        err_reply = "Sorry, I ran into a network issue reaching the AI service."
        updated = set_state(mode="speaking", reply=err_reply)
        updated["detail"] = str(exc)
        return jsonify(updated), 502


SPEAKER_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Carbon Audio Link</title>
  <style>
    * { box-sizing: border-box; }
    body {
      margin: 0;
      min-height: 100vh;
      background: #0b0f17;
      color: #f1f5f9;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      display: flex;
      align-items: center;
      justify-content: center;
      padding: 20px;
    }
    .card {
      width: 100%;
      max-width: 420px;
      background: #131a29;
      border: 1px solid #243047;
      border-radius: 18px;
      padding: 24px;
      text-align: center;
      box-shadow: 0 12px 32px rgba(0, 0, 0, 0.45);
    }
    h1 { margin: 0 0 6px; font-size: 22px; letter-spacing: 0.4px; }
    .sub { color: #94a3b8; font-size: 13px; margin-bottom: 20px; }
    .badge {
      display: inline-block;
      padding: 6px 14px;
      border-radius: 999px;
      font-size: 13px;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.8px;
      background: #1e293b;
      color: #38bdf8;
      margin-bottom: 18px;
    }
    button {
      width: 100%;
      padding: 14px 18px;
      border: none;
      border-radius: 12px;
      font-size: 16px;
      font-weight: 600;
      cursor: pointer;
      margin-bottom: 12px;
      transition: transform 0.08s ease, opacity 0.15s ease;
    }
    button:active { transform: scale(0.98); }
    #armBtn { background: #0284c7; color: #fff; }
    #armBtn.connected { background: #059669; }
    #micBtn { background: #1e293b; color: #e2e8f0; border: 1px solid #334155; }
    .row { display: flex; gap: 8px; margin-top: 8px; }
    input {
      flex: 1;
      padding: 12px;
      border-radius: 10px;
      border: 1px solid #334155;
      background: #0f172a;
      color: #f8fafc;
      font-size: 14px;
    }
    #sendBtn { width: auto; padding: 12px 16px; margin: 0; background: #2563eb; color: #fff; }
    .reply-box {
      margin-top: 16px;
      padding: 14px;
      border-radius: 12px;
      background: #0f172a;
      border: 1px solid #1e293b;
      font-size: 14px;
      line-height: 1.45;
      color: #cbd5e1;
      min-height: 64px;
      text-align: left;
    }
  </style>
</head>
<body>
  <div class="card">
    <h1>CARBON AUDIO LINK</h1>
    <div class="sub">Phone Speaker &amp; ESP32 OLED Sync</div>
    <div id="modeBadge" class="badge">MODE: IDLE</div>

    <button id="armBtn">Tap to Enable Phone Speaker</button>
    <button id="micBtn">Hold / Tap to Talk</button>

    <div class="row">
      <input id="textInput" type="text" placeholder="Or type a message to Carbon..." />
      <button id="sendBtn">Send</button>
    </div>

    <div id="replyBox" class="reply-box">Tap the button above once to unlock mobile audio playback.</div>
  </div>

  <script>
    let armed = false;
    let lastReplyId = -1;
    let isSpeaking = false;

    const armBtn = document.getElementById("armBtn");
    const micBtn = document.getElementById("micBtn");
    const modeBadge = document.getElementById("modeBadge");
    const replyBox = document.getElementById("replyBox");
    const textInput = document.getElementById("textInput");
    const sendBtn = document.getElementById("sendBtn");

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
      if (!armed || !text) return;
      window.speechSynthesis.cancel();
      const utter = new SpeechSynthesisUtterance(text);
      utter.rate = 1.02;
      utter.pitch = 1.0;

      utter.onstart = () => {
        isSpeaking = true;
        modeBadge.innerText = "MODE: SPEAKING";
        postState({ mode: "speaking" });
      };
      utter.onend = () => {
        isSpeaking = false;
        modeBadge.innerText = "MODE: IDLE";
        postState({ mode: "idle" });
      };
      utter.onerror = () => {
        isSpeaking = false;
        modeBadge.innerText = "MODE: IDLE";
        postState({ mode: "idle" });
      };
      window.speechSynthesis.speak(utter);
    }

    armBtn.onclick = async () => {
      armed = true;
      armBtn.classList.add("connected");
      armBtn.innerText = "Speaker Connected";
      // Sync current reply_id so old messages don't replay
      try {
        const res = await fetch("/state");
        const data = await res.json();
        lastReplyId = data.reply_id || 0;
      } catch (e) {
        lastReplyId = 0;
      }
      speakText("Carbon phone speaker connected.");
      replyBox.innerText = "Listening for Carbon responses...";
    };

    async function sendPrompt(prompt) {
      if (!prompt) return;
      replyBox.innerText = "You: " + prompt + "\nCarbon is thinking...";
      modeBadge.innerText = "MODE: THINKING";
      await fetch("/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ prompt }),
      });
    }

    sendBtn.onclick = () => {
      const val = textInput.value.trim();
      if (!val) return;
      textInput.value = "";
      sendPrompt(val);
    };

    textInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter") sendBtn.click();
    });

    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (SpeechRecognition) {
      const recog = new SpeechRecognition();
      recog.lang = "en-IN";
      recog.interimResults = false;

      micBtn.onclick = () => {
        if (!armed) armBtn.click();
        modeBadge.innerText = "MODE: LISTENING";
        postState({ mode: "listening" });
        micBtn.innerText = "Listening...";
        recog.start();
      };

      recog.onresult = (event) => {
        const transcript = event.results[0][0].transcript;
        micBtn.innerText = "Hold / Tap to Talk";
        sendPrompt(transcript);
      };

      recog.onerror = () => {
        micBtn.innerText = "Hold / Tap to Talk";
        postState({ mode: "idle" });
      };
    } else {
      micBtn.style.display = "none";
    }

    setInterval(async () => {
      try {
        const res = await fetch("/state");
        const data = await res.json();
        if (!isSpeaking && data.mode) {
          modeBadge.innerText = "MODE: " + data.mode.toUpperCase();
        }
        if (armed && typeof data.reply_id === "number" && data.reply_id > lastReplyId && data.reply) {
          lastReplyId = data.reply_id;
          replyBox.innerText = data.reply;
          speakText(data.reply);
        }
      } catch (e) {}
    }, 550);
  </script>
</body>
</html>
"""


@app.route("/speaker", methods=["GET"])
def speaker():
    return render_template_string(SPEAKER_HTML)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
