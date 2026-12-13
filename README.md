# Carbon Mark 5 — Render Cloud Brain Update

## What's Upgraded
1. **Robot-Only Voice Output:** Phone speaker stays muted by default. The browser decodes `edge-tts` MP3 audio in memory to 8 kHz 8-bit PCM and streams it over Web Bluetooth (`beb5483e-36e1-4688-b7f5-ea07361b26a9`) straight to the ESP32 DAC (GPIO 25 -> PAM8403 speaker).
2. **Instant Emotion Fast-Path:** Requests like "get angry", "be sad", "happy", or "go Super Saiyan" bypass the LLM and play pre-cached audio in <50ms.
3. **Guaranteed State Sync:** Always triggers `LISTENING` on mic open, `THINKING` while fetching, and `SPEAKING` -> `SPEAK_END` whenever a reply arrives.

## Deploy on Render
1. Extract this ZIP and push all files to your Render-connected GitHub repo (replacing your old `app.py`, `static/index.html`, and `requirements.txt`).
2. In Render Dashboard -> **Environment**, make sure either `GROQ_API_KEY` (fastest) or `GEMINI_API_KEY` is set.
3. Start Command: `uvicorn app:app --host 0.0.0.0 --port $PORT`
4. Open the Render HTTPS URL in **Chrome on Android**, tap **Connect to Carbon (Bluetooth)**, and select `Carbon_Mark5`.
