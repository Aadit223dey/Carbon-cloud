# Carbon Cloud — Render Deployment (Option A: Robot Speaker Voice)

## What's Included
- `app.py`: Flask backend with instant emotion fast-path (< 50ms), Gemini/Groq LLM brain, and `/api/audio/<id>` serving 8-bit unsigned 8kHz mono PCM directly to ESP32 GPIO 25 DAC + PAM8403 (Edge-TTS with automatic gTTS fallback).
- `templates/index.html`: Minimalist dark UI (Linear / Stripe / Apple aesthetic) with phone voice permanently muted, serialized BLE write queue, instant emotion fast-path, and guaranteed `STATE:LISTEN` & `STATE:SPEAK` sync.
- `requirements.txt`, `runtime.txt`, `Procfile`: Ready-to-deploy Render config.

## Deploy Steps
1. Extract and push all files in `carbon-cloud-render.zip` to your `carbon-cloud` GitHub repository.
2. In Render Dashboard -> Environment Variables, confirm `GEMINI_API_KEY` (or `GROQ_API_KEY`) is set.
3. Keep `gunicorn` at `--workers 1` (already configured in `Procfile`) so the `/api/audio/<id>` cache is shared across requests.
4. Open `Carbon_ESP32_Mark5_OptionA/Carbon_ESP32_Mark5_OptionA.ino` from `Carbon_ESP32_Mark5_OptionA.zip`, fill in your `WIFI_SSID`, `WIFI_PASSWORD`, and `RENDER_BASE_URL` at lines 18–20, and upload to your ESP32.
