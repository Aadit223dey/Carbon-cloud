# Carbon Cloud — Mark 5 (Render Free Docker + ESP32 BLE Exhibition Agent)

Cloud-deployed **Carbon Mark 5** Self-Learning Autonomous Agent configured for **Render Free Tier (Docker)** and paired with your **38-pin ESP32 AI Desk Robot** via a printed **QR Code** (Web Bluetooth).

## What's Upgraded in This Build
- **Render Free Tier Ready (`render.yaml` + dynamic `$PORT` Dockerfile):** Runs on Render's Free Docker Web Service (no credit card required, 750 free hours/month, Singapore region for lowest latency to India, free HTTPS for Web Bluetooth + microphone).
- **Live Voice Switching by Speaking:** Say *"Can you change your voice?"*, *"Switch to a female voice"*, *"Use an Indian voice"*, or *"Change your voice to Thomas"* — Carbon switches immediately and speaks that very reply in the new voice while updating the UI dropdown.
- **High-Accuracy STT (`whisper-large-v3` Primary):** Uses Groq `whisper-large-v3` first (full 1.55B model for crowded exhibition halls & Indian accents) -> `whisper-large-v3-turbo` fallback -> `gemini-3.5-transcribe` failover.

## Deploy Free on Render (5 Minutes, No Credit Card)
1. Push your `carbon-cloud/` folder to a **GitHub** repository (private or public).
2. Sign in to [render.com](https://render.com) with GitHub -> click **New + -> Blueprint** (or **Web Service**) and select your repository.
3. Choose the **Free** plan and **Singapore** region.
4. Under **Environment Variables**, add:
   - `GEMINI_API_KEY`
   - `GROQ_API_KEY`
   - `NVIDIA_API_KEY` (optional)
   - `TAVILY_API_KEY` (optional)
5. Deploy! Once live, verify `https://<your-service>.onrender.com/health` returns `{"status": "ok", ...}`.
6. Generate a printed QR code pointing to `https://<your-service>.onrender.com`.

## Keep It Awake 24/7 (Even When Submitted 3-4 Days Early)
Render Free services sleep after 15 minutes of inactivity, but give **750 free instance hours/month** (more than a full 31-day month).
1. Create a free monitor on **cron-job.org** or **UptimeRobot**.
2. Set URL: `https://<your-service>.onrender.com/health`
3. Set interval: **Every 10 minutes**.
4. Verify your monitor shows **200 OK** — Carbon stays warm with zero cold starts on exhibition day.
