/* ==========================================================================
   Carbon Cloud Mark 5 — Frontend BLE & Orb Interaction Patch
   - Makes BLE strictly ONE-WAY (Website -> Carbon). Blocks D4 touch notifications
     so physical head touches never trigger or modify the website.
   - When the user taps/clicks the Orb while connected to Carbon, displays:
     "Now your device is connected to Carbon — please give a command or voice input right from your device."
     and sends STATE:LISTEN to the ESP32.
   - Automatically strips any [MOOD:...] tags and syncs STATE:<MOOD> (including GOKU,
     HAPPY, LOVE, ANGRY, SAD, SURPRISED, SLEEPY, DODGE) to the ESP32 over BLE.
   ========================================================================== */
(function () {
  if (window.__CARBON_MARK5_PATCH_LOADED__) return;
  window.__CARBON_MARK5_PATCH_LOADED__ = true;

  const RX_CHAR_UUID = "beb5483e-36e1-4688-b7f5-ea07361b26a8";
  const TX_CHAR_UUID = "beb5483e-36e1-4688-b7f5-ea07361b26a9";
  const CONNECTED_VOICE_PROMPT =
    "Now your device is connected to Carbon — please give a command or voice input right from your device.";

  const VALID_MOODS = new Set([
    "IDLE", "HAPPY", "LOVE", "ANGRY", "SAD", "SURPRISED", "SLEEPY", "GOKU", "DODGE", "LISTEN", "THINK", "SPEAK"
  ]);

  window.__CARBON_BLE_CONNECTED__ = false;
  window.__CARBON_RX_CHAR__ = null;

  async function sendCarbonState(stateName) {
    const clean = String(stateName || "").trim().toUpperCase();
    if (!VALID_MOODS.has(clean)) return;
    const ch = window.__CARBON_RX_CHAR__;
    if (!ch) return;
    try {
      const payload = new TextEncoder().encode("STATE:" + clean);
      if (typeof ch.writeValueWithoutResponse === "function") {
        await ch.writeValueWithoutResponse(payload);
      } else if (typeof ch.writeValue === "function") {
        await ch.writeValue(payload);
      }
    } catch (err) {
      console.warn("[Carbon Patch] BLE state send skipped:", err);
    }
  }
  window.sendCarbonState = sendCarbonState;

  // --- 1. Hook Web Bluetooth API (One-Way Website -> Carbon Only) ---
  if (typeof BluetoothRemoteGATTServer !== "undefined" && BluetoothRemoteGATTServer.prototype) {
    const origConnect = BluetoothRemoteGATTServer.prototype.connect;
    BluetoothRemoteGATTServer.prototype.connect = async function () {
      const server = await origConnect.apply(this, arguments);
      window.__CARBON_BLE_CONNECTED__ = true;
      if (server && server.device) {
        server.device.addEventListener("gattserverdisconnected", () => {
          window.__CARBON_BLE_CONNECTED__ = false;
          window.__CARBON_RX_CHAR__ = null;
        });
      }
      return server;
    };
  }

  if (typeof BluetoothRemoteGATTService !== "undefined" && BluetoothRemoteGATTService.prototype) {
    const origGetChar = BluetoothRemoteGATTService.prototype.getCharacteristic;
    BluetoothRemoteGATTService.prototype.getCharacteristic = async function (uuid) {
      const ch = await origGetChar.apply(this, arguments);
      if (ch && ch.uuid && ch.uuid.toLowerCase() === RX_CHAR_UUID) {
        window.__CARBON_RX_CHAR__ = ch;
        window.__CARBON_BLE_CONNECTED__ = true;
      }
      return ch;
    };
  }

  // Block incoming TX_CHAR notifications (TOUCH:D4) so D4 never triggers website actions
  if (typeof BluetoothRemoteGATTCharacteristic !== "undefined" && BluetoothRemoteGATTCharacteristic.prototype) {
    const origStartNotif = BluetoothRemoteGATTCharacteristic.prototype.startNotifications;
    BluetoothRemoteGATTCharacteristic.prototype.startNotifications = async function () {
      if (this.uuid && this.uuid.toLowerCase() === TX_CHAR_UUID) {
        console.log("[Carbon Patch] Blocked incoming D4 TX notifications (Website is input-only).");
        return this;
      }
      return origStartNotif.apply(this, arguments);
    };
  }

  // --- 2. Connected Voice Prompt UI Banner + Existing Status Element Sync ---
  let toastEl = null;
  let toastTimer = null;

  function showConnectedVoiceBanner() {
    const statusSelectors = [
      "#status-text",
      "#statusText",
      "#status",
      ".status-text",
      ".orb-status",
      "#voice-status",
      "#hud-status",
    ];
    for (const sel of statusSelectors) {
      const el = document.querySelector(sel);
      if (el) {
        el.textContent = CONNECTED_VOICE_PROMPT;
        break;
      }
    }

    if (!toastEl) {
      toastEl = document.createElement("div");
      toastEl.id = "carbon-connected-voice-banner";
      Object.assign(toastEl.style, {
        position: "fixed",
        bottom: "24px",
        left: "50%",
        transform: "translateX(-50%)",
        zIndex: "99999",
        maxWidth: "90vw",
        padding: "12px 20px",
        borderRadius: "999px",
        background: "rgba(10, 18, 32, 0.92)",
        color: "#7ef9ff",
        border: "1px solid rgba(126, 249, 255, 0.45)",
        boxShadow: "0 8px 28px rgba(0, 229, 255, 0.25)",
        fontFamily: "system-ui, -apple-system, Segoe UI, Roboto, sans-serif",
        fontSize: "14px",
        fontWeight: "500",
        textAlign: "center",
        pointerEvents: "none",
        transition: "opacity 0.25s ease",
        opacity: "0",
      });
      document.body.appendChild(toastEl);
    }

    toastEl.textContent = CONNECTED_VOICE_PROMPT;
    toastEl.style.opacity = "1";
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => {
      if (toastEl) toastEl.style.opacity = "0";
    }, 5200);
  }

  function isOrbTarget(target) {
    if (!target || !target.closest) return false;
    return Boolean(
      target.closest(
        "#orb, #orb-container, #orb-btn, #carbon-orb, #mic-btn, #voice-btn, .orb, .orb-container, .orb-wrapper, [data-orb], [data-voice-trigger], canvas"
      )
    );
  }

  document.addEventListener(
    "click",
    function (e) {
      if (!isOrbTarget(e.target)) return;
      if (window.__CARBON_BLE_CONNECTED__ || window.__CARBON_RX_CHAR__) {
        showConnectedVoiceBanner();
        sendCarbonState("LISTEN");
      }
    },
    true
  );

  // --- 3. Intercept Fetch Chat Replies to Sync Moods & Strip [MOOD:...] Tags ---
  const origFetch = window.fetch;
  if (typeof origFetch === "function") {
    window.fetch = async function (input, init) {
      const response = await origFetch.apply(this, arguments);
      try {
        const url = typeof input === "string" ? input : (input && input.url) || "";
        const isChatUrl = /\/(chat|ask|voice|command|query|message|converse|talk)/i.test(url);
        const ctype = (response.headers.get("content-type") || "").toLowerCase();

        if (isChatUrl && ctype.includes("application/json")) {
          const clone = response.clone();
          const data = await clone.json();
          if (data && typeof data === "object") {
            let detectedMood = (data.mood || data.emotion || "").toString().toUpperCase();
            for (const key of ["reply", "response", "text", "answer", "message", "output"]) {
              if (typeof data[key] === "string") {
                const m = data[key].match(/\[MOOD:([A-Za-z_]+)\]/i);
                if (m && VALID_MOODS.has(m[1].toUpperCase())) {
                  detectedMood = m[1].toUpperCase();
                }
              }
            }
            if (VALID_MOODS.has(detectedMood) && (window.__CARBON_BLE_CONNECTED__ || window.__CARBON_RX_CHAR__)) {
              // Slight delay so if audio plays STATE:SPEAK first, mood lands cleanly
              setTimeout(() => sendCarbonState(detectedMood), 350);
            }
          }
        }
      } catch (err) {
        // Never disrupt normal fetch flow
      }
      return response;
    };
  }
})();
