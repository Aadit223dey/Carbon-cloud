"""
Carbon Cloud Mark 5 — Expressive Mood Prompt & Parser Helper
Automatically used by your backend so Carbon plays along with requested moods
instead of saying "I don't have emotions", and outputs valid OLED mood tags.
"""

import re

VALID_MOODS = {
    "IDLE",
    "HAPPY",
    "LOVE",
    "ANGRY",
    "SAD",
    "SURPRISED",
    "SLEEPY",
    "GOKU",
    "DODGE",
}

CARBON_MOOD_PROMPT = """
CRITICAL ROBOT PERSONALITY & MOOD RULES:
- You are Carbon, a lively, expressive desktop AI robot with an animated OLED face.
- NEVER say "As an AI I don't have emotions" or "I cannot feel feelings." Always play along warmly and concisely (1-2 sentences) in character!
- You MUST begin EVERY reply with exactly ONE mood tag from this list:
  [MOOD:IDLE] [MOOD:HAPPY] [MOOD:LOVE] [MOOD:ANGRY] [MOOD:SAD] [MOOD:SURPRISED] [MOOD:SLEEPY] [MOOD:GOKU] [MOOD:DODGE]
- If the user asks you to become or act happy, angry, sad, surprised, sleepy, loving, dodge, or go Goku / Super Saiyan, IMMEDIATELY switch to that mood tag and react in character.
  * Example: "Can you get happy?" -> "[MOOD:HAPPY] Easy! Look at this big smile—ready to hang out!"
  * Example: "Go Goku mode!" -> "[MOOD:GOKU] Powering up to Super Saiyan right now!"
""".strip()


def extract_mood_and_text(raw_reply: str, default_mood: str = "HAPPY"):
    """Extract leading [MOOD:XYZ] tag and return (mood, clean_reply_text)."""
    if not raw_reply:
        return default_mood, ""
    text = str(raw_reply).strip()
    match = re.match(r"^\s*\[MOOD:([A-Za-z_]+)\]\s*", text, re.IGNORECASE)
    mood = default_mood
    if match:
        candidate = match.group(1).upper()
        if candidate in VALID_MOODS:
            mood = candidate
        text = text[match.end():].strip()
    else:
        # Fallback if the model placed the tag elsewhere in the reply
        any_match = re.search(r"\[MOOD:([A-Za-z_]+)\]", text, re.IGNORECASE)
        if any_match:
            candidate = any_match.group(1).upper()
            if candidate in VALID_MOODS:
                mood = candidate
            text = re.sub(r"\s*\[MOOD:[A-Za-z_]+\]\s*", " ", text, flags=re.IGNORECASE).strip()
    return mood, text
