from __future__ import annotations

import datetime
import time
from typing import Any

from config.settings import Settings
from memory.manager import MemoryManager
from tools.cloud_voice_tts import CloudNeuralVoiceEngine, VOICE_PRESETS
from tools.web_researcher import WebResearcher


class CloudToolkit:
    """
    Cloud-safe Mark-5 built-in toolset for Render / Docker + ESP32 Exhibition Robot.
    Supports live Web Research, Memory, Tasks, Instant Voice Switching, and ESP32 Robot Expressions.
    """

    def __init__(
        self,
        settings: Settings,
        memory: MemoryManager,
        researcher: WebResearcher,
        voice_engine: CloudNeuralVoiceEngine,
    ) -> None:
        self.settings = settings
        self.memory = memory
        self.researcher = researcher
        self.voice_engine = voice_engine
        self.last_robot_emotion: str | None = None
        self.last_oled_caption: str | None = None
        self.voice_changed_this_turn: bool = False

    def reset_turn_robot_state(self) -> None:
        self.last_robot_emotion = None
        self.last_oled_caption = None
        self.voice_changed_this_turn = False

    def tool_manifest_prompt(self) -> str:
        now = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=5, minutes=30)))
        now_str = now.strftime("%Y-%m-%d %I:%M %p IST (%A)")
        voices = ", ".join(VOICE_PRESETS.keys())
        return (
            f"### CURRENT LOCAL DATE & TIME (Asia/Kolkata)\n{now_str}\n\n"
            "### AVAILABLE CLOUD & ROBOT TOOLS (action_type='builtin_tool')\n"
            "1. `search_web` — args: `{\"query\": \"...\", \"max_results\": 4}` -> live web search for current facts.\n"
            "2. `explore_website_and_learn` — args: `{\"start_url_or_topic\": \"...\", \"goal\": \"...\", \"max_pages\": 3}` -> autonomously reads pages and saves verified facts to semantic memory.\n"
            "3. `remember_fact` — args: `{\"fact\": \"...\", \"topic\": \"general\"}` -> permanently stores a personal or exhibition fact.\n"
            "4. `add_daily_task` — args: `{\"title\": \"...\", \"due_at\": \"\"}` -> saves a reminder/task in SQLite.\n"
            "5. `list_daily_tasks` — args: `{\"include_done\": false}` -> lists saved tasks.\n"
            "6. `complete_daily_task` — args: `{\"task_id\": 1}` -> marks a task done.\n"
            f"7. `change_carbon_voice` — args: `{{\"voice\": \"next\"}}` -> switches Carbon's live neural voice immediately (pass 'next', 'female', 'male', 'indian', 'british', 'american', or one of: {voices}).\n"
            "8. `set_robot_expression` — args: `{\"emotion\": \"HAPPY|SURPRISED|THINK|SPEAK|IDLE\", \"oled_text\": \"short 1-2 line caption\"}` -> updates the ESP32 OLED eyes & PAM8403 speaker mood.\n"
            "9. `get_current_time` — args: `{}` -> returns exact IST date and time."
        )

    def execute(self, tool_name: str, args: dict[str, Any]) -> tuple[int, str, str]:
        try:
            if tool_name == "get_current_time":
                now = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=5, minutes=30)))
                return 0, now.strftime("%A, %d %B %Y — %I:%M %p IST"), ""

            if tool_name == "search_web":
                query = str(args.get("query", "")).strip()
                if not query:
                    return 1, "", "Missing 'query' argument."
                max_res = max(1, min(6, int(args.get("max_results", 4) or 4)))
                hits = self.researcher.search_web(query, max_results=max_res)
                lines = [f"- {h.get('title','')}: {h.get('snippet','')} ({h.get('url','')})" for h in hits]
                return 0, "\n".join(lines) or "No results found.", ""

            if tool_name == "explore_website_and_learn":
                target = str(args.get("start_url_or_topic", "")).strip()
                goal = str(args.get("goal", target)).strip()
                max_pages = max(1, min(4, int(args.get("max_pages", 3) or 3)))
                out = self.researcher.explore_website_and_learn(
                    start_url_or_topic=target, goal=goal, max_pages=max_pages
                )
                return 0, out, ""

            if tool_name == "remember_fact":
                fact = str(args.get("fact", "")).strip()
                topic = str(args.get("topic", "general")).strip() or "general"
                if not fact:
                    return 1, "", "Missing 'fact' argument."
                fid = self.memory.semantic.upsert_fact(
                    fact=fact,
                    topic=topic,
                    source_type="user_told",
                    confidence=0.95,
                    ttl_days=0,
                    tags=["user_memory", topic],
                )
                return 0, f"Remembered permanently ({fid}): {fact}", ""

            if tool_name == "add_daily_task":
                title = str(args.get("title", "")).strip()
                due_at = str(args.get("due_at", "")).strip()
                if not title:
                    return 1, "", "Missing 'title' argument."
                cur = self.memory.episodic.conn.execute(
                    "INSERT INTO daily_tasks (title, due_at, status, created_at_ts) VALUES (?, ?, 'pending', ?)",
                    (title, due_at, int(time.time())),
                )
                self.memory.episodic.conn.commit()
                return 0, f"Saved task #{cur.lastrowid}: {title}" + (f" (due: {due_at})" if due_at else ""), ""

            if tool_name == "list_daily_tasks":
                include_done = bool(args.get("include_done", False))
                sql = "SELECT id, title, due_at, status FROM daily_tasks"
                if not include_done:
                    sql += " WHERE status = 'pending'"
                sql += " ORDER BY id DESC LIMIT 25"
                rows = self.memory.episodic.conn.execute(sql).fetchall()
                if not rows:
                    return 0, "No pending tasks found.", ""
                lines = [
                    f"#{r['id']} [{r['status']}] {r['title']}" + (f" (due: {r['due_at']})" if r["due_at"] else "")
                    for r in rows
                ]
                return 0, "\n".join(lines), ""

            if tool_name == "complete_daily_task":
                tid = int(args.get("task_id", 0))
                self.memory.episodic.conn.execute(
                    "UPDATE daily_tasks SET status = 'done' WHERE id = ?", (tid,)
                )
                self.memory.episodic.conn.commit()
                return 0, f"Marked task #{tid} as done.", ""

            if tool_name == "change_carbon_voice":
                voice_req = str(args.get("voice", "next")).strip() or "next"
                desc = self.voice_engine.set_voice_by_name(voice_req)
                preset_key = self.voice_engine.get_active_preset_key()
                self.voice_changed_this_turn = True
                self.last_robot_emotion = "HAPPY"
                self.last_oled_caption = f"Voice: {preset_key.title()}"
                return 0, f"Voice switched to {desc}.", ""

            if tool_name == "set_robot_expression":
                emo = str(args.get("emotion", "HAPPY")).upper().strip()
                if emo not in {"HAPPY", "ANGRY", "SAD", "SURPRISED", "SLEEPY", "THINK", "SPEAK", "IDLE"}:
                    emo = "HAPPY"
                oled_text = str(args.get("oled_text", "")).strip()[:48]
                self.last_robot_emotion = emo
                if oled_text:
                    self.last_oled_caption = oled_text
                return 0, f"Robot expression set to {emo}" + (f" (OLED: {oled_text})" if oled_text else ""), ""

            return 1, "", f"Unknown cloud tool '{tool_name}'."
        except Exception as exc:
            return 1, "", f"Tool '{tool_name}' failed: {exc}"
