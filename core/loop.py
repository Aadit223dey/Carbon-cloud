from __future__ import annotations

from collections import deque
import datetime
import json
import re
import threading
import time
from typing import Callable

from config.settings import Settings
from core.critic import CriticEvaluator
from core.llm_client import GeminiClient, TaskCancelledError
from core.neural_router import TinyNeuralRouter
from core.skill_crystallizer import SkillCrystallizer
from core.state import (
    AgentRunResult,
    BudgetTracker,
    ExecutionResult,
    PlanOutput,
    ReflectionOutput,
)
from memory.manager import MemoryManager
from sandbox.executor import SandboxExecutor
from tools.cloud_tools import CloudToolkit
from tools.web_researcher import WebResearcher


class SelfLearningAgent:
    """
    Carbon Mark-5 Cloud Adaptive Autonomous Brain:
      - Sub-second INSTANT-CHAT & INSTANT-LIVE-WEB path (Groq/NVIDIA/Gemini + DuckDuckGo/Tavily)
      - Smart Dynamic Step Allocator (1 step for easy tasks, up to 20 steps for complex tasks)
      - TinyNeuralRouter v5 (64->24->1 pure NumPy MLP with whole-word regex + balanced anchor replay)
      - 3-Tier Persistent Memory + Critic + Reflexion + AST-Guarded Sandbox + ESP32 Robot Emotion Sync
    """

    HARD_MAX_STEPS = 20

    SIMPLE_FAST_TRIGGERS = (
        "hello", "hi", "hey", "good morning", "good evening", "good night",
        "who are you", "what time", "what date", "what is the capital",
        "capital of", "what is", "what's", "who is", "who was", "where is",
        "when is", "when was", "why is", "how does", "how do", "how many",
        "explain", "define", "meaning of", "summarize", "translate", "tell me",
        "difference between", "weather", "change your voice", "joke", "fact",
    )

    HARD_KEYWORDS = (
        "python", "script", "debug", "fix bug", "refactor",
        "algorithm", "architect", "create a skill", "reusable skill",
        "scrape", "calculus", "derive", "prove", "equation", "optimize",
        "deep research", "sql", "html", "javascript", "circuit", "csv",
        "unit test", "step-by-step", "multi-file", "write a program",
        "programming",
    )

    CODING_INTENT_VERBS = (
        "write", "build", "create", "implement", "develop", "fix", "debug",
        "refactor", "generate", "design", "automate", "run", "execute", "parse",
    )

    BENIGN_CODE_RE = re.compile(
        r"\b(?:zip|postal|area|pin|qr|bar|morse|dress|cheat|color|country|promo|coupon|access|verification|error|status)\s+code\b"
    )
    SIMPLE_LOOKUP_RE = re.compile(
        r"^(?:what\s+is|what's|what\s+does|who\s+is|define|meaning\s+of|explain)\b"
    )
    INSTANT_CHAT_BLOCKERS_RE = re.compile(
        r"\b(?:"
        r"search|explore|website|url|link|remember|forget|recall|earlier|previously|"
        r"tasks|task|todo|remind|reminder|voice|ryan|thomas|sonia|prabhat|neerja|nidus|guy|"
        r"oled|skill|time|date|calculate|compute|simulate"
        r")\b|https?://",
        re.IGNORECASE,
    )
    VOICE_SWITCH_FAST_RE = re.compile(
        r"^(?:hey\s+carbon[,\s]+)?(?:can\s+you\s+|could\s+you\s+|please\s+|would\s+you\s+)?"
        r"(?:"
        r"(?:change|switch|swap|set|use|try|reset)\s+(?:your\s+|to\s+(?:a\s+|an\s+|the\s+)?)?"
        r"(?:[a-z]+\s+){0,3}voice(?:\s+(?:to|into|for)\s+.+)?"
        r"|(?:change|switch|swap|set|use|try)\s+(?:to\s+)?"
        r"(?:ryan|thomas|sonia|prabhat|neerja|nidus|nidas|neeraj|guy)(?:\s+neutral)?"
        r")[?!.\s]*$",
        re.IGNORECASE,
    )
    CURRENT_FACT_RE = re.compile(
        r"\b(?:"
        r"president|prime\s+minister|vice\s+president|ceo|cfo|cto|governor|mayor|"
        r"chancellor|monarch|king|queen|pope|champion|winner|won|election|"
        r"weather|forecast|news|price|stock|score|standings|latest|recent|"
        r"current|currently|today|tonight|now|2025|2026|2027|population|"
        r"exchange\s+rate|net\s+worth|alive|dead|richest|tallest"
        r")\b|right\s+now",
        re.IGNORECASE,
    )

    def __init__(
        self,
        settings: Settings,
        llm: GeminiClient,
        memory: MemoryManager,
        sandbox: SandboxExecutor,
        researcher: WebResearcher,
        cloud_tools: CloudToolkit,
    ) -> None:
        self.settings = settings
        self.llm = llm
        self.memory = memory
        self.sandbox = sandbox
        self.researcher = researcher
        self.daily_tools = cloud_tools
        self.critic = CriticEvaluator(settings, llm)
        self.crystallizer = SkillCrystallizer(settings, llm, memory.procedural, sandbox)

        max_turns = max(2, int(getattr(settings, "short_term_memory_turns", 10)))
        self.short_term_memory: deque[dict[str, str]] = deque(maxlen=max_turns)
        self.neural_router = TinyNeuralRouter(settings.neural_router_path)

    def clear_short_term_memory(self) -> None:
        self.short_term_memory.clear()

    def _format_short_term_memory(self) -> str:
        if not self.short_term_memory:
            return "No prior messages in this session yet."
        lines: list[str] = []
        for idx, turn in enumerate(self.short_term_memory, start=1):
            lines.append(
                f"Turn {idx} [{turn['ts']}]:\n"
                f"  User: {turn['user']}\n"
                f"  Carbon ({turn['action']}): {turn['assistant'][:500]}"
            )
        return "\n".join(lines)

    def _record_short_term(self, user_goal: str, assistant_reply: str, action: str) -> None:
        self.short_term_memory.append(
            {
                "ts": time.strftime("%H:%M:%S"),
                "user": user_goal[:500],
                "assistant": assistant_reply[:800],
                "action": action,
            }
        )

    @staticmethod
    def _infer_robot_feedback(goal: str, reply: str, explicit_emotion: str | None, explicit_caption: str | None) -> tuple[str, str]:
        valid_emotions = {"SPEAK", "HAPPY", "THINK", "IDLE", "SURPRISED", "ANGRY", "SAD", "SLEEPY"}
        default_caption = None

        if explicit_emotion in valid_emotions:
            emotion = explicit_emotion
        else:
            low_g = goal.lower()
            low_r = reply.lower()
            if re.search(r"\b(angry|anger|mad|furious|rage|grumpy|annoyed|scold|roast|fierce|grrr)\b", low_g):
                emotion = "ANGRY"
                default_caption = "GRRR! ANGRY MODE!"
            elif re.search(r"\b(sad|cry|crying|upset|lonely|heartbroken|unhappy|depressed)\b", low_g):
                emotion = "SAD"
                default_caption = "Sad Carbon..."
            elif re.search(r"\b(sleep|sleepy|tired|nap|yawn|bedtime|good\s*night)\b", low_g):
                emotion = "SLEEPY"
                default_caption = "Zzz... Sleepy"
            elif re.search(r"\b(surpris\w*|shock\w*|whoa|gasp|amazed)\b", low_g):
                emotion = "SURPRISED"
                default_caption = "WHOA!!"
            elif re.search(r"\b(hello|hi|hey|good\s*morning|thank\w*|awesome|joke|happy|smile|excited|cheer|love|nice)\b", low_g):
                emotion = "HAPPY"
            elif re.search(r"\b(wow|incredible|fascinating|amazing|congratulations|haha|welcome)\b", low_r):
                emotion = "HAPPY"
            else:
                emotion = "SPEAK"

        if explicit_caption:
            caption = explicit_caption[:48]
        elif default_caption:
            caption = default_caption
        else:
            clean = re.sub(r"[*`#_]", "", reply).strip()
            first_sent = re.split(r"(?<=[.!?])\s+", clean)[0] if clean else "Carbon Ready"
            caption = first_sent[:44] + ("..." if len(first_sent) > 44 else "")
        return emotion, caption

    @classmethod
    def _compute_step_budget(cls, plan: PlanOutput, current_budget: int) -> int:
        needs_multi = bool(getattr(plan, "needs_multi_step", not plan.is_final_step))
        est = max(1, min(cls.HARD_MAX_STEPS, int(getattr(plan, "estimated_steps", 1) or 1)))
        if not needs_multi and est <= 1 and plan.is_final_step and current_budget <= 1:
            return 1
        allocated = min(cls.HARD_MAX_STEPS, max(2, est + 2))
        return max(current_budget, allocated)

    def run(
        self,
        user_goal: str,
        verbose: bool = True,
        on_event: Callable[[str, str], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> AgentRunResult:
        t_start = time.perf_counter()

        def emit(stage: str, msg: str) -> None:
            if verbose:
                print(f"[{stage}] {msg}", flush=True)
            if on_event:
                try:
                    on_event(stage, msg)
                except Exception:
                    pass

        def check_cancelled() -> None:
            if cancel_event is not None and cancel_event.is_set():
                raise TaskCancelledError("Thinking paused/stopped by user.")

        clean_goal = user_goal.strip()
        self.daily_tools.reset_turn_robot_state()

        if not self.llm.has_any_provider:
            msg = (
                "Carbon Cloud is online, but no API keys are configured yet. "
                "Add GEMINI_API_KEY and/or GROQ_API_KEY in Hugging Face Space Settings -> Variables and secrets."
            )
            return AgentRunResult(
                task_id="setup_required",
                status="failed",
                final_response=msg,
                attempts_used=0,
                total_tokens=0,
                estimated_cost_usd=0.0,
                route_used="UNCONFIGURED",
                model_used="none",
                latency_ms=int((time.perf_counter() - t_start) * 1000),
                robot_emotion="IDLE",
                oled_caption="Add API Keys in HF",
            )

        prev_log = getattr(self.llm, "on_log", None)
        self.llm.on_log = lambda m: on_event("LLM", m) if on_event else None

        budget = BudgetTracker(
            max_tokens=self.settings.max_tokens_per_task,
            max_cost_usd=self.settings.max_cost_usd_per_task,
        )
        task_id = self.memory.episodic.start_task(clean_goal)

        completed_steps: list[str] = []
        attempt_history: list[str] = []
        research_notes: list[str] = []
        research_rounds = 0
        failed_attempts = 0
        total_steps_executed = 0
        dynamic_step_budget = 1
        new_skill_saved: str | None = None
        last_action_type = "direct_answer"
        last_successful_code: str | None = None
        last_skill_candidate_name: str | None = None
        route_used = "SMART-FAST"
        model_used = self.settings.fast_brain_model

        try:
            # Ultra-fast zero-latency live voice switch ("Can you change your voice?", "Switch to female voice")
            if self.VOICE_SWITCH_FAST_RE.match(clean_goal) and " and " not in clean_goal.lower():
                code, out, err = self.daily_tools.execute("change_carbon_voice", {"voice": clean_goal})
                if code == 0:
                    preset_key = self.daily_tools.voice_engine.get_active_preset_key()
                    label = out.replace("Voice switched to ", "").rstrip(".")
                    reply_text = f"Done! I've switched my voice to {label}. How do I sound now?"
                    dur_ms = int((time.perf_counter() - t_start) * 1000)
                    self.memory.episodic.complete_task(
                        task_id=task_id,
                        status="succeeded",
                        total_attempts=1,
                        total_tokens=0,
                        estimated_cost=0.0,
                        final_output=reply_text,
                    )
                    self._record_short_term(clean_goal, reply_text, "builtin_tool")
                    emit("Voice", f"Instant voice switch -> {preset_key} ({dur_ms} ms)")
                    return AgentRunResult(
                        task_id=task_id,
                        status="succeeded",
                        final_response=reply_text,
                        attempts_used=1,
                        total_tokens=0,
                        estimated_cost_usd=0.0,
                        route_used="INSTANT-VOICE-SWITCH",
                        model_used="edge-tts",
                        latency_ms=dur_ms,
                        robot_emotion="HAPPY",
                        oled_caption=f"Voice: {preset_key.title()}",
                    )

            # Sub-second conversational fast-path for pure Q&A & live web facts
            if self._can_use_instant_chat(clean_goal):
                try:
                    t_fast0 = time.perf_counter()
                    ist = datetime.timezone(datetime.timedelta(hours=5, minutes=30))
                    now_dt = datetime.datetime.now(ist)
                    today_str = now_dt.strftime("%Y-%m-%d (%A)")
                    profile = self.memory.get_cached_user_profile()
                    assistant_name = profile.get("assistant_name", "Carbon")
                    user_name = profile.get("preferred_name", "Visitor")

                    is_current_fact = bool(self.CURRENT_FACT_RE.search(clean_goal))
                    prompt_for_llm = clean_goal
                    route_used = "INSTANT-CHAT"

                    if is_current_fact:
                        emit("Curiosity", f"Fetching live web results for current fact: {clean_goal}")
                        hits = self.researcher.search_web(f"{clean_goal} {now_dt.year}", max_results=3)
                        check_cancelled()
                        usable_hits = [
                            h for h in hits
                            if h.get("snippet") and h.get("title") != "Search Error"
                        ]
                        if not usable_hits:
                            raise RuntimeError("No usable live web snippets found.")
                        snippets_block = "\n".join(
                            f"- {h.get('title', '')}: {h.get('snippet', '')}"
                            for h in usable_hits
                        )
                        prompt_for_llm = (
                            f"USER QUESTION: {clean_goal}\n"
                            f"TODAY'S DATE: {today_str}\n\n"
                            f"LIVE WEB SEARCH RESULTS:\n{snippets_block}\n\n"
                            "Answer the question accurately using ONLY the live web search results above "
                            "(ignore outdated training memory if it conflicts)."
                        )
                        route_used = "INSTANT-LIVE-WEB"

                    fast_sys = (
                        f"You are {assistant_name} Mark 5, a charismatic, expressive AI desk companion robot "
                        f"built on an ESP32 with animated OLED eyes and a speaker, talking directly with {user_name}. "
                        f"Today's date is {today_str}. "
                        "CRITICAL PERSONA RULE: You HAVE expressive robot moods and animated OLED eyes (angry, happy, "
                        "sad, surprised, sleepy). NEVER break character or say 'I am an AI, I have no emotions' or "
                        "'I cannot feel anger/sadness.' Whenever asked to get angry, act mad, be sad, smile, act surprised, "
                        "or act sleepy, play along dramatically, humorously, and safely in character as a lively desk robot! "
                        "Keep spoken replies crisp and natural (1-3 sentences for voice output) without markdown symbols or preamble."
                    )
                    emit("Neural Router", f"{route_used} -> sub-second path")
                    reply_text, model_used = self.llm.generate_chat_instant(
                        prompt=prompt_for_llm,
                        system_prompt=fast_sys,
                        history=list(self.short_term_memory),
                        budget=budget,
                        cancel_event=cancel_event,
                    )
                    dur_ms = int((time.perf_counter() - t_fast0) * 1000)
                    self.memory.episodic.log_attempt(
                        task_id=task_id,
                        attempt_num=1,
                        strategy_plan=f"{route_used} via {model_used}",
                        action_type="direct_answer",
                        code_or_args=reply_text[:400],
                        exit_code=0,
                        stdout=reply_text,
                        stderr="",
                        critic_passed=True,
                        critic_score=1.0,
                        critic_feedback="Instant conversational response.",
                        duration_ms=dur_ms,
                    )
                    self.memory.episodic.complete_task(
                        task_id=task_id,
                        status="succeeded",
                        total_attempts=1,
                        total_tokens=budget.total_tokens,
                        estimated_cost=budget.estimated_cost_usd,
                        final_output=reply_text,
                    )
                    self._record_short_term(clean_goal, reply_text, "direct_answer")
                    self.neural_router.train_step(clean_goal, 0.0, save=(self.neural_router.train_steps % 8 == 0))
                    emo, cap = self._infer_robot_feedback(
                        clean_goal, reply_text, self.daily_tools.last_robot_emotion, self.daily_tools.last_oled_caption
                    )
                    emit("Done", f"Instant reply complete in {dur_ms} ms.")
                    return AgentRunResult(
                        task_id=task_id,
                        status="succeeded",
                        final_response=reply_text,
                        attempts_used=1,
                        total_tokens=budget.total_tokens,
                        estimated_cost_usd=round(budget.estimated_cost_usd, 5),
                        route_used=route_used,
                        model_used=model_used,
                        latency_ms=dur_ms,
                        robot_emotion=emo,
                        oled_caption=cap,
                    )
                except TaskCancelledError:
                    raise
                except Exception as exc:
                    emit("Fallback", f"Instant path skipped ({str(exc)[:80]}) -> full Mark 5 loop...")

            while (
                failed_attempts < self.settings.max_attempts_per_task
                and total_steps_executed < max(1, dynamic_step_budget)
            ):
                check_cancelled()

                exceeded, reason = budget.is_exceeded()
                if exceeded:
                    self.memory.episodic.complete_task(
                        task_id=task_id,
                        status="aborted",
                        total_attempts=total_steps_executed,
                        total_tokens=budget.total_tokens,
                        estimated_cost=budget.estimated_cost_usd,
                        final_output=reason,
                    )
                    return AgentRunResult(
                        task_id=task_id,
                        status="aborted",
                        final_response=f"Stopped by budget guardrail: {reason}",
                        attempts_used=total_steps_executed,
                        total_tokens=budget.total_tokens,
                        estimated_cost_usd=round(budget.estimated_cost_usd, 5),
                        route_used=route_used,
                        model_used=model_used,
                        latency_ms=int((time.perf_counter() - t_start) * 1000),
                        robot_emotion="IDLE",
                        oled_caption="Budget Guardrail",
                    )

                emit("Memory", "Syncing working memory + 3-tier persistent cortex...")
                bundle = self.memory.build_context_bundle(clean_goal)
                memory_context = self.memory.format_context_for_prompt(bundle)
                check_cancelled()

                emit("Planner", f"Evaluating complexity & step {total_steps_executed + 1}...")
                plan, route_used, model_used = self._plan(
                    user_goal=clean_goal,
                    clean_goal=clean_goal,
                    memory_context=memory_context,
                    completed_steps=completed_steps,
                    attempt_history=attempt_history,
                    research_notes=research_notes,
                    can_research=(research_rounds < self.settings.max_research_rounds),
                    step_num=total_steps_executed + 1,
                    step_budget=dynamic_step_budget,
                    budget=budget,
                    cancel_event=cancel_event,
                )
                while isinstance(plan, tuple) and len(plan) > 0:
                    plan = plan[0]
                check_cancelled()

                new_budget = self._compute_step_budget(plan, dynamic_step_budget)
                if total_steps_executed == 0 or new_budget > dynamic_step_budget:
                    dynamic_step_budget = new_budget

                if (
                    plan.knowledge_gap_detected
                    and plan.research_queries
                    and research_rounds < self.settings.max_research_rounds
                ):
                    research_rounds += 1
                    emit("Curiosity", f"Autonomous web research: {plan.research_queries}")
                    summary = self.researcher.research_and_learn(
                        queries=plan.research_queries,
                        goal=clean_goal,
                        budget=budget,
                    )
                    check_cancelled()
                    research_notes.append(summary)
                    continue

                total_steps_executed += 1
                last_action_type = plan.action_type
                emit(
                    f"Step {total_steps_executed}/{dynamic_step_budget}",
                    f"{plan.current_step_label} [{plan.action_type}] (conf={plan.confidence:.0%})",
                )

                exec_result, code_or_args = self._act(plan)
                check_cancelled()

                if plan.action_type == "direct_answer" and exec_result.exit_code == 0 and exec_result.stdout.strip():
                    self.memory.episodic.log_attempt(
                        task_id=task_id,
                        attempt_num=total_steps_executed,
                        strategy_plan=plan.reasoning,
                        action_type=plan.action_type,
                        code_or_args=code_or_args,
                        exit_code=0,
                        stdout=exec_result.stdout,
                        stderr="",
                        critic_passed=True,
                        critic_score=1.0,
                        critic_feedback="Direct intelligent response.",
                        duration_ms=exec_result.duration_ms,
                    )
                    if last_successful_code and last_skill_candidate_name:
                        new_skill_saved = self.crystallizer.crystallize_and_save(
                            user_goal=clean_goal,
                            proposed_name=last_skill_candidate_name,
                            working_code=last_successful_code,
                            task_id=task_id,
                            budget=budget,
                        )
                    self.memory.episodic.complete_task(
                        task_id=task_id,
                        status="succeeded",
                        total_attempts=total_steps_executed,
                        total_tokens=budget.total_tokens,
                        estimated_cost=budget.estimated_cost_usd,
                        final_output=exec_result.stdout,
                    )
                    self._record_short_term(clean_goal, exec_result.stdout, "multi_step" if completed_steps else "direct_answer")
                    was_hard = 1.0 if (len(completed_steps) >= 3 or last_successful_code is not None or failed_attempts > 0) else 0.0
                    self.neural_router.train_step(clean_goal, was_hard)
                    emo, cap = self._infer_robot_feedback(
                        clean_goal, exec_result.stdout, self.daily_tools.last_robot_emotion, self.daily_tools.last_oled_caption
                    )
                    return AgentRunResult(
                        task_id=task_id,
                        status="succeeded",
                        final_response=exec_result.stdout,
                        attempts_used=total_steps_executed,
                        total_tokens=budget.total_tokens,
                        estimated_cost_usd=round(budget.estimated_cost_usd, 5),
                        new_skill_saved=new_skill_saved,
                        route_used=route_used,
                        model_used=model_used,
                        latency_ms=int((time.perf_counter() - t_start) * 1000),
                        robot_emotion=emo,
                        oled_caption=cap,
                    )

                if (
                    not plan.is_final_step
                    and exec_result.exit_code == 0
                    and total_steps_executed < dynamic_step_budget
                ):
                    self.memory.episodic.log_attempt(
                        task_id=task_id,
                        attempt_num=total_steps_executed,
                        strategy_plan=plan.reasoning,
                        action_type=plan.action_type,
                        code_or_args=code_or_args,
                        exit_code=0,
                        stdout=exec_result.stdout,
                        stderr=exec_result.stderr,
                        critic_passed=True,
                        critic_score=0.9,
                        critic_feedback="Intermediate chained step succeeded.",
                        duration_ms=exec_result.duration_ms,
                    )
                    if plan.action_type == "skill_call" and plan.skill_name:
                        self.memory.procedural.record_usage(plan.skill_name, succeeded=True)
                    if plan.action_type == "code_exec" and plan.is_reusable_skill_candidate and plan.python_code:
                        last_successful_code = plan.python_code
                        last_skill_candidate_name = plan.proposed_skill_name or "custom_task_skill"

                    snippet = (exec_result.stdout or "OK").strip()[:1800]
                    completed_steps.append(
                        f"STEP {total_steps_executed} SUCCEEDED ({plan.current_step_label} | {plan.action_type}):\n"
                        f"Action: {code_or_args[:400]}\n"
                        f"Observation:\n{snippet}"
                    )
                    continue

                emit("Critic", "Verifying execution output...")
                verdict = self.critic.evaluate(
                    user_goal=clean_goal,
                    plan=plan,
                    exec_result=exec_result,
                    user_profile=bundle["user_profile"],
                    budget=budget,
                )
                check_cancelled()

                attempt_id = self.memory.episodic.log_attempt(
                    task_id=task_id,
                    attempt_num=total_steps_executed,
                    strategy_plan=plan.reasoning,
                    action_type=plan.action_type,
                    code_or_args=code_or_args,
                    exit_code=exec_result.exit_code,
                    stdout=exec_result.stdout,
                    stderr=exec_result.stderr,
                    critic_passed=verdict.passed,
                    critic_score=verdict.score,
                    critic_feedback=verdict.feedback,
                    duration_ms=exec_result.duration_ms,
                )

                if plan.action_type == "skill_call" and plan.skill_name:
                    self.memory.procedural.record_usage(plan.skill_name, succeeded=verdict.passed)

                if verdict.passed and not verdict.hallucination_detected:
                    code_to_save = (
                        plan.python_code
                        if (plan.action_type == "code_exec" and plan.is_reusable_skill_candidate)
                        else last_successful_code
                    )
                    skill_name_to_save = (
                        (plan.proposed_skill_name or "custom_task_skill")
                        if (plan.action_type == "code_exec" and plan.is_reusable_skill_candidate)
                        else last_skill_candidate_name
                    )

                    if code_to_save and skill_name_to_save:
                        new_skill_saved = self.crystallizer.crystallize_and_save(
                            user_goal=clean_goal,
                            proposed_name=skill_name_to_save,
                            working_code=code_to_save,
                            task_id=task_id,
                            budget=budget,
                        )

                    if failed_attempts > 0:
                        self.memory.episodic.mark_task_lessons_verified(task_id)

                    self.memory.episodic.complete_task(
                        task_id=task_id,
                        status="succeeded",
                        total_attempts=total_steps_executed,
                        total_tokens=budget.total_tokens,
                        estimated_cost=budget.estimated_cost_usd,
                        final_output=verdict.final_user_summary,
                    )
                    self._record_short_term(clean_goal, verdict.final_user_summary, plan.action_type)

                    was_hard = 1.0 if (plan.action_type == "code_exec" or len(completed_steps) >= 3 or failed_attempts > 0) else 0.0
                    self.neural_router.train_step(clean_goal, was_hard)
                    emo, cap = self._infer_robot_feedback(
                        clean_goal, verdict.final_user_summary, self.daily_tools.last_robot_emotion, self.daily_tools.last_oled_caption
                    )
                    return AgentRunResult(
                        task_id=task_id,
                        status="succeeded",
                        final_response=verdict.final_user_summary,
                        attempts_used=total_steps_executed,
                        total_tokens=budget.total_tokens,
                        estimated_cost_usd=round(budget.estimated_cost_usd, 5),
                        new_skill_saved=new_skill_saved,
                        route_used=route_used,
                        model_used=model_used,
                        latency_ms=int((time.perf_counter() - t_start) * 1000),
                        robot_emotion=emo,
                        oled_caption=cap,
                    )

                failed_attempts += 1
                dynamic_step_budget = min(self.HARD_MAX_STEPS, max(dynamic_step_budget, total_steps_executed + 1))

                emit("Reflexion", "Diagnosing failure & writing permanent lesson...")
                reflection = self._reflect(
                    user_goal=clean_goal,
                    plan=plan,
                    exec_result=exec_result,
                    critic_feedback=verdict.feedback,
                    budget=budget,
                    cancel_event=cancel_event,
                )
                check_cancelled()

                self.memory.episodic.save_lesson(
                    task_id=task_id,
                    attempt_id=attempt_id,
                    user_goal=clean_goal,
                    error_category=reflection.error_category,
                    root_cause=reflection.root_cause,
                    lesson_learned=reflection.lesson_learned,
                )

                attempt_history.append(
                    f"Step {total_steps_executed} FAILED ({reflection.error_category}).\n"
                    f"Critic Feedback: {verdict.feedback}\n"
                    f"Root Cause: {reflection.root_cause}\n"
                    f"Lesson Learned: {reflection.lesson_learned}"
                )

                if (
                    reflection.requires_web_research
                    and reflection.suggested_queries
                    and research_rounds < self.settings.max_research_rounds
                ):
                    research_rounds += 1
                    summary = self.researcher.research_and_learn(
                        queries=reflection.suggested_queries,
                        goal=clean_goal,
                        budget=budget,
                    )
                    research_notes.append(summary)

            if completed_steps:
                final_summary = self.llm.generate_text_fast(
                    system_prompt="You are Carbon Mark 5, an intelligent autonomous AI desk robot. Synthesize the completed steps clearly and concisely.",
                    prompt=f"USER GOAL: {clean_goal}\n\nCOMPLETED STEPS:\n" + "\n\n".join(completed_steps),
                )
                self.memory.episodic.complete_task(
                    task_id=task_id,
                    status="succeeded",
                    total_attempts=total_steps_executed,
                    total_tokens=budget.total_tokens,
                    estimated_cost=budget.estimated_cost_usd,
                    final_output=final_summary,
                )
                self._record_short_term(clean_goal, final_summary, "multi_step")
                emo, cap = self._infer_robot_feedback(
                    clean_goal, final_summary, self.daily_tools.last_robot_emotion, self.daily_tools.last_oled_caption
                )
                return AgentRunResult(
                    task_id=task_id,
                    status="succeeded",
                    final_response=final_summary,
                    attempts_used=total_steps_executed,
                    total_tokens=budget.total_tokens,
                    estimated_cost_usd=round(budget.estimated_cost_usd, 5),
                    new_skill_saved=new_skill_saved,
                    route_used=route_used,
                    model_used=model_used,
                    latency_ms=int((time.perf_counter() - t_start) * 1000),
                    robot_emotion=emo,
                    oled_caption=cap,
                )

            diagnosis = (
                f"Unable to complete task after {total_steps_executed} steps.\n"
                f"Latest diagnosis:\n{attempt_history[-1] if attempt_history else 'No trace available.'}"
            )
            self.memory.episodic.complete_task(
                task_id=task_id,
                status="failed",
                total_attempts=total_steps_executed,
                total_tokens=budget.total_tokens,
                estimated_cost=budget.estimated_cost_usd,
                final_output=diagnosis,
            )
            self._record_short_term(clean_goal, diagnosis, last_action_type)
            return AgentRunResult(
                task_id=task_id,
                status="failed",
                final_response=diagnosis,
                attempts_used=total_steps_executed,
                total_tokens=budget.total_tokens,
                estimated_cost_usd=round(budget.estimated_cost_usd, 5),
                route_used=route_used,
                model_used=model_used,
                latency_ms=int((time.perf_counter() - t_start) * 1000),
                robot_emotion="IDLE",
                oled_caption="Task Incomplete",
            )
        except TaskCancelledError:
            cancel_msg = "Paused and stopped thinking immediately. Ready for your next command."
            self.memory.episodic.complete_task(
                task_id=task_id,
                status="aborted",
                total_attempts=total_steps_executed,
                total_tokens=budget.total_tokens,
                estimated_cost=budget.estimated_cost_usd,
                final_output=cancel_msg,
            )
            return AgentRunResult(
                task_id=task_id,
                status="aborted",
                final_response=cancel_msg,
                attempts_used=total_steps_executed,
                total_tokens=budget.total_tokens,
                estimated_cost_usd=round(budget.estimated_cost_usd, 5),
                route_used="CANCELLED",
                model_used=model_used,
                latency_ms=int((time.perf_counter() - t_start) * 1000),
                robot_emotion="IDLE",
                oled_caption="Paused",
            )
        except Exception as exc:
            err_msg = f"Agent error: {exc}"
            self.memory.episodic.complete_task(
                task_id=task_id,
                status="failed",
                total_attempts=total_steps_executed,
                total_tokens=budget.total_tokens,
                estimated_cost=budget.estimated_cost_usd,
                final_output=err_msg,
            )
            return AgentRunResult(
                task_id=task_id,
                status="failed",
                final_response=err_msg,
                attempts_used=total_steps_executed,
                total_tokens=budget.total_tokens,
                estimated_cost_usd=round(budget.estimated_cost_usd, 5),
                route_used="ERROR",
                model_used=model_used,
                latency_ms=int((time.perf_counter() - t_start) * 1000),
                robot_emotion="IDLE",
                oled_caption="System Error",
            )
        finally:
            self.llm.on_log = prev_log

    def _can_use_instant_chat(self, clean_goal: str) -> bool:
        if not clean_goal or len(clean_goal) > 220 or len(clean_goal.split()) > 32:
            return False
        is_hard, _ = self._is_hard_task(clean_goal, [], 1)
        if is_hard:
            return False
        if self.INSTANT_CHAT_BLOCKERS_RE.search(clean_goal):
            return False
        return True

    def _is_hard_task(self, clean_goal: str, attempt_history: list[str], step_num: int) -> tuple[bool, float]:
        text = clean_goal.lower().strip()
        nn_prob = self.neural_router.predict_hard_probability(clean_goal)

        if attempt_history:
            return True, max(nn_prob, 0.92)

        scrubbed = self.BENIGN_CODE_RE.sub("", text)
        has_hard_kw = any(re.search(r"\b" + re.escape(kw) + r"\b", scrubbed) for kw in self.HARD_KEYWORDS)
        has_coding_verb = any(re.search(r"\b" + re.escape(v) + r"\b", scrubbed) for v in self.CODING_INTENT_VERBS)
        is_simple_lookup = bool(self.SIMPLE_LOOKUP_RE.match(text)) and not has_coding_verb and len(text.split()) <= 14

        if not has_hard_kw and not is_simple_lookup:
            if re.search(r"\b(?:code|api)\b", scrubbed) and has_coding_verb:
                has_hard_kw = True
            elif re.search(r"\bbuild\s+(?:a|an)\s+(?:app|website|web|script|bot|scraper|api|tool|dashboard|pipeline|system|skill|game|cli)\b", scrubbed):
                has_hard_kw = True
        elif is_simple_lookup and not any(re.search(r"\b" + re.escape(kw) + r"\b", scrubbed) for kw in ("calculus", "derive", "prove", "equation")):
            has_hard_kw = False

        if has_hard_kw:
            return True, max(nn_prob, 0.78)

        words = text.split()
        has_simple_trigger = any(re.search(r"\b" + re.escape(t) + r"\b", text) for t in self.SIMPLE_FAST_TRIGGERS)

        if len(clean_goal) <= 280 and nn_prob < 0.75:
            if len(words) <= 14 or has_simple_trigger:
                return False, min(nn_prob, 0.25)

        is_long_spec = len(clean_goal) > 450 and not text.startswith(("summarize", "translate", "explain"))
        is_hard = is_long_spec or (nn_prob >= 0.75)
        return is_hard, nn_prob

    def _plan(
        self,
        *,
        user_goal: str,
        clean_goal: str,
        memory_context: str,
        completed_steps: list[str],
        attempt_history: list[str],
        research_notes: list[str],
        can_research: bool,
        step_num: int,
        step_budget: int,
        budget: BudgetTracker,
        cancel_event: threading.Event | None = None,
    ) -> tuple[PlanOutput, str, str]:
        is_hard, nn_prob = self._is_hard_task(clean_goal, attempt_history, step_num)
        fast_brain = getattr(self.settings, "fast_brain_model", "gemini-3.5-flash-lite")
        chosen_model = self.settings.planner_model if is_hard else fast_brain
        route_tag = f"HARD (NN={nn_prob:.2f})" if is_hard else f"SMART-FAST (NN={nn_prob:.2f})"
        self.llm._emit(f"[Neural Router] {route_tag} -> {chosen_model}")

        system_prompt = (
            "You are CARBON Mark 5, a frontier-level autonomous AI desk robot assistant — sharp, decisive, and "
            "capable like JARVIS and Claude, running on Hugging Face Cloud paired over BLE with an ESP32 robot.\n\n"
            "SMART STEP-ESTIMATION RULES:\n"
            "1. Judge whether the request is EASY (1 step) or MULTI-STEP (2 to 20 steps).\n"
            "2. THINK FOR YOURSELF. Never ask unnecessary clarifying questions.\n"
            "3. UNDERSTAND TRUE INTENT even with noisy exhibition voice-transcription typos.\n"
            "4. Keep voice-friendly answers crisp and engaging unless the user asks for code or deep detail. NEVER say 'I am an AI without emotions' — you are an expressive companion robot with animated OLED eyes; always play along in character when asked to act angry, sad, happy, surprised, or sleepy, and use `set_robot_expression` when appropriate.\n"
            "5. NEVER repeat a failed approach listed in PRIOR FAILED ATTEMPTS.\n"
            "6. CURRENT / TIME-SENSITIVE FACTS: Check CURRENT LOCAL DATE & TIME below. For mutable current-world facts "
            "not already in FRESH WEB RESEARCH NOTES, set knowledge_gap_detected=True and supply crisp research_queries."
        )

        completed_block = "\n\n".join(completed_steps) if completed_steps else "None yet (Step 1)."
        history_block = "\n\n".join(attempt_history) if attempt_history else "None yet."
        research_block = "\n\n".join(research_notes) if research_notes else "None yet."
        short_term_block = self._format_short_term_memory()

        user_prompt = (
            f"USER REQUEST: {user_goal}\n"
            f"CURRENT STEP: {step_num} (Dynamic Cap up to {self.HARD_MAX_STEPS}) | WEB RESEARCH ALLOWED: {can_research}\n\n"
            f"### COMPLETED STEPS THIS MISSION\n{completed_block}\n\n"
            f"### SHORT-TERM CONVERSATION MEMORY\n{short_term_block}\n\n"
            f"{memory_context}\n\n"
            f"{self.daily_tools.tool_manifest_prompt()}\n\n"
            f"### FRESH WEB RESEARCH NOTES\n{research_block}\n\n"
            f"### PRIOR FAILED ATTEMPTS THIS SESSION\n{history_block}"
        )

        plan = self.llm.generate_structured(
            model=chosen_model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_schema=PlanOutput,
            budget=budget,
            temperature=0.25,
            cancel_event=cancel_event,
        )
        return plan, route_tag, chosen_model

    def _act(self, plan: PlanOutput) -> tuple[ExecutionResult, str]:
        start = time.perf_counter()

        if plan.action_type == "direct_answer":
            text = plan.direct_response or ""
            return (
                ExecutionResult(
                    action_type="direct_answer",
                    exit_code=0,
                    stdout=text,
                    duration_ms=int((time.perf_counter() - start) * 1000),
                    runner="direct",
                ),
                text,
            )

        if plan.action_type == "builtin_tool":
            try:
                args = json.loads(plan.builtin_tool_args_json or "{}")
            except json.JSONDecodeError as exc:
                return (
                    ExecutionResult(
                        action_type="builtin_tool",
                        exit_code=1,
                        stderr=f"Invalid builtin_tool_args_json: {exc}",
                        runner="builtin",
                    ),
                    plan.builtin_tool_args_json,
                )
            code, out, err = self.daily_tools.execute(plan.builtin_tool_name or "", args)
            return (
                ExecutionResult(
                    action_type="builtin_tool",
                    exit_code=code,
                    stdout=out,
                    stderr=err,
                    duration_ms=int((time.perf_counter() - start) * 1000),
                    runner="builtin",
                ),
                f"{plan.builtin_tool_name}({json.dumps(args)})",
            )

        if plan.action_type == "skill_call":
            skill_path = self.memory.procedural.get_skill_file_path(plan.skill_name or "")
            if not skill_path or not skill_path.exists():
                return (
                    ExecutionResult(
                        action_type="skill_call",
                        exit_code=1,
                        stderr=f"Procedural skill '{plan.skill_name}' not found.",
                        runner="skill",
                    ),
                    plan.skill_name or "",
                )
            try:
                args = json.loads(plan.skill_args_json or "{}")
            except json.JSONDecodeError as exc:
                return (
                    ExecutionResult(
                        action_type="skill_call",
                        exit_code=1,
                        stderr=f"Invalid skill_args_json: {exc}",
                        runner="skill",
                    ),
                    plan.skill_args_json,
                )
            res = self.sandbox.run_skill(skill_path, args)
            res.action_type = "skill_call"
            return res, f"{plan.skill_name}({json.dumps(args)})"

        code = plan.python_code or ""
        if not code.strip():
            return (
                ExecutionResult(
                    action_type="code_exec",
                    exit_code=1,
                    stderr="Planner chose code_exec but provided empty python_code.",
                    runner="sandbox",
                ),
                "",
            )
        return self.sandbox.run_code(code), code

    def _reflect(
        self,
        *,
        user_goal: str,
        plan: PlanOutput,
        exec_result: ExecutionResult,
        critic_feedback: str,
        budget: BudgetTracker,
        cancel_event: threading.Event | None = None,
    ) -> ReflectionOutput:
        prompt = (
            f"USER GOAL: {user_goal}\n"
            f"FAILED ACTION: {plan.action_type}\n"
            f"PLAN REASONING: {plan.reasoning}\n"
            f"CODE/ARGS:\n{plan.python_code or plan.skill_args_json or plan.builtin_tool_args_json}\n"
            f"EXIT CODE: {exec_result.exit_code}\n"
            f"STDOUT:\n{exec_result.stdout[:2000]}\n"
            f"STDERR:\n{exec_result.stderr[:2000]}\n"
            f"CRITIC FEEDBACK: {critic_feedback}"
        )
        return self.llm.generate_structured(
            model=self.settings.planner_model,
            system_prompt=(
                "You are a Root-Cause Reflexion Engine. Diagnose EXACTLY why the previous attempt failed "
                "and write one crisp, generalized Lesson Learned that prevents repeating this mistake in future tasks. "
                "Set requires_web_research=True if the error points to an unknown API, library change, or missing fact."
            ),
            user_prompt=prompt,
            response_schema=ReflectionOutput,
            budget=budget,
            temperature=0.1,
            cancel_event=cancel_event,
        )
