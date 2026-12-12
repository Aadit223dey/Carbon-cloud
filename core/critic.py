from __future__ import annotations

from typing import Any

from config.settings import Settings
from core.llm_client import GeminiClient
from core.state import BudgetTracker, CriticVerdict, ExecutionResult, PlanOutput


class CriticEvaluator:
    def __init__(self, settings: Settings, llm: GeminiClient) -> None:
        self.settings = settings
        self.llm = llm

    def evaluate(
        self,
        *,
        user_goal: str,
        plan: PlanOutput,
        exec_result: ExecutionResult,
        user_profile: dict[str, Any],
        budget: BudgetTracker,
    ) -> CriticVerdict:
        prompt = f"""USER GOAL:
{user_goal}

USER STYLE PREFERENCE:
{user_profile.get("communication_style", "concise and clear")}

AGENT PLAN & ACTION TYPE:
Action: {plan.action_type}
Reasoning: {plan.reasoning}

RAW EXECUTION OUTPUT:
Runner: {exec_result.runner}
Exit Code: {exec_result.exit_code}
STDOUT:
{exec_result.stdout[:4000]}
STDERR:
{exec_result.stderr[:2500]}
"""
        return self.llm.generate_structured(
            model=self.settings.critic_model,
            system_prompt=(
                "You are a strict, independent AI Critic. Grade ONLY on verified evidence in STDOUT/STDERR. "
                "Fail the attempt (passed=False) if exit_code != 0, if the output is empty/incomplete, "
                "if errors were silently swallowed, or if results appear fabricated."
            ),
            user_prompt=prompt,
            response_schema=CriticVerdict,
            budget=budget,
            temperature=0.0,
        )
