from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field


class PlanOutput(BaseModel):
    reasoning: str = Field(description="Step-by-step tactical reasoning referencing memory, prior steps, and lessons.")
    needs_multi_step: bool = Field(
        default=False,
        description=(
            "Set False if this request is simple/easy and finishes in 1 single step (chat, web lookup, "
            "remember fact, task list, or robot expression). "
            "Set True ONLY when the task genuinely requires chaining 2 or more separate sequential tool actions."
        ),
    )
    estimated_steps: int = Field(
        default=1,
        ge=1,
        le=20,
        description="Smart estimate of total steps needed: 1 for easy tasks, 2-5 for moderate workflows, 6-20 for huge projects.",
    )
    mission_plan: list[str] = Field(default_factory=list)
    current_step_label: str = Field(default="Executing primary action")
    confidence: float = Field(default=0.85, ge=0.0, le=1.0)
    knowledge_gap_detected: bool = Field(default=False)
    research_queries: list[str] = Field(default_factory=list)
    action_type: Literal["code_exec", "skill_call", "builtin_tool", "direct_answer"]
    skill_name: Optional[str] = Field(default=None)
    skill_args_json: str = Field(default="{}")
    builtin_tool_name: Optional[str] = Field(default=None)
    builtin_tool_args_json: str = Field(default="{}")
    python_code: Optional[str] = Field(default=None)
    direct_response: Optional[str] = Field(default=None)
    is_final_step: bool = Field(default=True)
    is_reusable_skill_candidate: bool = Field(default=False)
    proposed_skill_name: Optional[str] = Field(default=None)


class ExecutionResult(BaseModel):
    action_type: str
    exit_code: int
    stdout: str = ""
    stderr: str = ""
    duration_ms: int = 0
    runner: str = "direct"


class CriticVerdict(BaseModel):
    passed: bool
    score: float = Field(ge=0.0, le=1.0)
    hallucination_detected: bool = Field(default=False)
    feedback: str
    final_user_summary: str


class ReflectionOutput(BaseModel):
    error_category: Literal[
        "api_change", "import_error", "logic_bug", "syntax_error",
        "missing_knowledge", "tool_misuse", "sandbox_limit", "other",
    ]
    root_cause: str
    lesson_learned: str
    requires_web_research: bool = Field(default=False)
    suggested_queries: list[str] = Field(default_factory=list)


class AtomicFact(BaseModel):
    fact: str
    topic: str
    confidence: float = Field(ge=0.0, le=1.0)
    tags: list[str] = Field(default_factory=list)
    ttl_days: int = Field(default=60)


class DistilledKnowledge(BaseModel):
    verified_facts: list[AtomicFact] = Field(default_factory=list)
    summary: str


class SkillDraft(BaseModel):
    name: str
    description: str
    input_schema_json: str
    output_schema_json: str
    dependencies: list[str] = Field(default_factory=list)
    python_code: str
    smoke_test_args_json: str = Field(default="{}")


class BudgetTracker(BaseModel):
    max_tokens: int
    max_cost_usd: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    estimated_cost_usd: float = 0.0

    MODEL_RATES: dict[str, tuple[float, float]] = Field(
        default={
            "gemini-4-hydrogen": (1.50, 7.50),
            "gemini-3.8-flash": (0.50, 3.00),
            "gemini-3.5-flash-lite": (0.30, 2.50),
            "gemini-embedding-001": (0.15, 0.0),
        },
        exclude=True,
    )

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def record(self, model: str, prompt_tok: int, completion_tok: int) -> None:
        self.prompt_tokens += prompt_tok
        self.completion_tokens += completion_tok
        in_rate, out_rate = self.MODEL_RATES.get(model, (1.50, 7.50))
        self.estimated_cost_usd += (prompt_tok / 1_000_000) * in_rate
        self.estimated_cost_usd += (completion_tok / 1_000_000) * out_rate

    def is_exceeded(self) -> tuple[bool, str]:
        if self.total_tokens >= self.max_tokens:
            return True, f"Token cap reached ({self.total_tokens}/{self.max_tokens})."
        if self.estimated_cost_usd >= self.max_cost_usd:
            return True, f"Cost cap reached (${self.estimated_cost_usd:.4f}/${self.max_cost_usd:.2f})."
        return False, ""


class AgentRunResult(BaseModel):
    task_id: str
    status: Literal["succeeded", "failed", "aborted"]
    final_response: str
    attempts_used: int
    total_tokens: int
    estimated_cost_usd: float
    new_skill_saved: Optional[str] = None
    route_used: str = "SMART-FAST"
    model_used: str = ""
    latency_ms: int = 0
    robot_emotion: Literal["SPEAK", "HAPPY", "THINK", "IDLE", "SURPRISED", "ANGRY", "SAD", "SLEEPY"] = "SPEAK"
    oled_caption: str = ""
