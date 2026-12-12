from __future__ import annotations

import json
from config.settings import Settings
from core.llm_client import GeminiClient
from core.state import BudgetTracker, SkillDraft
from memory.procedural_store import ProceduralStore
from sandbox.executor import SandboxExecutor


class SkillCrystallizer:
    def __init__(
        self,
        settings: Settings,
        llm: GeminiClient,
        procedural: ProceduralStore,
        sandbox: SandboxExecutor,
    ) -> None:
        self.settings = settings
        self.llm = llm
        self.procedural = procedural
        self.sandbox = sandbox

    def crystallize_and_save(
        self,
        *,
        user_goal: str,
        proposed_name: str,
        working_code: str,
        task_id: str,
        budget: BudgetTracker,
    ) -> str | None:
        draft = self.llm.generate_structured(
            model=self.settings.planner_model,
            system_prompt=(
                "Refactor the working Python script into a clean, reusable Python skill module. "
                "RULES:\n"
                "1. Define `def run(**kwargs) -> dict:` as the single entry point.\n"
                "2. Use only standard library imports (or imports already used in the script).\n"
                "3. Do NOT hardcode single-use inputs; accept them as keyword arguments with sensible defaults.\n"
                "4. Provide valid JSON Schema strings for input_schema_json and output_schema_json, "
                "and safe smoke_test_args_json that runs fast and returns a dict."
            ),
            user_prompt=(
                f"ORIGINAL GOAL: {user_goal}\n"
                f"PROPOSED NAME: {proposed_name}\n\n"
                f"WORKING CODE:\n```python\n{working_code}\n```"
            ),
            response_schema=SkillDraft,
            budget=budget,
            temperature=0.1,
        )

        safe_name = self.procedural.sanitize_name(draft.name or proposed_name)
        tmp_skill_path = self.settings.workspace_dir / f"_verify_{safe_name}.py"
        tmp_skill_path.write_text(draft.python_code, encoding="utf-8")

        try:
            smoke_args = json.loads(draft.smoke_test_args_json or "{}")
            test_res = self.sandbox.run_skill(tmp_skill_path, smoke_args)
            if test_res.exit_code != 0 or "SKILL_OUTPUT_JSON:" not in test_res.stdout:
                return None

            input_schema = json.loads(draft.input_schema_json or "{}")
            output_schema = json.loads(draft.output_schema_json or "{}")
            rec = self.procedural.register_skill(
                name=safe_name,
                description=draft.description,
                python_code=draft.python_code,
                input_schema=input_schema,
                output_schema=output_schema,
                dependencies=draft.dependencies,
                task_id=task_id,
            )
            return str(rec["name"])
        except Exception:
            return None
        finally:
            tmp_skill_path.unlink(missing_ok=True)
