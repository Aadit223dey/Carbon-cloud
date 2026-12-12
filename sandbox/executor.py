from __future__ import annotations

import ast
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from config.settings import Settings
from core.state import ExecutionResult


class ASTSafetyValidator:
    BLOCKED_MODULES = {"subprocess", "ctypes", "multiprocessing", "pty", "resource", "winreg", "shutil", "socket"}
    BLOCKED_CALLS = {"eval", "exec", "compile", "__import__", "system", "popen", "remove", "unlink", "rmdir"}

    @classmethod
    def validate(cls, code: str) -> tuple[bool, str]:
        try:
            tree = ast.parse(code)
        except SyntaxError as exc:
            return False, f"SyntaxError: {exc}"

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    if root in cls.BLOCKED_MODULES:
                        return False, f"Blocked unsafe import: '{root}'"
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".")[0]
                if root in cls.BLOCKED_MODULES:
                    return False, f"Blocked unsafe import from: '{root}'"
            elif isinstance(node, ast.Call):
                func_name = ""
                if isinstance(node.func, ast.Name):
                    func_name = node.func.id
                elif isinstance(node.func, ast.Attribute):
                    func_name = node.func.attr
                if func_name in cls.BLOCKED_CALLS:
                    return False, f"Blocked unsafe call: '{func_name}()'"
        return True, ""


class SandboxExecutor:
    """Cloud-safe AST-validated subprocess executor for Hugging Face Spaces."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._docker_client = None

    def run_code(self, code: str) -> ExecutionResult:
        return self._run_in_subprocess(code)

    def run_skill(self, skill_path: Path, args: dict[str, Any]) -> ExecutionResult:
        skill_source = skill_path.read_text(encoding="utf-8")
        args_literal = json.dumps(args)
        harness = f"""{skill_source}

if __name__ == "__main__":
    import json as _json
    _args = _json.loads({args_literal!r})
    _out = run(**_args)
    print("SKILL_OUTPUT_JSON:" + _json.dumps(_out, default=str))
"""
        return self.run_code(harness)

    def _run_in_subprocess(self, code: str) -> ExecutionResult:
        start = time.perf_counter()
        safe, reason = ASTSafetyValidator.validate(code)
        if not safe:
            return ExecutionResult(
                action_type="code_exec",
                exit_code=1,
                stdout="",
                stderr=f"Sandbox AST Guard Rejected Code: {reason}",
                duration_ms=int((time.perf_counter() - start) * 1000),
                runner="subprocess_restricted",
            )

        self.settings.workspace_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".py",
            dir=self.settings.workspace_dir,
            delete=False,
            encoding="utf-8",
        ) as tmp:
            tmp.write(code)
            tmp_path = Path(tmp.name)

        try:
            proc = subprocess.run(
                [sys.executable, str(tmp_path)],
                cwd=str(self.settings.workspace_dir),
                capture_output=True,
                text=True,
                timeout=self.settings.sandbox_timeout_sec,
            )
            return ExecutionResult(
                action_type="code_exec",
                exit_code=proc.returncode,
                stdout=proc.stdout,
                stderr=proc.stderr,
                duration_ms=int((time.perf_counter() - start) * 1000),
                runner="subprocess_restricted",
            )
        except subprocess.TimeoutExpired:
            return ExecutionResult(
                action_type="code_exec",
                exit_code=124,
                stdout="",
                stderr=f"Execution timed out after {self.settings.sandbox_timeout_sec}s.",
                duration_ms=int((time.perf_counter() - start) * 1000),
                runner="subprocess_restricted",
            )
        finally:
            tmp_path.unlink(missing_ok=True)
