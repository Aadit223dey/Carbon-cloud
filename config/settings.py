from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any, Literal
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # API Keys (loaded from Hugging Face Space Secrets or local .env)
    gemini_api_key: str = Field(default="", alias="GEMINI_API_KEY")
    nvidia_api_key: str = Field(default="", alias="NVIDIA_API_KEY")
    groq_api_key: str = Field(default="", alias="GROQ_API_KEY")
    tavily_api_key: str = Field(default="", alias="TAVILY_API_KEY")

    # Provider Routing & Verified Working Mark 5 Models (Kimi & GLM hard-blocked)
    planner_provider: Literal["hybrid", "nvidia", "gemini"] = Field(
        default="hybrid", alias="PLANNER_PROVIDER"
    )
    nvidia_base_url: str = Field(
        default="https://integrate.api.nvidia.com/v1", alias="NVIDIA_BASE_URL"
    )
    nvidia_planner_model: str = Field(
        default="nvidia/nemotron-3.5-super-vl-120b-a12b", alias="NVIDIA_PLANNER_MODEL"
    )
    planner_model: str = Field(default="gemini-4-hydrogen", alias="PLANNER_MODEL")
    fast_brain_model: str = Field(default="gemini-3.5-flash-lite", alias="FAST_BRAIN_MODEL")
    critic_model: str = Field(default="gemini-3.5-flash-lite", alias="CRITIC_MODEL")
    embedding_model: str = Field(default="gemini-embedding-001", alias="EMBEDDING_MODEL")
    embedding_dims: int = 768

    # Cloud Speech-to-Text (Groq Large v3 primary for exhibition accuracy -> Turbo -> Gemini 3.5 Transcribe)
    groq_base_url: str = Field(default="https://api.groq.com/openai/v1", alias="GROQ_BASE_URL")
    groq_stt_model: str = Field(default="whisper-large-v3", alias="GROQ_STT_MODEL")
    groq_stt_fallback_model: str = Field(default="whisper-large-v3-turbo", alias="GROQ_STT_FALLBACK_MODEL")
    gemini_stt_model: str = Field(default="gemini-3.5-transcribe", alias="GEMINI_STT_MODEL")

    # Cloud Neural Text-to-Speech (Matches Carbon Desktop Mark 5 edge-tts engine)
    carbon_voice: str = Field(default="en-GB-RyanNeural", alias="CARBON_VOICE")
    carbon_voice_rate: str = Field(default="+4%", alias="CARBON_VOICE_RATE")
    carbon_voice_pitch: str = Field(default="-2Hz", alias="CARBON_VOICE_PITCH")

    # Verified Working Fallback Pools ONLY
    nvidia_fast_models: str = Field(
        default="nvidia/nemotron-3.5-lightning-30b-a3b,nvidia/nemotron-3.5-bolt-e4b",
        alias="NVIDIA_FAST_MODELS",
    )
    gemini_fast_models: str = Field(
        default="gemini-3.5-flash-lite,gemini-3.8-flash,gemini-3.1-flash-lite,gemma-4-26b-a4b-it",
        alias="GEMINI_FAST_MODELS",
    )

    # Short-Term Memory & Cloud Guardrails
    short_term_memory_turns: int = Field(default=10, alias="SHORT_TERM_MEMORY_TURNS")
    request_timeout_sec: int = Field(default=28, alias="REQUEST_TIMEOUT_SEC")
    max_attempts_per_task: int = Field(default=4, alias="MAX_ATTEMPTS_PER_TASK")
    max_research_rounds: int = Field(default=3, alias="MAX_RESEARCH_ROUNDS")
    max_tokens_per_task: int = Field(default=120000, alias="MAX_TOKENS_PER_TASK")
    max_cost_usd_per_task: float = Field(default=0.35, alias="MAX_COST_USD_PER_TASK")
    sandbox_timeout_sec: int = Field(default=20, alias="SANDBOX_TIMEOUT_SEC")
    use_docker_sandbox: bool = Field(default=False, alias="USE_DOCKER_SANDBOX")
    docker_network_enabled: bool = Field(default=False, alias="DOCKER_NETWORK_ENABLED")

    # Writable runtime directory (HF Spaces mounts /tmp as writable)
    carbon_data_dir: str = Field(default="", alias="CARBON_DATA_DIR")

    base_dir: Path = Path(__file__).resolve().parent.parent

    @property
    def seed_data_dir(self) -> Path:
        return self.base_dir / "data"

    @property
    def data_dir(self) -> Path:
        if self.carbon_data_dir.strip():
            return Path(self.carbon_data_dir.strip())
        env_dir = os.getenv("CARBON_DATA_DIR", "").strip()
        if env_dir:
            return Path(env_dir)
        return self.base_dir / "data"

    @property
    def chroma_dir(self) -> Path:
        return self.data_dir / "chroma_db"

    @property
    def sqlite_path(self) -> Path:
        return self.data_dir / "episodic.db"

    @property
    def workspace_dir(self) -> Path:
        return self.data_dir / "workspace"

    @property
    def user_profile_path(self) -> Path:
        return self.data_dir / "user_profile.json"

    @property
    def neural_router_path(self) -> Path:
        return self.data_dir / "neural_router_v3.npz"

    @property
    def skills_dir(self) -> Path:
        return self.data_dir / "skills"

    @property
    def generated_skills_dir(self) -> Path:
        return self.skills_dir / "generated"

    @property
    def skills_registry_path(self) -> Path:
        return self.skills_dir / "registry.json"

    def ensure_directories(self) -> None:
        for directory in [
            self.data_dir,
            self.chroma_dir,
            self.workspace_dir,
            self.skills_dir,
            self.generated_skills_dir,
        ]:
            directory.mkdir(parents=True, exist_ok=True)

        init_file = self.generated_skills_dir / "__init__.py"
        if not init_file.exists():
            init_file.write_text("", encoding="utf-8")

        seed_weights = self.seed_data_dir / "neural_router_v3.npz"
        if not self.neural_router_path.exists() and seed_weights.exists():
            try:
                shutil.copy2(seed_weights, self.neural_router_path)
            except Exception:
                pass

        seed_profile = self.seed_data_dir / "user_profile.json"
        if not self.user_profile_path.exists():
            if seed_profile.exists():
                try:
                    shutil.copy2(seed_profile, self.user_profile_path)
                except Exception:
                    pass
            if not self.user_profile_path.exists():
                default_profile = {
                    "preferred_name": "Visitor",
                    "assistant_name": "Carbon",
                    "communication_style": "sharp, concise, friendly, intelligent like Jarvis",
                    "timezone": "Asia/Kolkata",
                    "recurring_interests": [],
                    "standing_instructions": [
                        "You are Carbon Mark 5, a proactive, intelligent AI desk robot assistant.",
                        "Keep spoken replies clear, engaging, and concise unless deep detail is requested.",
                    ],
                }
                self.user_profile_path.write_text(json.dumps(default_profile, indent=2), encoding="utf-8")

        if not self.skills_registry_path.exists():
            self.skills_registry_path.write_text(
                json.dumps({"version": "1.0", "skills": {}}, indent=2),
                encoding="utf-8",
            )

    def load_user_profile(self) -> dict[str, Any]:
        self.ensure_directories()
        return json.loads(self.user_profile_path.read_text(encoding="utf-8"))

    def save_user_profile(self, profile: dict[str, Any]) -> None:
        self.user_profile_path.write_text(json.dumps(profile, indent=2), encoding="utf-8")
