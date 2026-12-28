"""Application settings, read from environment variables or backend/.env.

Interview point: configuration lives outside the code (12-factor app). The same
Docker image runs locally and on Azure; only the environment variables change.
"""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Which LLM to try first: groq | openai | azure. The others become fallbacks.
    llm_provider: str = "groq"

    groq_api_key: str = ""
    groq_model: str = "openai/gpt-oss-120b"

    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"

    azure_openai_endpoint: str = ""
    azure_openai_api_key: str = ""
    azure_openai_deployment: str = ""
    azure_openai_api_version: str = "2024-10-21"

    # US dollars per million tokens, used for the cost estimate. Update when the model changes.
    llm_price_input: float = 0.15
    llm_price_output: float = 0.60

    # Local, free embedding + reranking models (ONNX, no GPU needed).
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    enable_reranker: bool = True

    data_dir: Path = Path("data")
    model_cache_dir: Path = Path("models")

    # Private key for the Job Copilot (your pipeline, call log and phone numbers).
    # Empty = the Copilot is switched off, so a public deploy never exposes personal data.
    copilot_key: str = ""
    # Gmail for the inbox reader agent (read-only). Use a Google App Password, not your password.
    gmail_address: str = ""
    gmail_app_password: str = ""
    # Daily autopilot: run the morning agents at this India time (HH:MM), empty = off.
    daily_run_at: str = ""
    # Telegram bot for the daily digest on your phone (from @BotFather), and your chat id.
    telegram_bot_token: str = ""
    telegram_chat_id: str = ""
    # Public address of the site, used for links in the digest.
    public_url: str = ""

    # Multimodal RAG Lab. The vision model reads charts, diagrams and scanned pages (Groq, free tier).
    mm_vision_model: str = "qwen/qwen3.8-27b"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-flash-latest"
    # Big local models (CLIP, nomic, bge-reranker) need ~0.5-1 GB RAM each: off on the 2 GB server.
    mm_allow_heavy: bool = False

    # Comma-separated list of browser origins allowed to call the API directly.
    cors_origins: str = "http://localhost:3000"


@lru_cache
def get_settings() -> Settings:
    return Settings()
