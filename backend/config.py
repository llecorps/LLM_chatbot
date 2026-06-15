"""Configuration centralisée — surchargeable par variables d'environnement ou .env."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=PROJECT_ROOT / ".env", env_prefix="APD_")

    # Serveur LLM OpenAI-compatible : Ollama en local, vLLM en production.
    # vLLM :  APD_LLM_BASE_URL=http://<host>:8000/v1  APD_LLM_MODEL=mistralai/Mistral-7B-Instruct-v0.3
    # qwen2.5-coder:7b choisi sur benchmark : 6/6 au golden set contre 4/6
    # pour mistral:7b (voir scripts/eval_codegen.py et README).
    llm_base_url: str = "http://localhost:11434/v1"
    llm_model: str = "qwen2.5-coder:7b"
    llm_api_key: str = "ollama"  # ignorée par Ollama, requise par le client
    llm_timeout: float = 120.0
    codegen_temperature: float = 0.1
    narration_temperature: float = 0.3

    data_path: Path = PROJECT_ROOT / "data" / "apd_clean_lle.csv"
    cache_dir: Path = PROJECT_ROOT / ".cache"

    sandbox_timeout: float = 30.0  # secondes avant kill du subprocess
    max_attempts: int = 2  # 1 génération + 1 auto-réparation sur erreur

    api_host: str = "127.0.0.1"
    api_port: int = 8000


settings = Settings()
