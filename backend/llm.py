"""Client LLM OpenAI-compatible : Ollama en dev, vLLM en prod, même code."""

import re

from openai import OpenAI

from backend import prompts
from backend.config import settings

_client: OpenAI | None = None

CODE_FENCE_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL)


def get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
            timeout=settings.llm_timeout,
        )
    return _client


def _chat(messages: list[dict], temperature: float) -> str:
    response = get_client().chat.completions.create(
        model=settings.llm_model,
        messages=messages,
        temperature=temperature,
    )
    return response.choices[0].message.content or ""


def extract_code(text: str) -> str:
    """Extrait le code du bloc ```python ; tolère une réponse sans fence."""
    match = CODE_FENCE_RE.search(text)
    if match:
        return match.group(1).strip()
    return text.strip()


def generate_code(question: str, schema_text: str) -> tuple[str, list[dict]]:
    """Premier appel : question -> code pandas. Retourne (code, messages)."""
    messages = [
        {"role": "system", "content": prompts.CODEGEN_SYSTEM.format(schema=schema_text)},
    ]
    for shot_question, shot_code in prompts.FEW_SHOTS:
        messages.append({"role": "user", "content": prompts.CODEGEN_USER.format(question=shot_question)})
        messages.append({"role": "assistant", "content": shot_code})
    messages.append({"role": "user", "content": prompts.CODEGEN_USER.format(question=question)})
    raw = _chat(messages, settings.codegen_temperature)
    messages.append({"role": "assistant", "content": raw})
    return extract_code(raw), messages


def repair_code(messages: list[dict], error: str) -> tuple[str, list[dict]]:
    """Auto-réparation : on renvoie l'erreur d'exécution au modèle."""
    messages = messages + [
        {"role": "user", "content": prompts.REPAIR_USER.format(error=error)},
    ]
    raw = _chat(messages, settings.codegen_temperature)
    messages.append({"role": "assistant", "content": raw})
    return extract_code(raw), messages


def narrate(question: str, result_repr: str) -> str:
    """Second appel : le LLM rédige la réponse à partir du résultat calculé."""
    messages = [
        {"role": "system", "content": prompts.NARRATION_SYSTEM},
        {
            "role": "user",
            "content": prompts.NARRATION_USER.format(
                question=question, result=result_repr[:4000]
            ),
        },
    ]
    return _chat(messages, settings.narration_temperature).strip()
