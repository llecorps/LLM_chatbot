"""Orchestration LLM -> code -> sandbox -> LLM (narration), avec auto-réparation."""

import time
from dataclasses import dataclass, field

from backend import llm, sandbox
from backend.config import settings
from backend.data import Dataset


@dataclass
class AskResponse:
    question: str
    ok: bool
    answer: str = ""
    code: str = ""
    result_repr: str = ""
    result_table: list[dict] | None = None
    fig_json: str | None = None
    error: str = ""
    attempts: int = 0
    timings: dict[str, float] = field(default_factory=dict)


def ask(question: str, dataset: Dataset) -> AskResponse:
    timings: dict[str, float] = {}

    t0 = time.perf_counter()
    code, messages = llm.generate_code(question, dataset.schema_text)
    timings["codegen_s"] = round(time.perf_counter() - t0, 2)

    exec_result = None
    attempts = 0
    for attempt in range(1, settings.max_attempts + 1):
        attempts = attempt
        t0 = time.perf_counter()
        exec_result = sandbox.run(code, dataset.feather_path, timeout=settings.sandbox_timeout)
        timings[f"sandbox_{attempt}_s"] = round(time.perf_counter() - t0, 2)
        if exec_result.ok:
            break
        if attempt < settings.max_attempts:
            t0 = time.perf_counter()
            code, messages = llm.repair_code(messages, exec_result.error)
            timings[f"repair_{attempt}_s"] = round(time.perf_counter() - t0, 2)

    if exec_result is None or not exec_result.ok:
        return AskResponse(
            question=question,
            ok=False,
            code=code,
            error=exec_result.error if exec_result else "exécution impossible",
            attempts=attempts,
            timings=timings,
        )

    t0 = time.perf_counter()
    answer = llm.narrate(question, exec_result.result_repr)
    timings["narration_s"] = round(time.perf_counter() - t0, 2)

    return AskResponse(
        question=question,
        ok=True,
        answer=answer,
        code=code,
        result_repr=exec_result.result_repr,
        result_table=exec_result.result_table,
        fig_json=exec_result.fig_json,
        attempts=attempts,
        timings=timings,
    )
