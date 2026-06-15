"""API FastAPI : POST /ask orchestre LLM -> sandbox -> narration."""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from backend import pipeline
from backend.config import settings
from backend.data import Dataset, load_dataset

state: dict[str, Dataset] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["dataset"] = load_dataset()
    yield
    state.clear()


app = FastAPI(
    title="APD Analytics Chatbot",
    description="Questions analytiques en langage naturel sur l'aide publique au développement française.",
    lifespan=lifespan,
)


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)


@app.get("/health")
def health():
    dataset = state["dataset"]
    return {
        "status": "ok",
        "model": settings.llm_model,
        "llm_base_url": settings.llm_base_url,
        "rows": len(dataset.df),
        "years": [int(dataset.df["Annee de declaration"].min()),
                  int(dataset.df["Annee de declaration"].max())],
    }


@app.post("/ask")
async def ask(request: AskRequest) -> pipeline.AskResponse:
    # pipeline.ask est bloquant (LLM + subprocess) -> threadpool pour ne pas
    # geler l'event loop si plusieurs questions arrivent en parallèle.
    return await run_in_threadpool(pipeline.ask, request.question, state["dataset"])
