"""FastAPI entrypoint for deploying MindLatticeAI as a Vercel Python Function."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

_SRC = Path(__file__).resolve().parent / "src"
if _SRC.is_dir():
    sys.path.insert(0, str(_SRC))

from fastapi import FastAPI
from pydantic import BaseModel, Field

from mindlatticeai import Agent

app = FastAPI(
    title="MindLatticeAI",
    description="Adaptive AI orchestration API with execution-history learning, "
    "cognitive DAGs, and evolvable prompt genomes.",
    version="0.1.0",
)


class RunRequest(BaseModel):
    prompt: str = Field(min_length=1)


_agent = Agent()


@app.get("/")
def home() -> dict[str, str]:
    return {
        "name": "MindLatticeAI",
        "message": "POST /api/run with {\"prompt\": \"...\"} to execute the cognitive loop.",
        "docs": "/docs",
    }


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/run")
async def run(request: RunRequest) -> dict[str, Any]:
    response = await _agent.arun(request.prompt)
    return {
        "text": response.text,
        "request_id": response.request_id,
        "trace_id": response.trace_id,
        "strategy_id": response.strategy_id,
        "prompt_genome_id": response.prompt_genome_id,
        "metrics": response.metrics.model_dump(),
        "evaluation": response.evaluation.model_dump() if response.evaluation else None,
    }
