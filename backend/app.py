"""FastAPI application serving the TTS Lambda Benchmark UI and synthesis API."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.models_catalog import get_catalog_dicts
from backend.runners import REGISTRY

DOCS_DIR = Path(__file__).resolve().parent.parent / "docs"

app = FastAPI(title="TTS Lambda Benchmark", version="0.1.0")
app.mount("/data", StaticFiles(directory=str(DOCS_DIR / "data")), name="data")
app.mount("/audio", StaticFiles(directory=str(DOCS_DIR / "audio")), name="audio")


class SynthesizeRequest(BaseModel):
    model_id: str
    text: str = Field(min_length=1, max_length=2000)
    voice: str | None = None


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    html_path = DOCS_DIR / "index.html"
    return HTMLResponse(content=html_path.read_text(encoding="utf-8"))


@app.get("/api/models")
def list_models() -> dict:
    catalog = get_catalog_dicts()
    for item in catalog:
        item["loaded"] = REGISTRY.is_loaded(item["id"])
    return {"models": catalog}


@app.post("/api/synthesize")
def synthesize(req: SynthesizeRequest) -> dict:
    try:
        result = REGISTRY.synthesize(req.model_id, req.text, req.voice)
        return result.to_dict()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}") from exc
