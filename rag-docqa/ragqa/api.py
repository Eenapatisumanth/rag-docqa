"""FastAPI service.

Run: uvicorn ragqa.api:app --reload
"""
from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from .pipeline import RAGPipeline

app = FastAPI(title="RAG Document Q&A", version="1.0.0")
pipeline = RAGPipeline()

_sample_dir = Path(__file__).resolve().parent.parent / "data" / "sample_docs"
if os.getenv("LOAD_SAMPLE_DOCS", "1") == "1" and _sample_dir.exists():
    pipeline.ingest_directory(str(_sample_dir))


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=500)


class IngestText(BaseModel):
    text: str = Field(min_length=1)
    source: str = "pasted-text"


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "chunks": len(pipeline.retriever.chunks)}


@app.post("/ingest/text")
def ingest_text(body: IngestText) -> dict:
    return {"chunks_added": pipeline.ingest_text(body.text, body.source)}


@app.post("/ingest/file")
async def ingest_file(file: UploadFile = File(...)) -> dict:
    name = file.filename or "upload"
    if not name.lower().endswith((".txt", ".md")):
        raise HTTPException(400, "Only .txt and .md uploads are supported by this endpoint")
    text = (await file.read()).decode("utf-8", errors="ignore")
    return {"chunks_added": pipeline.ingest_text(text, name)}


@app.post("/ask")
def ask(body: Question) -> dict:
    if not pipeline.retriever.chunks:
        raise HTTPException(409, "No documents ingested yet")
    result = pipeline.ask(body.question)
    return {"question": result.question, "answer": result.answer, "sources": result.sources}


@app.get("/", response_class=HTMLResponse)
def ui() -> str:
    return """<!doctype html><html><head><title>RAG Q&A</title>
<style>body{font-family:system-ui;max-width:760px;margin:40px auto;padding:0 16px}
input{width:75%;padding:8px}button{padding:8px 14px}.src{font-size:13px;color:#555;border-left:3px solid #ccc;padding-left:8px;margin:8px 0}</style>
</head><body><h2>Ask your documents</h2>
<input id=q placeholder="What is retrieval-augmented generation?"><button onclick=go()>Ask</button>
<p id=a></p><div id=s></div>
<script>async function go(){const r=await fetch('/ask',{method:'POST',headers:{'Content-Type':'application/json'},
body:JSON.stringify({question:q.value})});const d=await r.json();a.textContent=d.answer||d.detail;
s.innerHTML=(d.sources||[]).map((x,i)=>`<div class=src><b>[${i+1}] ${x.source}</b> ${x.text}</div>`).join('')}</script>
</body></html>"""
