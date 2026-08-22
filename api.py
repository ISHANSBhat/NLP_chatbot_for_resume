import os
import tempfile
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from hybrid_extractor import HybridExtractor
from matcher import MatchingEngine
from resume_parser import parse_resume
from rag_recruiter import RAGRecruiter
from ollama_client import OllamaClient

USE_GLINER = os.getenv("USE_GLINER", "true").lower() == "true"

app = FastAPI(
    title="Recruiter AI",
    description="An AI-powered tool for extracting skills and matching candidates to job descriptions.",
    version="1.0.0",
)

extractor = HybridExtractor(use_gliner=USE_GLINER)
engine = MatchingEngine(use_gliner=USE_GLINER, extractor=extractor)

# RAG recruiter (lazy — Ollama may not be running)
ollama = OllamaClient()
rag = RAGRecruiter(matching_engine=engine, ollama_client=ollama)


# ---------- Request Models ----------

class ExtractRequest(BaseModel):
    text: str

class RoleSuggestRequest(BaseModel):
    resume_text: str
    top_k: int = 3

class JDMatchRequest(BaseModel):
    resume_text: str
    jd_text: str

class RankCandidatesRequest(BaseModel):
    resumes: dict
    jd_text: str

class AskRequest(BaseModel):
    resume_text: str
    jd_text: str
    question: str

class RecommendRequest(BaseModel):
    resume_text: str
    jd_text: str


# ---------- Endpoints ----------

@app.post("/extract")
def extract_skills(request: ExtractRequest):
    return extractor.extract(request.text)


@app.post("/suggest-roles")
@app.post("/suggest_roles")
def suggest_roles(request: RoleSuggestRequest):
    return engine.suggest_roles(request.resume_text, request.top_k)


@app.post("/match-jd")
@app.post("/match_jd")
def match_jd(request: JDMatchRequest):
    return engine.match_to_jd(request.resume_text, request.jd_text)


@app.post("/rank-candidates")
@app.post("/rank_candidates")
def rank_candidates(request: RankCandidatesRequest):
    return engine.rank_candidates(request.resumes, request.jd_text)


@app.post("/upload-resume")
@app.post("/upload_resume")
async def upload_resume(file: UploadFile = File(...)):
    suffix = Path(file.filename).suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    try:
        resume_text = parse_resume(tmp_path)
        result = engine.suggest_roles(resume_text, top_k=3)
        result["resume_text_preview"] = resume_text[:500]
        return result
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


@app.post("/ask")
def ask_question(request: AskRequest):
    try:
        return rag.ask(request.resume_text, request.jd_text, request.question)
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))


@app.post("/recommend")
def recommend(request: RecommendRequest):
    try:
        return rag.recommend(request.resume_text, request.jd_text)
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))


# ---------- Utility ----------

@app.get("/")
def read_root():
    return {"message": "Welcome to the Recruiter AI API"}


@app.get("/health")
def health_check():
    return {"status": "ok", "gliner_enabled": USE_GLINER}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="127.0.0.1", port=8000, reload=True)
