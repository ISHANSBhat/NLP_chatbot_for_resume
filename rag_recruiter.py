from document_store import DocumentStore
from matcher import MatchingEngine
from ollama_client import OllamaClient

SYSTEM_PROMPT = (
    "You are an AI recruiting assistant. Answer using ONLY the provided "
    "context (retrieved resume/JD excerpts + structured skill match "
    "summary). Do not invent skills or experience. Cite which skills "
    "matched or are missing, and explain your reasoning. If a 'missing' "
    "skill is closely implied by something the candidate DID mention "
    "(e.g. a specific database implies general database/SQL experience, "
    "a specific cloud platform implies general cloud experience), note "
    "that nuance rather than treating it as a hard gap. If context is "
    "insufficient, say so."
)

class RAGRecruiter:
    def __init__(self, matching_engine: MatchingEngine = None, ollama_client: OllamaClient = None,
                 retrieval_backend: str = "tfidf"):
        self.engine = matching_engine or MatchingEngine()
        self.llm = ollama_client or OllamaClient()
        self.retrieval_backend = retrieval_backend

    def _build_context(self, resume_text, jd_text, question, top_k=5):
        match = self.engine.match_to_jd(resume_text, jd_text)
        store = DocumentStore(similarity_backend=self.retrieval_backend)
        store.add_documents(resume_text, jd_text)
        retrieved = store.query(question, top_k=top_k)
        resume_chunks = [r["text"] for r in retrieved if r["source"] == "resume"]
        jd_chunks = [r["text"] for r in retrieved if r["source"] == "jd"]
        context = f"""=== STRUCTURED SKILL MATCH SUMMARY ===
Overall match score: {match['match_score_percent']}%
Matched: {', '.join(match['matched_terms']) or 'None'}
Missing: {', '.join(match['missing_terms']) or 'None'}
Extra candidate skills: {', '.join(match['extra_candidate_terms']) or 'None'}

=== RESUME EXCERPTS ===
{chr(10).join(f"- {c}" for c in resume_chunks) or "(none retrieved)"}

=== JD EXCERPTS ===
{chr(10).join(f"- {c}" for c in jd_chunks) or "(none retrieved)"}"""
        return context, match

    def ask(self, resume_text, jd_text, question, top_k=5):
        context, match = self._build_context(resume_text, jd_text, question, top_k)
        prompt = f"{context}\n\n=== QUESTION ===\n{question}\n\nAnswer directly, then explain your reasoning citing the data above."
        answer = self.llm.generate(prompt, system=SYSTEM_PROMPT)
        return {
            "question": question, "answer": answer,
            "match_summary": {
                "match_score_percent": match["match_score_percent"],
                "matched_terms": match["matched_terms"],
                "missing_terms": match["missing_terms"],
            },
        }

    def recommend(self, resume_text, jd_text):
        q = ("Based on the resume and job description, is this candidate a good fit? "
             "Give a clear verdict (Strong fit / Partial fit / Not a fit) and explain why.")
        return self.ask(resume_text, jd_text, q)