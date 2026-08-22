

import os
import json
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from hybrid_extractor import HybridExtractor

ROLE_MAP_PATH = Path(__file__).parent / "role_skill_map.json"
USE_GLINER_DEFAULT = os.getenv("USE_GLINER", "true").lower() == "true"


def _flatten_profile(profile: dict) -> set:
    terms = set(profile.get("skills", [])) | set(profile.get("technologies", [])) | set(profile.get("languages", []))
    novel = profile.get("novel_terms", {})
    terms |= set(novel.get("skills", [])) | set(novel.get("technologies", [])) | set(novel.get("languages", []))
    return terms


class MatchingEngine:
    def __init__(self, role_map_path: Path = ROLE_MAP_PATH, similarity_backend: str = "tfidf", use_gliner: bool = USE_GLINER_DEFAULT, extractor: HybridExtractor = None):
        self.extractor = extractor if extractor is not None else HybridExtractor(use_gliner=use_gliner)
        self.role_map = self._load_role_map(role_map_path)
        self.similarity_backend = similarity_backend

        if similarity_backend == "embedding":
            from sentence_transformers import SentenceTransformer
            self.embed_model = SentenceTransformer("all-MiniLM-L6-v2")

    @staticmethod
    def _load_role_map(path: Path) -> dict:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

   

    def _text_similarity(self, text_a: str, text_b: str) -> float:
        if self.similarity_backend == "embedding":
            vecs = self.embed_model.encode([text_a, text_b])
            return float(cosine_similarity([vecs[0]], [vecs[1]])[0][0])
        else:
            vectorizer = TfidfVectorizer(stop_words="english")
            try:
                tfidf = vectorizer.fit_transform([text_a, text_b])
                return float(cosine_similarity(tfidf[0], tfidf[1])[0][0])
            except ValueError:
                return 0.0 
    

    @staticmethod
    def _overlap_score(candidate_terms: set, required_terms: set) -> float:
        if not required_terms:
            return 0.0
        matched = candidate_terms & required_terms
        return len(matched) / len(required_terms)

    

    def suggest_roles(self, resume_text: str, top_k: int = 3) -> list:
        profile = self.extractor.extract(resume_text)
        candidate_terms = _flatten_profile(profile)

        results = []
        for role, req in self.role_map.items():
            required_terms = set(req.get("skills", [])) | set(req.get("technologies", []))
            overlap = self._overlap_score(candidate_terms, required_terms)
            text_sim = self._text_similarity(resume_text, " ".join(required_terms))

            final_score = round(0.7 * overlap + 0.3 * text_sim, 4)

            matched_terms = sorted(candidate_terms & required_terms)
            missing_terms = sorted(required_terms - candidate_terms)

            results.append({
                "role": role,
                "match_score": final_score,
                "matched_terms": matched_terms,
                "missing_terms": missing_terms,
            })

        results.sort(key=lambda r: r["match_score"], reverse=True)
        return {
            "candidate_profile": profile,
            "suggested_roles": results[:top_k],
        }



    def match_to_jd(self, resume_text: str, jd_text: str) -> dict:
        candidate_profile = self.extractor.extract(resume_text)
        jd_profile = self.extractor.extract(jd_text)

        candidate_terms = _flatten_profile(candidate_profile)
        jd_terms = _flatten_profile(jd_profile)

        overlap = self._overlap_score(candidate_terms, jd_terms)
        text_sim = self._text_similarity(resume_text, jd_text)
        final_score = round(0.7 * overlap + 0.3 * text_sim, 4)

        matched_terms = sorted(candidate_terms & jd_terms)
        missing_terms = sorted(jd_terms - candidate_terms)
        extra_terms = sorted(candidate_terms - jd_terms)

        return {
            "candidate_profile": candidate_profile,
            "jd_profile": jd_profile,
            "match_score_percent": round(final_score * 100, 2),
            "matched_terms": matched_terms,
            "missing_terms": missing_terms,
            "extra_candidate_terms": extra_terms,
        }

    def rank_candidates_for_jd(self, resumes: dict, jd_text: str) -> list:
        results = []
        for name, resume_text in resumes.items():
            match = self.match_to_jd(resume_text, jd_text)
            results.append({
                "candidate": name,
                "match_score_percent": match["match_score_percent"],
                "matched_terms": match["matched_terms"],
                "missing_terms": match["missing_terms"],
            })
        results.sort(key=lambda r: r["match_score_percent"], reverse=True)
        return results

    rank_candidates = rank_candidates_for_jd


if __name__ == "__main__":
    engine = MatchingEngine(use_gliner=False)

    resume_text = (
        "I worked in the AI/ML Department and worked with CNN Models using Python. "
        "Also have experience with PyTorch and TensorFlow for deep learning projects, "
        "and know Data Structures and Algorithms well."
    )

    print("=== Role Suggestion ===")
    print(json.dumps(engine.suggest_roles(resume_text, top_k=3), indent=2))

    jd_text = (
        "Looking for an ML Engineer with strong Python skills, experience in "
        "Deep Learning, CNN, TensorFlow and Docker for deployment."
    )

    print("\n=== JD Matching ===")
    print(json.dumps(engine.match_to_jd(resume_text, jd_text), indent=2))

    print("\n=== Ranking Multiple Candidates for a JD ===")
    resumes = {
        "Candidate A": resume_text,
        "Candidate B": "I am skilled in JavaScript, React and Node.js, and have built full stack web apps.",
        "Candidate C": "Experienced in AWS, Docker, Kubernetes and Linux for DevOps and cloud deployments.",
    }
    print(json.dumps(engine.rank_candidates_for_jd(resumes, jd_text), indent=2))