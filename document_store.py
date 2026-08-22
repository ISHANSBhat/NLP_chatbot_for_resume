import re
from dataclasses import dataclass
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

@dataclass
class Chunk:
    id: str
    text: str
    source: str  # "resume" or "jd"

def chunk_text(text: str, source: str, chunk_size: int = 400, overlap: int = 80) -> list:
    words = re.findall(r"\S+", text)
    if not words:
        return []
    chunks, start, idx = [], 0, 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunks.append(Chunk(id=f"{source}-{idx}", text=" ".join(words[start:end]), source=source))
        idx += 1
        if end == len(words):
            break
        start = end - overlap
    return chunks

class DocumentStore:
    def __init__(self, similarity_backend: str = "tfidf", embed_model_name: str = "all-MiniLM-L6-v2"):
        self.similarity_backend = similarity_backend
        self.chunks = []
        self._vectorizer = None
        self._tfidf_matrix = None
        self._embeddings = None
        if similarity_backend == "embedding":
            from sentence_transformers import SentenceTransformer
            self._embed_model = SentenceTransformer(embed_model_name)

    def add_documents(self, resume_text: str, jd_text: str):
        self.chunks = chunk_text(resume_text, "resume") + chunk_text(jd_text, "jd")
        if not self.chunks:
            return
        texts = [c.text for c in self.chunks]
        if self.similarity_backend == "embedding":
            self._embeddings = self._embed_model.encode(texts)
        else:
            self._vectorizer = TfidfVectorizer(stop_words="english")
            self._tfidf_matrix = self._vectorizer.fit_transform(texts)

    def query(self, question: str, top_k: int = 5) -> list:
        if not self.chunks:
            return []
        if self.similarity_backend == "embedding":
            scores = cosine_similarity(self._embed_model.encode([question]), self._embeddings)[0]
        else:
            scores = cosine_similarity(self._vectorizer.transform([question]), self._tfidf_matrix)[0]
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [
            {"id": self.chunks[i].id, "text": self.chunks[i].text,
             "source": self.chunks[i].source, "score": round(float(scores[i]), 4)}
            for i in top_indices if scores[i] > 0
        ]