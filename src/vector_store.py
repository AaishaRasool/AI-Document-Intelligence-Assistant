from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class LightweightVectorStore:
    def __init__(self):
        self.chunks: list[dict] = []
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.tfidf_matrix = None

    def add_chunks(self, new_chunks: list[dict]) -> int:
        if not new_chunks:
            return 0

        existing_ids = {c["id"] for c in self.chunks}
        unique_chunks = [c for c in new_chunks if c["id"] not in existing_ids]
        self.chunks.extend(unique_chunks)

        if self.chunks:
            corpus = [c["text"] for c in self.chunks]
            self.tfidf_matrix = self.vectorizer.fit_transform(corpus)

        return len(unique_chunks)

    def search(self, query: str, top_k: int = 4) -> list[dict]:
        if not self.chunks or self.tfidf_matrix is None:
            return []

        query_vec = self.vectorizer.transform([query])
        similarities = cosine_similarity(query_vec, self.tfidf_matrix).flatten()

        # Sort indices by descending similarity score
        ranked_indices = similarities.argsort()[::-1][:top_k]

        hits = []
        for idx in ranked_indices:
            score = float(similarities[idx])
            if score <= 0.0:
                continue
            chunk = self.chunks[idx]
            hits.append(
                {
                    "text": chunk["text"],
                    "source": chunk["source"],
                    "page": chunk["page"],
                    "score": round(score, 4),
                }
            )
        return hits

    def clear(self):
        self.chunks = []
        self.tfidf_matrix = None