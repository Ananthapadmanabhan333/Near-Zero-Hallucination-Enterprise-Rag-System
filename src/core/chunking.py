import re
from typing import List, Dict, Any, Callable, Optional
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from src.config import config

class SemanticChunker:
    """
    Implements a sliding-window semantic chunker based on semantic drift of successive sentences.
    """
    def __init__(self, threshold: Optional[float] = None, embedder: Optional[Callable[[str], np.ndarray]] = None):
        self.threshold = threshold if threshold is not None else config.chunk_similarity_threshold
        self.embedder = embedder

    def _split_into_sentences(self, text: str) -> List[str]:
        # Split text by sentence endings while keeping punctuation
        sentence_endings = re.compile(r'(?<!\w\.\w.)(?<![A-Z][a-z]\.)(?<=\.|\?)\s')
        sentences = sentence_endings.split(text)
        return [s.strip() for s in sentences if s.strip()]

    def _get_sentence_similarities(self, sentences: List[str]) -> List[float]:
        if len(sentences) <= 1:
            return []

        # If a custom embedding function is provided, use it
        if self.embedder:
            embeddings = [self.embedder(s) for s in sentences]
            embeddings_matrix = np.array(embeddings)
        else:
            # Fallback to character/word n-gram TF-IDF for self-contained semantic representation
            vectorizer = TfidfVectorizer(analyzer='word', stop_words='english')
            embeddings_matrix = vectorizer.fit_transform(sentences).toarray()

        # Compute cosine similarities between consecutive rows
        similarities = []
        for i in range(len(sentences) - 1):
            vec1 = embeddings_matrix[i].reshape(1, -1)
            vec2 = embeddings_matrix[i+1].reshape(1, -1)
            sim = cosine_similarity(vec1, vec2)[0][0]
            similarities.append(sim)
        return similarities

    def chunk_document(self, text: str, doc_id: str, metadata: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """
        Splits a document into semantic chunks and assigns metadata.
        """
        sentences = self._split_into_sentences(text)
        if not sentences:
            return []

        similarities = self._get_sentence_similarities(sentences)
        chunks = []
        current_chunk_sentences = [sentences[0]]

        for i in range(len(similarities)):
            sim = similarities[i]
            next_sentence = sentences[i + 1]

            # If similarity drops below the threshold, split the chunk
            if sim < self.threshold:
                chunk_text = " ".join(current_chunk_sentences)
                chunks.append({
                    "chunk_id": f"{doc_id}-chunk-{len(chunks)}",
                    "doc_id": doc_id,
                    "text": chunk_text,
                    "metadata": metadata or {}
                })
                current_chunk_sentences = [next_sentence]
            else:
                current_chunk_sentences.append(next_sentence)

        # Append last chunk
        if current_chunk_sentences:
            chunk_text = " ".join(current_chunk_sentences)
            chunks.append({
                "chunk_id": f"{doc_id}-chunk-{len(chunks)}",
                "doc_id": doc_id,
                "text": chunk_text,
                "metadata": metadata or {}
            })

        return chunks
