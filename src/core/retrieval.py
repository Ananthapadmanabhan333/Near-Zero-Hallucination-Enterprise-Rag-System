from typing import List, Dict, Any, Tuple
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from src.config import config

def reciprocal_rank_fusion(runs: Dict[str, List[Dict[str, Any]]], k: int = 60) -> List[Tuple[str, float]]:
    """
    Combines ranked lists of documents from multiple runs using Reciprocal Rank Fusion (RRF).
    Input `runs` is a dict mapping a run name (e.g. 'dense') to a list of document dicts.
    Returns a sorted list of tuples (chunk_id, fused_score).
    """
    rrf_scores = {}
    for run_name, doc_list in runs.items():
        for rank, doc in enumerate(doc_list):
            chunk_id = doc["chunk_id"]
            # rank is 0-indexed, so rank + 1 is 1-indexed
            reciprocal_rank = 1.0 / (k + (rank + 1))
            rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0.0) + reciprocal_rank
            
    # Sort descending by fused score
    return sorted(rrf_scores.items(), key=lambda item: item[1], reverse=True)

class HybridRetrievalCore:
    """
    Manages search indexing, dense/sparse/graph querying, RRF, and Cross-Encoder reranking.
    """
    def __init__(self):
        # A list of dictionaries: {"chunk_id": ..., "text": ..., "metadata": ...}
        self.index: List[Dict[str, Any]] = []
        # Mock graph of relationships: {entity: [connected_entities]}
        self.graph: Dict[str, List[str]] = {}

    def add_chunks(self, chunks: List[Dict[str, Any]]):
        self.index.extend(chunks)

    def set_graph(self, graph: Dict[str, List[str]]):
        self.graph = graph

    def _simulated_dense_search(self, query: str) -> List[Dict[str, Any]]:
        """Simulates dense retrieval by calculating document cosine similarities."""
        if not self.index:
            return []
        texts = [doc["text"] for doc in self.index]
        vectorizer = TfidfVectorizer(analyzer='word')
        vectors = vectorizer.fit_transform(texts).toarray()
        query_vector = vectorizer.transform([query]).toarray()
        
        similarities = cosine_similarity(query_vector, vectors)[0]
        indexed_docs = [(doc, similarities[idx]) for idx, doc in enumerate(self.index)]
        # Sort by similarity descending
        indexed_docs.sort(key=lambda x: x[1], reverse=True)
        return [doc for doc, score in indexed_docs if score > 0.0]

    def _simulated_sparse_search(self, query: str) -> List[Dict[str, Any]]:
        """Simulates sparse BM25 retrieval by measuring token overlap density."""
        if not self.index:
            return []
        query_tokens = set(query.lower().split())
        scored_docs = []
        for doc in self.index:
            doc_tokens = doc["text"].lower().split()
            # Score = number of matching tokens divided by length of document
            match_count = sum(1 for t in query_tokens if t in doc_tokens)
            score = match_count / (len(doc_tokens) + 1.0)
            if score > 0.0:
                scored_docs.append((doc, score))
        scored_docs.sort(key=lambda x: x[1], reverse=True)
        return [doc for doc, score in scored_docs]

    def _simulated_graph_search(self, query: str) -> List[Dict[str, Any]]:
        """Simulates graph-guided retrieval (identifying entities and finding related nodes)."""
        # Find matching entities in the query
        matching_entities = []
        for entity in self.graph.keys():
            if entity.lower() in query.lower():
                matching_entities.append(entity)

        # Gather adjacent entities (1-hop)
        related_entities = set(matching_entities)
        for ent in matching_entities:
            related_entities.update(self.graph.get(ent, []))

        # Retrieve documents containing these entities
        matched_docs = []
        for doc in self.index:
            for ent in related_entities:
                if ent.lower() in doc["text"].lower():
                    matched_docs.append(doc)
                    break
        return matched_docs

    def execute_hybrid_retrieval(self, query: str) -> List[Dict[str, Any]]:
        """
        Executes Dense, Sparse, and Graph retrievals, fuses them via RRF, 
        reranks using a Simulated Cross-Encoder, and applies adaptive cutoff.
        """
        dense_results = self._simulated_dense_search(query)
        sparse_results = self._simulated_sparse_search(query)
        graph_results = self._simulated_graph_search(query)

        # RRF Fusion
        runs = {
            "dense": dense_results,
            "sparse": sparse_results,
            "graph": graph_results
        }
        fused = reciprocal_rank_fusion(runs, k=config.rrf_k)
        
        # Build dictionary map of chunk_id to document
        chunk_map = {doc["chunk_id"]: doc for doc in self.index}
        fused_docs = [chunk_map[chunk_id] for chunk_id, score in fused if chunk_id in chunk_map]

        if not fused_docs:
            return []

        # Simulated Cross-Encoder Reranking
        # We calculate direct full cross-attention/overlap between query and each chunk text
        vectorizer = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 4))
        query_vec = vectorizer.fit_transform([query]).toarray()
        
        reranked = []
        for doc in fused_docs:
            doc_vec = vectorizer.transform([doc["text"]]).toarray()
            score = cosine_similarity(query_vec, doc_vec)[0][0]
            reranked.append((doc, score))

        reranked.sort(key=lambda x: x[1], reverse=True)

        # Adaptive Top-K Cutoff based on score gaps
        cutoff_index = len(reranked)
        for i in range(len(reranked) - 1):
            gap = reranked[i][1] - reranked[i+1][1]
            if gap > config.adaptive_top_k_gap:
                cutoff_index = i + 1
                break

        final_docs = [doc for doc, score in reranked[:cutoff_index]]
        return final_docs[:config.max_retrieved_documents]
