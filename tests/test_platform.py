import pytest
from src.core.chunking import SemanticChunker
from src.core.retrieval import reciprocal_rank_fusion, HybridRetrievalCore
from src.core.verification import calculate_composite_confidence, calibrate_confidence_level

def test_semantic_chunker():
    chunker = SemanticChunker(threshold=0.5)
    text = "The warranty period for Model X is 36 months. Operating Model X below -20C voids the warranty. Apples are red."
    chunks = chunker.chunk_document(text, "doc-1")
    # There should be distinct chunks created since the apple sentence is semantically divergent
    assert len(chunks) >= 2
    assert chunks[0]["doc_id"] == "doc-1"
    assert "warranty" in chunks[0]["text"]

def test_rrf_fusion():
    runs = {
        "dense": [
            {"chunk_id": "chunk-1"},
            {"chunk_id": "chunk-2"}
        ],
        "sparse": [
            {"chunk_id": "chunk-2"},
            {"chunk_id": "chunk-1"}
        ]
    }
    fused = reciprocal_rank_fusion(runs, k=60)
    assert len(fused) == 2
    # Since rank positions are mirrored, scores should be equal
    assert fused[0][1] == fused[1][1]

def test_confidence_calibration():
    # High score
    score_high = calculate_composite_confidence(0.9, 0.9, 1.0, 0.95, 0.98)
    assert calibrate_confidence_level(score_high) == "HIGH_CONFIDENCE"

    # Extremely low score
    score_low = calculate_composite_confidence(0.0, 0.0, 0.0, 0.0, 0.0)
    assert calibrate_confidence_level(score_low) == "REFUSE_TO_ANSWER"
