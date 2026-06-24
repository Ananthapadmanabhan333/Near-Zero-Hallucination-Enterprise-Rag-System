from typing import List, Dict, Any
from src.config import config

def compute_jaccard_similarity(str1: str, str2: str) -> float:
    """Calculates token-level Jaccard similarity between two strings."""
    tokens1 = set(str1.lower().split())
    tokens2 = set(str2.lower().split())
    if not tokens1 or not tokens2:
        return 0.0
    intersection = tokens1.intersection(tokens2)
    union = tokens1.union(tokens2)
    return len(intersection) / len(union)

def calculate_composite_confidence(
    retrieval_score: float,
    evidence_density: float,
    citation_coverage: float,
    semantic_consistency: float,
    nli_verification_score: float
) -> float:
    """
    Computes composite confidence score based on architecture specification weights:
    C_composite = w_ret * S_ret + w_ev * D_ev + w_cit * C_cit + w_sem * S_sem + w_nli * V_nli
    """
    score = (
        config.w_ret * retrieval_score +
        config.w_ev * evidence_density +
        config.w_cit * citation_coverage +
        config.w_sem * semantic_consistency +
        config.w_nli * nli_verification_score
    )
    return min(1.0, max(0.0, score))

def calibrate_confidence_level(score: float) -> str:
    """Maps composite score to a confidence class."""
    if score >= config.confidence_high:
        return "HIGH_CONFIDENCE"
    elif score >= config.confidence_medium:
        return "MEDIUM_CONFIDENCE"
    elif score >= config.confidence_low:
        return "LOW_CONFIDENCE"
    else:
        return "REFUSE_TO_ANSWER"
