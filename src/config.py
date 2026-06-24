import os
from pydantic import BaseModel

class SystemConfig(BaseModel):
    # Chunking Config
    chunk_similarity_threshold: float = 0.72
    default_chunk_size: int = 500  # Words (as fallbacks)

    # Retrieval Config
    rrf_k: int = 60
    adaptive_top_k_gap: float = 0.15
    max_retrieved_documents: int = 10

    # Verification Weights
    w_ret: float = 0.15
    w_ev: float = 0.15
    w_cit: float = 0.20
    w_sem: float = 0.20
    w_nli: float = 0.30

    # Confidence Thresholds
    confidence_high: float = 0.85
    confidence_medium: float = 0.65
    confidence_low: float = 0.40

    # Self-Correction Loop
    max_retry_depth: int = 3

    # Security
    enable_pii_masking: bool = True
    enable_prompt_guard: bool = True

# Global Config instance
config = SystemConfig()
