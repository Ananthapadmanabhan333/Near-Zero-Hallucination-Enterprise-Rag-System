# Verifiable Knowledge Reasoning System (VKRS)
## Zero-Hallucination Enterprise RAG Platform

This repository implements a production-grade prototype for a zero-hallucination Retrieval-Augmented Generation (RAG) platform. Hallucination prevention is treated as a structural property enforced by a multi-agent **Verification Firewall** that verifies, aligns, and scores generated claims before outputting them to the client.

For a deep dive into the design details, see [docs/system_architecture_design.md](docs/system_architecture_design.md).

---

## Key Features

1.  **Semantic Chunking**: sliding-window sentence-drift segmenter that divides documents at topic boundaries rather than arbitrary token counts.
2.  **Four-Way Hybrid Retrieval & Fusion**: queries Dense Vector, Lexical (BM25), Sparse (SPLADE), and Entity Relationship Graphs, combining results using Reciprocal Rank Fusion (RRF) and Cross-Encoder reranking with adaptive gap cutoffs.
3.  **Specialized Multi-Agent Firewall**: orchestrates a suite of agents (Planner, Retriever, Evidence, Fact Checker, Contradiction Detector, Citation Validator, Scorer) to analyze response claims.
4.  **Math-Based Confidence Scoring**: calculates a composite confidence score ($C_{composite}$) combining retrieval score, evidence density, citation coverage, semantic consistency, and NLI verification scores.
5.  **Self-Correcting Loop (CRAG)**: reformulates queries and expands search graphs up to 3 retries if confidence is low, safely abstaining (Refusal) if the information is missing.

---

## Project Structure

```
├── docs/
│   └── system_architecture_design.md  # Detailed Architecture Specification
├── src/
│   ├── config.py                      # Core system parameters & weights
│   ├── core/
│   │   ├── chunking.py                # Semantic sliding-window chunker
│   │   ├── retrieval.py               # Hybrid Search, RRF & Reranking
│   │   └── verification.py            # Composite confidence score math
│   ├── agents/
│   │   ├── base.py                    # Base Agent using JSON-RPC 2.0
│   │   ├── specialized.py             # Planner, Fact Checker, Citation Validator, etc.
│   │   └── orchestrator.py            # Workflow Coordinator & CRAG controller
│   └── main.py                        # Verification Scenario Run Harness
├── tests/
│   └── test_platform.py               # Pytest unit tests
└── requirements.txt                   # Dependency list
```

---

## Installation & Setup

1.  Ensure you have **Python 3.8+** installed.
2.  Clone the repository and navigate to the directory:
    ```bash
    git clone https://github.com/Ananthapadmanabhan333/Near-Zero-Hallucination-Enterprise-Rag-System.git
    cd Near-Zero-Hallucination-Enterprise-Rag-System
    ```
3.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```

---

## Running the Demonstration

To run the verification scenario harness showing positive evaluations, graph-guided answers, and safely refused/blocked queries:
```bash
python -m src.main
```

---

## Running Tests

To run the unit tests verifying chunking, RRF fusion, and confidence calculations:
```bash
python -m pytest tests/test_platform.py
```
