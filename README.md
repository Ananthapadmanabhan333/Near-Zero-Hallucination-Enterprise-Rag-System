# Verifiable Knowledge Reasoning System (VKRS)
## RAG Claim-Verification Prototype

This repository is a prototype of a verification step for Retrieval-Augmented Generation (RAG). It checks each generated claim against retrieved text and refuses to answer when support is low. It reduces nothing to zero: see the limits below.

### What is simulated, and what fails today

- **No LLM is called.** Draft answers come from a rule-based stand-in (`_draft_candidate_response`).
- **Retrieval is simulated.** "Dense" search is TF-IDF, "sparse" search is token overlap, not a trained embedding model or SPLADE.
- **The fact checker is word overlap (Jaccard) plus a negation word list,** not a trained entailment model.

| Claim checked against "The warranty covers the battery for 24 months from the date of purchase" | Result | Correct? |
| :--- | :--- | :--- |
| Same sentence with 36 months | Entailed, 0.99 | No |
| Same sentence with "screen" for "battery" | Entailed, 0.99 | No |
| "Batteries are protected for two years after you buy" | Neutral, 0.05 | No |

Planned: exact comparison of numbers, dates and names, a trained entailment model, and a reported false-accept rate.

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
