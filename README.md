# Verifiable Knowledge Reasoning System (VKRS)
## RAG Claim-Verification Prototype

This repository is a prototype of a verification step for Retrieval-Augmented Generation (RAG). It checks each generated claim against retrieved text and refuses to answer when support is low. It reduces nothing to zero: see the limits below.

### What is simulated

- **No LLM is called.** Draft answers come from a rule-based stand-in (`_draft_candidate_response`).
- **Retrieval is simulated.** "Dense" search is TF-IDF, "sparse" search is token overlap, not a trained embedding model or SPLADE.
- **The fact checker is a set of strict rules** (`src/core/claims.py`), not a trained entailment model.

### How the fact checker decides

A claim is accepted only if one source sentence contains all of its numbers and words, in the same order, with the same negation. Everything else is refused, including true paraphrases.

| `eval/claims.json` (40 hand-written pairs) | Word overlap (until 26 December 2026) | Strict rules (now) |
| :--- | :--- | :--- |
| False claims accepted | 20 of 23 | **3 of 23** |
| True claims refused | 5 of 17 | 5 of 17 |

- **Still accepted wrongly:** claims that drop a condition, such as "Refunds are available within 30 days" when the source adds "if the seal is unbroken".
- **Refused although true:** paraphrases and reordered sentences.
- **Limits of this test:** the pairs were written for this repository, so they show types of error, not how often they occur in real use. Reproduce with `python -m eval.run_eval`.

A trained entailment model, tested on data written by someone else, is the natural next step.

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
