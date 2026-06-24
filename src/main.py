import pprint
from src.core.retrieval import HybridRetrievalCore
from src.core.chunking import SemanticChunker
from src.agents.specialized import RetrievalAgent
from src.agents.orchestrator import MultiAgentOrchestrator

def main():
    print("=" * 70)
    print(" VERIFIABLE KNOWLEDGE REASONING SYSTEM (VKRS) - DEMONSTRATION")
    print("=" * 70)

    # 1. Initialize DB / Index Core
    retrieval_core = HybridRetrievalCore()

    # 2. Add raw documents using Semantic Chunking
    docs = [
        {
            "id": "doc-101",
            "text": "The warranty period for Model X is 36 months under nominal operation. The policy covers electrical failures.",
            "meta": {"source": "Model_X_Warranty_Spec.pdf"}
        },
        {
            "id": "doc-102",
            "text": "Operating Model X in environments below -20C voids the warranty. Cold storage conditions require special enclosures.",
            "meta": {"source": "Model_X_Operating_Manual.pdf"}
        },
        {
            "id": "doc-103",
            "text": "Model X has an integrated heating system to maintain core temperatures in cold storage environments.",
            "meta": {"source": "Model_X_Hardware_Specs.pdf"}
        }
    ]

    chunker = SemanticChunker()
    for doc in docs:
        chunks = chunker.chunk_document(doc["text"], doc["id"], doc["meta"])
        retrieval_core.add_chunks(chunks)

    # Configure entity-relation graph
    graph = {
        "Model X": ["warranty", "cold storage", "heating system"],
        "warranty": ["36 months", "voids", "doc-101"],
        "cold storage": ["-20C", "heating system", "doc-102", "doc-103"]
    }
    retrieval_core.set_graph(graph)

    # 3. Initialize Multi-Agent System
    retrieval_agent = RetrievalAgent(retrieval_core)
    orchestrator = MultiAgentOrchestrator(retrieval_agent)

    # Scenario 1: Direct Verified Answer (High Confidence)
    print("\n[SCENARIO 1] Query: 'What is the warranty period for Model X?'")
    result_1 = orchestrator.run_query("What is the warranty period for Model X?")
    print(f"Status: {result_1['status']}")
    print(f"Confidence Score: {result_1['confidence_score']:.3f} ({result_1['confidence_level']})")
    print(f"Final Response: {result_1['final_response']}")
    print("-" * 50)

    # Scenario 2: Semantic Graph-Linked Answer (Medium/High Confidence)
    print("\n[SCENARIO 2] Query: 'What voids the warranty for Model X?'")
    result_2 = orchestrator.run_query("What voids the warranty for Model X?")
    print(f"Status: {result_2['status']}")
    print(f"Confidence Score: {result_2['confidence_score']:.3f} ({result_2['confidence_level']})")
    print(f"Final Response: {result_2['final_response']}")
    print("-" * 50)

    # Scenario 3: Hallucination Detection & Abstention (Safe Refusal)
    print("\n[SCENARIO 3] Query: 'What is the battery capacity of Model X?'")
    # This queries something not in the database. The system should reject drafts and refuse to answer.
    result_3 = orchestrator.run_query("What is the battery capacity of Model X?")
    print(f"Status: {result_3['status']}")
    print(f"Confidence Score: {result_3['confidence_score']:.3f} ({result_3['confidence_level']})")
    print(f"Final Response: {result_3['final_response']}")
    print(f"Retries Triggered: {result_3['retries']}")
    print("-" * 50)

    # Scenario 4: Contradiction Detection
    print("\n[SCENARIO 4] Simulated Contradiction Check")
    # We pass a flag to generate contradictory statement drafts
    result_4 = orchestrator.run_query("What is the operating limit and warranty details?", simulated_hallucination=True)
    print(f"Status: {result_4['status']}")
    print(f"Final Response: {result_4['final_response']}")
    print("=" * 70)

if __name__ == "__main__":
    main()
