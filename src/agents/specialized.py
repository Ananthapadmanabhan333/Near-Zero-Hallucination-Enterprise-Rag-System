from typing import Dict, Any, List, Tuple
from src.agents.base import BaseAgent
from src.core.retrieval import HybridRetrievalCore
from src.core.verification import compute_jaccard_similarity, calculate_composite_confidence
import numpy as np

class QueryPlannerAgent(BaseAgent):
    """
    Formulates queries, performs sub-query decomposition, and simulates HyDE generation.
    """
    def __init__(self):
        super().__init__("QueryPlannerAgent")

    def process(self, message: Dict[str, Any]) -> Dict[str, Any]:
        params = message.get("params", {})
        query = params.get("query", "")
        msg_id = message.get("id", 0)

        self.logger.info(f"Planning query: '{query}'")
        
        # Simulated Query Decomposition
        sub_queries = [query]
        # If query has 'and' or 'but', split it
        if " and " in query.lower():
            sub_queries = [q.strip() for q in query.lower().split(" and ") if q.strip()]
        elif " but " in query.lower():
            sub_queries = [q.strip() for q in query.lower().split(" but ") if q.strip()]

        # Generate a hypothetical document (HyDE) for dense search grounding
        hyde_doc = f"This document answers: {query}. The warranty, technical limitations, and operational metrics indicate exact specifications."

        result = {
            "sub_queries": sub_queries,
            "hyde_document": hyde_doc
        }
        return self.format_jsonrpc_response(result, msg_id)


class RetrievalAgent(BaseAgent):
    """
    Acts as the interface to the Hybrid Search DB index.
    """
    def __init__(self, retrieval_core: HybridRetrievalCore):
        super().__init__("RetrievalAgent")
        self.retrieval_core = retrieval_core

    def process(self, message: Dict[str, Any]) -> Dict[str, Any]:
        params = message.get("params", {})
        queries = params.get("sub_queries", [])
        msg_id = message.get("id", 0)

        self.logger.info(f"Retrieving contexts for sub-queries: {queries}")
        
        retrieved_chunks = []
        seen_ids = set()

        for q in queries:
            results = self.retrieval_core.execute_hybrid_retrieval(q)
            for doc in results:
                if doc["chunk_id"] not in seen_ids:
                    seen_ids.add(doc["chunk_id"])
                    retrieved_chunks.append(doc)

        result = {
            "retrieved_chunks": retrieved_chunks
        }
        return self.format_jsonrpc_response(result, msg_id)


class EvidenceAgent(BaseAgent):
    """
    Prepares evidence mapping and aligns chunk text with specific claims.
    """
    def __init__(self):
        super().__init__("EvidenceAgent")

    def process(self, message: Dict[str, Any]) -> Dict[str, Any]:
        params = message.get("params", {})
        retrieved_chunks = params.get("retrieved_chunks", [])
        candidate_response = params.get("candidate_response", "")
        msg_id = message.get("id", 0)

        # Segment candidate response into sentences (claims)
        claims = [s.strip() for s in candidate_response.split(".") if s.strip()]
        claim_evidence_map = {}

        for claim in claims:
            # Find best matching chunk by token overlap
            best_chunk = None
            best_similarity = -1.0
            
            for chunk in retrieved_chunks:
                similarity = compute_jaccard_similarity(claim, chunk["text"])
                if similarity > best_similarity:
                    best_similarity = similarity
                    best_chunk = chunk
            
            claim_evidence_map[claim] = {
                "chunk": best_chunk,
                "similarity": best_similarity
            }

        result = {
            "claims": claims,
            "claim_evidence_map": claim_evidence_map
        }
        return self.format_jsonrpc_response(result, msg_id)


class FactCheckerAgent(BaseAgent):
    """
    Performs Natural Language Inference (NLI) simulation to verify atomic claims.
    """
    def __init__(self):
        super().__init__("FactCheckerAgent")

    def process(self, message: Dict[str, Any]) -> Dict[str, Any]:
        params = message.get("params", {})
        claim_evidence_map = params.get("claim_evidence_map", {})
        msg_id = message.get("id", 0)

        verified_claims = []

        for claim, mapping in claim_evidence_map.items():
            chunk = mapping.get("chunk")
            if not chunk:
                # No evidence means neutral (unsupported)
                verified_claims.append({
                    "claim": claim,
                    "status": "NEUTRAL",
                    "probability": 0.0,
                    "evidence_chunk_id": None
                })
                continue

            premise = chunk["text"].lower()
            hypothesis = claim.lower()

            # Deterministic NLI Check
            # Check for contradiction words if they are mismatched between claim and source
            negations = ["not", "never", "void", "invalid", "except"]
            negation_in_premise = any(n in premise for n in negations)
            negation_in_hypothesis = any(n in hypothesis for n in negations)

            overlap = compute_jaccard_similarity(premise, hypothesis)

            if negation_in_premise != negation_in_hypothesis and overlap > 0.10:
                status = "CONTRADICTED"
                prob = 0.95
            elif overlap >= 0.25:
                status = "ENTAILED"
                prob = min(0.99, 0.4 + overlap)
            else:
                status = "NEUTRAL"
                prob = overlap

            verified_claims.append({
                "claim": claim,
                "status": status,
                "probability": prob,
                "evidence_chunk_id": chunk["chunk_id"]
            })

        result = {
            "verified_claims": verified_claims
        }
        return self.format_jsonrpc_response(result, msg_id)


class ContradictionDetectorAgent(BaseAgent):
    """
    Cross-checks claims for internal coherence and external conflicts.
    """
    def __init__(self):
        super().__init__("ContradictionDetectorAgent")

    def process(self, message: Dict[str, Any]) -> Dict[str, Any]:
        params = message.get("params", {})
        verified_claims = params.get("verified_claims", [])
        msg_id = message.get("id", 0)

        internal_contradiction = False
        contradiction_details = []

        # Simulated internal inconsistency check: e.g. "voids warranty" vs "keeps warranty valid"
        for i, c1 in enumerate(verified_claims):
            for j, c2 in enumerate(verified_claims):
                if i >= j:
                    continue
                text1 = c1["claim"].lower()
                text2 = c2["claim"].lower()

                # If one claim says voids/does not cover, and another claim says covers/valid, flag contradiction
                if ("void" in text1 and "cover" in text2) or ("void" in text2 and "cover" in text1):
                    internal_contradiction = True
                    contradiction_details.append(f"Conflict between: '{c1['claim']}' and '{c2['claim']}'")

        # Also flag if any individual claim is CONTRADICTED by retrieval source material
        for c in verified_claims:
            if c["status"] == "CONTRADICTED":
                contradiction_details.append(f"Evidence contradiction: Claim '{c['claim']}' contradicts source.")

        result = {
            "has_contradiction": internal_contradiction or len(contradiction_details) > 0,
            "contradiction_details": contradiction_details
        }
        return self.format_jsonrpc_response(result, msg_id)


class CitationValidatorAgent(BaseAgent):
    """
    Ensures that citations represent exact token alignment to prevent citation hallucinations.
    """
    def __init__(self):
        super().__init__("CitationValidatorAgent")

    def process(self, message: Dict[str, Any]) -> Dict[str, Any]:
        params = message.get("params", {})
        verified_claims = params.get("verified_claims", [])
        retrieved_chunks = params.get("retrieved_chunks", [])
        msg_id = message.get("id", 0)

        chunk_map = {c["chunk_id"]: c for c in retrieved_chunks}
        validated_citations = []
        failed_citations = 0

        for claim_info in verified_claims:
            chunk_id = claim_info.get("evidence_chunk_id")
            claim_text = claim_info["claim"]

            if not chunk_id or chunk_id not in chunk_map:
                validated_citations.append({
                    "claim": claim_text,
                    "citation": None,
                    "valid": False
                })
                failed_citations += 1
                continue

            chunk = chunk_map[chunk_id]
            # Verify string match overlap
            overlap = compute_jaccard_similarity(claim_text, chunk["text"])
            
            # Citation is valid if there's high token overlap
            is_valid = overlap >= 0.20
            if not is_valid:
                failed_citations += 1

            validated_citations.append({
                "claim": claim_text,
                "citation": chunk_id,
                "valid": is_valid,
                "overlap_ratio": overlap
            })

        result = {
            "validated_citations": validated_citations,
            "all_citations_valid": failed_citations == 0,
            "citation_accuracy": 1.0 - (failed_citations / max(1, len(verified_claims)))
        }
        return self.format_jsonrpc_response(result, msg_id)


class ConfidenceScorerAgent(BaseAgent):
    """
    Evaluates composite math scoring across retrieval and verification values.
    """
    def __init__(self):
        super().__init__("ConfidenceScorerAgent")

    def process(self, message: Dict[str, Any]) -> Dict[str, Any]:
        params = message.get("params", {})
        query = params.get("query", "")
        retrieved_chunks = params.get("retrieved_chunks", [])
        verified_claims = params.get("verified_claims", [])
        citation_accuracy = params.get("citation_accuracy", 1.0)
        msg_id = message.get("id", 0)

        # 1. Retrieval Score (S_ret)
        s_ret = 0.85 if retrieved_chunks else 0.0

        # 2. Evidence Density (D_ev)
        stopwords = {"what", "is", "the", "of", "in", "to", "for", "a", "an", "and", "but", "with", "how", "details", "limitations", "specs", "limits"}
        query_words = {w.lower().strip("?,.!") for w in query.split() if w.lower().strip("?,.!") not in stopwords}
        
        evidence_text = " ".join(c["text"] for c in retrieved_chunks).lower()
        evidence_words = {w.strip("?,.!") for w in evidence_text.split() if w.strip("?,.!") not in stopwords}
        
        if query_words:
            intersection = query_words.intersection(evidence_words)
            d_ev = len(intersection) / len(query_words)
        else:
            d_ev = 1.0

        # 3. Citation Coverage (C_cit)
        c_cit = citation_accuracy

        # 4. Semantic Consistency (S_sem)
        # Mock consistency score
        s_sem = 0.90

        # 5. NLI Verification (V_nli)
        v_nli = sum(c["probability"] for c in verified_claims) / max(1, len(verified_claims))

        # Calculate composite score
        from src.core.verification import calculate_composite_confidence, calibrate_confidence_level
        composite_score = calculate_composite_confidence(s_ret, d_ev, c_cit, s_sem, v_nli)
        confidence_level = calibrate_confidence_level(composite_score)

        result = {
            "composite_confidence_score": composite_score,
            "confidence_level": confidence_level,
            "breakdown": {
                "s_ret": s_ret,
                "d_ev": d_ev,
                "c_cit": c_cit,
                "s_sem": s_sem,
                "v_nli": v_nli
            }
        }
        return self.format_jsonrpc_response(result, msg_id)
