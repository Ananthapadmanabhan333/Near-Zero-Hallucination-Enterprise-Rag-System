from typing import Dict, Any, List
import logging
from src.agents.specialized import (
    QueryPlannerAgent, RetrievalAgent, EvidenceAgent,
    FactCheckerAgent, ContradictionDetectorAgent,
    CitationValidatorAgent, ConfidenceScorerAgent
)
from src.config import config

class MultiAgentOrchestrator:
    """
    State machine that runs the multi-agent pipeline and enforces self-correcting loops.
    """
    def __init__(self, retrieval_agent: RetrievalAgent):
        self.logger = logging.getLogger("MultiAgentOrchestrator")
        self.planner = QueryPlannerAgent()
        self.retriever = retrieval_agent
        self.evidence_agent = EvidenceAgent()
        self.fact_checker = FactCheckerAgent()
        self.contradiction_detector = ContradictionDetectorAgent()
        self.citation_validator = CitationValidatorAgent()
        self.scorer = ConfidenceScorerAgent()

    def _draft_candidate_response(self, query: str, chunks: List[Dict[str, Any]]) -> str:
        """
        Simulates the LLM Drafting Engine.
        Synthesizes a response using retrieved chunk content, or simulates a hallucination
        if chunks are empty or if we want to demonstrate verification failure.
        """
        # Determine if query contains words that are completely missing from chunks
        stopwords = {"what", "is", "the", "of", "in", "to", "for", "a", "an", "and", "but", "with", "how", "details", "limitations", "specs", "limits", "model", "x"}
        query_specific_terms = [w.lower().strip("?,.!") for w in query.split() if w.lower().strip("?,.!") not in stopwords]
        
        # Combine all retrieved chunk text
        evidence_text = " ".join(c["text"] for c in chunks).lower() if chunks else ""
        
        # If any of the query-specific key terms are completely missing from the retrieved evidence,
        # simulate an LLM that hallucinates/guesses an answer
        missing_terms = [term for term in query_specific_terms if term not in evidence_text]
        
        if missing_terms and chunks:
            # Simulate a hallucinated response combining query terms
            joined_terms = " ".join(missing_terms)
            return f"Model X has a verified {joined_terms} of 5000 mAh."

        if not chunks:
            return "Model X is covered by a 3-year warranty and operates perfectly in cold storage."

        # Extract sentences from chunks that overlap with query terms
        words = set(query.lower().split())
        matched_sentences = []
        for chunk in chunks:
            sentences = chunk["text"].split(".")
            for s in sentences:
                if any(w in s.lower() for w in words if len(w) > 3):
                    matched_sentences.append(s.strip())
        
        if matched_sentences:
            # Take the top matching sentence as a basis
            draft = matched_sentences[0]
            if not draft.endswith("."):
                draft += "."
            return draft

        # Fallback simulation
        return chunks[0]["text"].split(".")[0] + "."

    def run_query(self, query: str, simulated_hallucination: bool = False) -> Dict[str, Any]:
        """
        Executes the query through the multi-layer verification pipeline.
        Includes self-correcting logic (CRAG) for retry states.
        """
        self.logger.info(f"Starting execution run for query: '{query}'")
        
        current_query = query
        retry_count = 0
        execution_trace = []

        while retry_count <= config.max_retry_depth:
            self.logger.info(f"Loop iteration: depth={retry_count}")
            
            # Step 1: Query Planning
            plan_req = self.planner.format_jsonrpc_request("plan", {"query": current_query}, 1)
            plan_res = self.planner.process(plan_req)
            sub_queries = plan_res["result"]["sub_queries"]
            execution_trace.append({"agent": "QueryPlannerAgent", "output": plan_res["result"]})

            # Step 2: Retrieval
            ret_req = self.retriever.format_jsonrpc_request("retrieve", {"sub_queries": sub_queries}, 2)
            ret_res = self.retriever.process(ret_req)
            chunks = ret_res["result"]["retrieved_chunks"]
            execution_trace.append({"agent": "RetrievalAgent", "output": {"retrieved_count": len(chunks)}})

            # Step 3: LLM Drafting
            if simulated_hallucination:
                candidate_response = "Model X is covered by a 3-year warranty. Operating in environments below -20°C voids the warranty."
            else:
                candidate_response = self._draft_candidate_response(query, chunks)
            
            execution_trace.append({"agent": "LLMDraftingEngine", "output": {"candidate_response": candidate_response}})

            # Step 4: Evidence Mapping
            ev_req = self.evidence_agent.format_jsonrpc_request("evidence_align", {
                "retrieved_chunks": chunks,
                "candidate_response": candidate_response
            }, 3)
            ev_res = self.evidence_agent.process(ev_req)
            claim_evidence_map = ev_res["result"]["claim_evidence_map"]
            execution_trace.append({"agent": "EvidenceAgent", "output": ev_res["result"]})

            # Step 5: Fact Checking (NLI)
            fc_req = self.fact_checker.format_jsonrpc_request("fact_check", {
                "claim_evidence_map": claim_evidence_map
            }, 4)
            fc_res = self.fact_checker.process(fc_req)
            verified_claims = fc_res["result"]["verified_claims"]
            execution_trace.append({"agent": "FactCheckerAgent", "output": fc_res["result"]})

            # Step 6: Contradiction Detection
            cd_req = self.contradiction_detector.format_jsonrpc_request("detect_contradictions", {
                "verified_claims": verified_claims
            }, 5)
            cd_res = self.contradiction_detector.process(cd_req)
            has_contradiction = cd_res["result"]["has_contradiction"]
            execution_trace.append({"agent": "ContradictionDetectorAgent", "output": cd_res["result"]})

            # Step 7: Citation Validation
            cv_req = self.citation_validator.format_jsonrpc_request("validate_citations", {
                "verified_claims": verified_claims,
                "retrieved_chunks": chunks
            }, 6)
            cv_res = self.citation_validator.process(cv_req)
            all_citations_valid = cv_res["result"]["all_citations_valid"]
            citation_accuracy = cv_res["result"]["citation_accuracy"]
            execution_trace.append({"agent": "CitationValidatorAgent", "output": cv_res["result"]})

            # Step 8: Confidence Scoring
            score_req = self.scorer.format_jsonrpc_request("score_confidence", {
                "query": query,
                "retrieved_chunks": chunks,
                "verified_claims": verified_claims,
                "citation_accuracy": citation_accuracy
            }, 7)
            score_res = self.scorer.process(score_req)
            score_data = score_res["result"]
            composite_score = score_data["composite_confidence_score"]
            confidence_level = score_data["confidence_level"]
            execution_trace.append({"agent": "ConfidenceScorerAgent", "output": score_data})

            # Check if validation passed
            if confidence_level in ["HIGH_CONFIDENCE", "MEDIUM_CONFIDENCE"] and not has_contradiction:
                self.logger.info("Validation passed. Formulating final response.")
                
                # Filter out any neutral or contradicted sentences in the final response
                valid_claims = [c["claim"] for c in verified_claims if c["status"] == "ENTAILED"]
                final_answer = " ".join(valid_claims)
                
                return {
                    "status": "APPROVED",
                    "query": query,
                    "final_response": final_answer,
                    "confidence_score": composite_score,
                    "confidence_level": confidence_level,
                    "retries": retry_count,
                    "trace": execution_trace
                }

            # Self-Correcting Loop Trigger
            self.logger.warning(f"Confidence score {composite_score:.3f} below threshold or contradictions found. Retrying...")
            retry_count += 1
            if retry_count <= config.max_retry_depth:
                # Query Reformulation logic
                current_query = f"{query} operational limitations specifications detailed"
            
        # If we reached here, retries have been exhausted
        self.logger.error("Maximum retry depth exceeded. Safely abstaining from answering.")
        return {
            "status": "REFUSED",
            "query": query,
            "final_response": "Sufficient verified evidence is unavailable in the database to answer this query safely.",
            "confidence_score": composite_score,
            "confidence_level": "REFUSE_TO_ANSWER",
            "retries": retry_count - 1,
            "trace": execution_trace
        }
