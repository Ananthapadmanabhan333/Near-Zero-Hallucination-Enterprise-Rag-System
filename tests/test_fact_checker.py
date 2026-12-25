import pytest
from src.agents.orchestrator import MultiAgentOrchestrator
from src.agents.specialized import CitationValidatorAgent, EvidenceAgent, FactCheckerAgent, RetrievalAgent
from src.core.retrieval import HybridRetrievalCore

WARRANTY = "The warranty covers the battery for 24 months from the date of purchase."


def check(source, claim):
    chunk = {"chunk_id": "c1", "text": source}
    out = FactCheckerAgent().process({"id": 1, "params": {"claim_evidence_map": {claim: {"chunk": chunk}}}})
    return out["result"]["verified_claims"][0]


@pytest.mark.parametrize("source,claim", [
    (WARRANTY, WARRANTY),
    (WARRANTY, "The warranty covers the battery for two years."),
    ("Operating below -20C voids the warranty.", "Operating below -20°C voids the warranty."),
    ("The office opens at 9 on weekdays. Parking is not provided.", "The office opens at 9 on weekdays."),
])
def test_supported_claims_are_accepted(source, claim):
    assert check(source, claim)["status"] == "ENTAILED"


@pytest.mark.parametrize("claim", [
    WARRANTY.replace("24", "36"), WARRANTY.replace("months", "days"), WARRANTY.replace("battery", "screen"),
])
def test_one_wrong_detail_is_not_accepted(claim):
    assert check(WARRANTY, claim)["status"] != "ENTAILED"


def test_swapped_roles_are_not_accepted():
    result = check("The nurse must alert the doctor.", "The doctor must alert the nurse.")
    assert result["status"] != "ENTAILED"


def test_not_inside_another_word_is_not_a_negation():
    source = "The plan includes another device at no extra cost."
    assert check(source, source)["status"] == "ENTAILED"
    assert check(source, "The plan includes a second device at no extra cost.")["status"] != "CONTRADICTED"


@pytest.mark.parametrize("source,claim", [
    ("The warranty covers water damage.", "The warranty does not cover water damage."),
    ("The licence is no longer valid.", "The licence is valid."),
    ("Refunds can't be issued after 30 days.", "Refunds can be issued after 30 days."),
])
def test_real_negation_is_a_contradiction(source, claim):
    assert check(source, claim)["status"] == "CONTRADICTED"


def test_rejected_claims_get_no_support_score_and_a_reason():
    result = check(WARRANTY, WARRANTY.replace("24", "36"))
    assert result["probability"] == 0.0
    assert "36" in result["reason"]


def test_citation_is_valid_only_for_a_supported_claim():
    chunk = {"chunk_id": "c1", "text": WARRANTY}
    wrong = check(WARRANTY, WARRANTY.replace("24", "36"))
    out = CitationValidatorAgent().process({"id": 1, "params": {"verified_claims": [wrong], "retrieved_chunks": [chunk]}})
    assert out["result"]["all_citations_valid"] is False


def test_decimal_numbers_do_not_split_claims():
    out = EvidenceAgent().process({"id": 1, "params": {"retrieved_chunks": [], "candidate_response": "It runs for 2.5 hours. It is quiet."}})
    assert out["result"]["claims"] == ["It runs for 2.5 hours.", "It is quiet."]


def test_pipeline_answers_known_facts_and_refuses_unknown_ones():
    core = HybridRetrievalCore()
    core.add_chunks([{"chunk_id": "a", "doc_id": "a", "text": "The warranty period for Model X is 36 months under nominal operation."}])
    pipeline = MultiAgentOrchestrator(RetrievalAgent(core))
    known = pipeline.run_query("What is the warranty period for Model X?")
    assert known["status"] == "APPROVED" and "36 months" in known["final_response"]
    assert pipeline.run_query("What is the battery capacity of Model X?")["status"] == "REFUSED"
