"""False accepts and false rejects of the fact checker on eval/claims.json. Run: python -m eval.run_eval

The 40 pairs are hand-written for this repository, so they show which kinds of error the checker
makes. They do not estimate how often those errors happen in real use.
"""
import json
import logging
from collections import Counter
from pathlib import Path

from src.agents.specialized import FactCheckerAgent


def main() -> dict:
    logging.disable(logging.CRITICAL)
    agent, errors = FactCheckerAgent(), {"false_accept": Counter(), "false_reject": Counter()}
    pairs = json.loads((Path(__file__).parent / "claims.json").read_text(encoding="utf-8"))
    for source, claim, supported, kind in pairs:
        message = {"id": 1, "params": {"claim_evidence_map": {claim: {"chunk": {"chunk_id": "c", "text": source}}}}}
        accepted = agent.process(message)["result"]["verified_claims"][0]["status"] == "ENTAILED"
        if accepted and not supported:
            errors["false_accept"][kind] += 1
        if supported and not accepted:
            errors["false_reject"][kind] += 1
    true_total = sum(1 for p in pairs if p[2])
    for name, total in (("false_accept", len(pairs) - true_total), ("false_reject", true_total)):
        print(f"{name}: {sum(errors[name].values())}/{total} {dict(errors[name])}")
    return errors


if __name__ == "__main__":
    main()
