"""Strict, rule-based check of one claim against source text.

A claim is supported only if a single source sentence contains all of its numbers and words, in
the same order, with the same negation. Anything else is refused. This rejects true paraphrases
on purpose: here a missed answer costs less than a false one.
"""
import re
from typing import List, NamedTuple, Tuple

SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+")
TOKEN = re.compile(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?|[a-z]+")
IGNORED = {"a", "an", "the", "is", "are", "was", "were", "be", "been", "do", "does", "did", "of"}
NEGATIONS = {"not", "never", "no", "cannot", "without", "neither", "nor"}
NUMBER_WORDS = {word: str(value) for value, word in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve".split())}
# Exact conversions only, so "two years" and "24 months" compare as equal.
UNITS = {"year": (12, "month"), "week": (7, "day")}
RELATED_COVERAGE = 0.6  # share of claim words needed before a mismatch counts as a contradiction


class ClaimCheck(NamedTuple):
    status: str    # ENTAILED, CONTRADICTED or NEUTRAL
    support: float  # 1.0 if every rule passed, otherwise 0.0. Not a probability.
    reason: str


def split_sentences(text: str) -> List[str]:
    return [s.strip() for s in SENTENCE_BOUNDARY.split(text) if s.strip()]


def _is_number(token: str) -> bool:
    return token.lstrip("-")[:1].isdigit()


def _tokens(text: str) -> Tuple[List[str], int]:
    """Returns normalised words and numbers in order, and how many negations were removed."""
    text = text.lower().replace("\u2019", "'").replace("\u00b0", "")
    text = re.sub(r"\bcan't\b", "can not", text)
    text = re.sub(r"\bwon't\b", "will not", text)
    text = re.sub(r"n't\b", " not", text)
    text = text.replace("cannot", "can not").replace("no longer", "not")
    words, negations = [], 0
    for token in TOKEN.findall(text):
        if token in NEGATIONS:
            negations += 1
        elif token not in IGNORED:
            token = NUMBER_WORDS.get(token, token)
            if _is_number(token):
                words.append(f"{float(token.replace(',', '')):g}" if len(token) < 7 else token.replace(",", ""))
            else:
                words.append(token[:-1] if len(token) > 3 and token.endswith("s") and not token.endswith("ss") else token)
    for i in range(1, len(words)):
        if words[i] in UNITS and _is_number(words[i - 1]):
            factor, unit = UNITS[words[i]]
            words[i - 1], words[i] = f"{float(words[i - 1]) * factor:g}", unit
    return words, negations


def _in_order(needle: List[str], haystack: List[str]) -> bool:
    remaining = iter(haystack)
    return all(word in remaining for word in needle)


def check_claim(claim: str, source: str) -> ClaimCheck:
    claim_words, claim_negations = _tokens(claim)
    if not claim_words:
        return ClaimCheck("NEUTRAL", 0.0, "claim has no checkable content")

    best = ClaimCheck("NEUTRAL", 0.0, "no source sentence covers this claim")
    best_coverage = 0.0
    for sentence in split_sentences(source):
        words, negations = _tokens(sentence)
        missing = [w for w in claim_words if w not in words]
        coverage = 1 - len(missing) / len(claim_words)
        same_negation = (claim_negations % 2) == (negations % 2)
        if not missing and same_negation and _in_order(claim_words, words):
            return ClaimCheck("ENTAILED", 1.0, "all words, numbers and order match one source sentence")
        if coverage < RELATED_COVERAGE or coverage <= best_coverage:
            continue
        best_coverage = coverage
        wrong_numbers = [w for w in missing if _is_number(w)]
        if not same_negation:
            best = ClaimCheck("CONTRADICTED", 0.0, "claim and source differ in negation")
        elif wrong_numbers and any(_is_number(w) for w in words):
            best = ClaimCheck("CONTRADICTED", 0.0, f"number not in source: {', '.join(wrong_numbers)}")
        elif missing:
            best = ClaimCheck("NEUTRAL", 0.0, f"not in source: {', '.join(missing)}")
        else:
            best = ClaimCheck("NEUTRAL", 0.0, "same words in a different order")
    return best
