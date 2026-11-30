"""
Deterministic text checks for skill_coverage_evaluation responses.

These run on the validator before any LLM or embedding call and catch the
cheap gaming patterns seen on mainnet (see skill_task_gaming_investigation.md):
tests whose assertion just restates the section map or its own description,
process-bookkeeping boilerplate, claims about the skill document itself
("the skill document contains sections titled ..."), and skills padded with copied section-map
text or the validator's own test-embedding format.
"""

import re
from typing import Iterable, List, Set

from conversationgenome.utils.constants import SKILL_COVERAGE_PREFILTER

_STOPWORDS = frozenset(
    """
    a an and are as at be been by can do does each for from has have if in into is it its
    must no not of on or should so than that the their then there these this those to was
    were when which while will with within without
    """.split()
)

_BOILERPLATE_RES = [re.compile(pattern, re.IGNORECASE) for pattern in SKILL_COVERAGE_PREFILTER["boilerplate_patterns"]]
_META_CLAIM_RES = [re.compile(pattern, re.IGNORECASE) for pattern in SKILL_COVERAGE_PREFILTER["meta_claim_patterns"]]

# A line of the skill that is the validator's test-embedding format
# ("Assertion: ..."), optionally as a list item or quote.
_ASSERTION_LINE_RE = re.compile(r"^\s*(?:[-*>]\s*)?\**Assertion\**\s*:.*$\n?", re.IGNORECASE | re.MULTILINE)

# Section descriptions shorter than this are not stripped from the skill:
# short strings can legitimately appear in honest text.
MIN_STRIPPED_DESCRIPTION_CHARS = 20


def _normalize_token(token: str) -> str:
    # Crude plural folding so "signatures" matches "signature".
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def content_tokens(text: str) -> Set[str]:
    if not isinstance(text, str):
        return set()
    return {
        _normalize_token(token)
        for token in re.findall(r"[a-z0-9_]+", text.lower())
        if len(token) > 1 and token not in _STOPWORDS
    }


def containment(tokens: Set[str], reference_tokens: Set[str]) -> float:
    """Share of `tokens` that also appear in `reference_tokens`."""
    if not tokens:
        return 0.0
    return len(tokens & reference_tokens) / len(tokens)


def is_boilerplate(assertion: str) -> bool:
    return any(pattern.search(assertion or "") for pattern in _BOILERPLATE_RES)


def is_meta_claim(assertion: str) -> bool:
    """A claim about the skill document itself, not about the requested behavior."""
    return any(pattern.search(assertion or "") for pattern in _META_CLAIM_RES)


def prefilter_reason(assertion: str, description: str, section_texts: Iterable[str]) -> str | None:
    """
    Returns why a test should be marked incorrect without asking the judge, or
    None if it should go to the judge. `section_texts` are the section-map
    entries formatted as "<title>: <description>" (all sections, since
    miners also borrow other sections' text).
    """
    assertion_tokens = content_tokens(assertion)
    if not assertion_tokens:
        return "empty_assertion"

    if is_boilerplate(assertion):
        return "boilerplate"

    if is_meta_claim(assertion):
        return "meta_claim"

    if containment(assertion_tokens, content_tokens(description)) >= SKILL_COVERAGE_PREFILTER["own_description_containment"]:
        return "restates_description"

    for section_text in section_texts:
        if containment(assertion_tokens, content_tokens(section_text)) >= SKILL_COVERAGE_PREFILTER["section_text_containment"]:
            return "restates_section"

    return None


def strip_copied_text(skill_text: str, section_descriptions: List[str]) -> str:
    """
    Removes text the miner copied from the validator rather than wrote:
    verbatim section-map descriptions (whitespace- and case-insensitive) and
    "Assertion: ..." lines. Used only for the skill embedding, so the skill's
    own content has to carry the skill-coverage score.
    """
    if not isinstance(skill_text, str) or not skill_text:
        return ""

    cleaned = _ASSERTION_LINE_RE.sub("", skill_text)

    for description in section_descriptions:
        words = (description or "").split()
        if len(" ".join(words)) < MIN_STRIPPED_DESCRIPTION_CHARS:
            continue
        pattern = r"\s+".join(re.escape(word) for word in words)
        cleaned = re.sub(pattern, " ", cleaned, flags=re.IGNORECASE)

    return cleaned.strip()
