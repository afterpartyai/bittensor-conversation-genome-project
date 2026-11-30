from typing import Literal

TaskType = Literal["conversation_tagging", "webpage_metadata_generation", "survey_tagging", "skill_generation", "skill_coverage_evaluation"]
ScoringMechanismType = Literal["ground_truth_tag_similarity_scoring", "skill_coverage_scoring"]
PENALTIES = {
    "no_both_tags": {
        "penalty": 0.9,
    },
    "all_junk_tags": {
        "threshold": 0.2,
        "penalty": 0.5,
    },
    "too_few_tags": {
        "threshold": 2,
        "penalty": 0.2,
    },
    "num_unique_tags": {
        "less_than_1": {
            "penalty": 0.85,
        },
        "less_than_2": {
            "penalty": 0.9,
        },
        "less_than_3": {
            "penalty": 0.95,
        },
    },
    # skill_coverage_evaluation penalties
    # No scored section got a judged-correct test: score is zeroed.
    "no_sections_addressed": {
        "penalty": 0.0,
    },
    "too_few_tests": {
        "threshold": 5,
        "penalty": 0.5,
    },
    "near_duplicate_tests": {
        "threshold": 0.95,
        "penalty": 0.5,
    },
    "low_assertion_accuracy": {
        "threshold": 0.5,
        "penalty": 0.7,
    },
    # threshold = max tests per section that get embedded/judged and count
    # towards scoring; also the count above which a section is "flooded".
    "test_flooding": {
        "threshold": 6,
        "penalty": 0.6,
    },
}

# skill_coverage_evaluation: deterministic pre-filter applied before the LLM
# judge. A test caught here is marked judged_correct=False without being sent
# to the judge. Thresholds are token-containment ratios: the share of the
# assertion's content words that also appear in the reference text.
SKILL_COVERAGE_PREFILTER = {
    # Assertion restates a section-map entry ("<title>: <description>").
    "section_text_containment": 0.6,
    # Assertion restates the test's own description.
    "own_description_containment": 0.8,
    # Process-bookkeeping boilerplate invented to be trivially "verifiable"
    # against the miner's own document, regardless of the requested domain.
    "boilerplate_patterns": [
        r"\b(?:DONE|SKIPPED):[A-Za-z0-9_]+",
        r"\bstatus[- ]string\b",
        r"\bperforms exactly \d+ checks?\b",
        r"\binput presence\b.*\boutput recording\b",
    ],
    # Claims about the skill document itself (its headings, sections, what it
    # "contains"/"defines") rather than about the requested behavior. Trivially
    # true for the miner who wrote the document. Seen on mainnet 2026-11-29.
    "meta_claim_patterns": [
        r"\b(?:the\s+)?skill(?:\s+document)?\s+(?:contains|defines|states|specifies|includes|lists|describes|documents|says)\b",
        r"\bsections?\s+titled\b",
        r"\bcontains\s+the\s+headings?\b",
        r"\bheadings?\s+\"",
        r"\bbelongs\s+to\s+the\s+\"[^\"]+\"\s+section\b",
        r"\bsection\s+is\s+part\s+of\s+the\s+skill\b",
        r"\bthe\s+\"[^\"]+\"\s+section\s+(?:requires|states|says|specifies)\b",
        r"\bunder\s+\"[^\"]+\",?\s+the\s+skill\b",
    ],
}

# Tag tasks: a tag joined from several concepts ("x and y") is split into its
# parts and scored as the weakest part, so combining ground-truth concepts
# no longer lands closer to the ground-truth centroid than either part alone.
COMPOUND_TAG_SPLIT_PATTERN = r"\s+(?:and|&|\+)\s+|\s*&\s*|\s*/\s*"
