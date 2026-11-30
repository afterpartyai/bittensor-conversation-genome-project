"""
Builds the `score` object attached to each miner upload (PUT
/api/v1/conversation/record/{c_guid}, inside `data`, next to `result` and
`task`).

Rules (from the validator -> API score spec):
  1. Scores are matched to uploads by hotkey, never by position: evaluate()
     returns one entry per response, but uploads skip responses with an empty
     cgp_output or a failed format_results.
  2. Only miner uploads carry a score.
  3. A response that evaluate() failed on gets no score (rather than zeros).
  4. Numbers only, no vectors.
"""

import math
from typing import Dict, Iterable, List

SCORE_SCHEMA_VERSION = 1
_FLOAT_DIGITS = 6


def _number(value) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    if math.isnan(number) or math.isinf(number):
        return 0.0
    return round(number, _FLOAT_DIGITS)


def _clean_components(components: dict) -> dict:
    cleaned = {}
    for key, value in (components or {}).items():
        if isinstance(value, dict):
            cleaned[key] = {str(k): _number(v) for k, v in value.items()}
        elif isinstance(value, bool):
            cleaned[key] = int(value)
        elif isinstance(value, int):
            cleaned[key] = value
        else:
            cleaned[key] = _number(value)
    return cleaned


def build_score_payloads(final_scores: Iterable[dict]) -> Dict[str, dict]:
    """
    Returns {hotkey: score_object} for every response the scoring mechanism
    actually scored. Entries without "scored": True (failed scoring, no
    output) are left out, as are hotkeys that appear more than once, since
    their score can't be attributed to a single upload.
    """
    scored = [entry for entry in (final_scores or []) if isinstance(entry, dict) and entry.get("scored") and entry.get("hotkey")]

    hotkey_counts: Dict[str, int] = {}
    for entry in scored:
        hotkey_counts[entry["hotkey"]] = hotkey_counts.get(entry["hotkey"], 0) + 1
    scored = [entry for entry in scored if hotkey_counts[entry["hotkey"]] == 1]

    # Competition ranking: 1 = best, ties share a rank.
    ordered = sorted((_number(entry.get("final_miner_score")) for entry in scored), reverse=True)
    rank_of = {}
    for position, value in enumerate(ordered, start=1):
        rank_of.setdefault(value, position)

    payloads = {}
    for entry in scored:
        final_miner_score = _number(entry.get("final_miner_score"))
        payloads[entry["hotkey"]] = {
            "schema_version": SCORE_SCHEMA_VERSION,
            "scoring_mechanism": entry.get("scoring_mechanism"),
            "final_miner_score": final_miner_score,
            "adjusted_score": _number(entry.get("adjustedScore")),
            "penalties": [str(penalty) for penalty in (entry.get("penalties") or [])],
            "rank": rank_of[final_miner_score],
            "responses": len(scored),
            "components": _clean_components(entry.get("components")),
        }
    return payloads


def attach_scores(pending_uploads: List[dict], task_id: str, final_scores: Iterable[dict]) -> int:
    """
    Adds `data["score"]` to this task's miner uploads in `pending_uploads`,
    matched by hotkey. Returns how many uploads got a score.
    """
    payloads = build_score_payloads(final_scores)
    attached = 0
    for upload in pending_uploads:
        if upload.get("neuron_type") != "miner" or upload.get("task_id") != task_id:
            continue
        payload = payloads.get(upload.get("hotkey"))
        if payload is None or not isinstance(upload.get("data"), dict):
            continue
        upload["data"]["score"] = payload
        attached += 1
    return attached
