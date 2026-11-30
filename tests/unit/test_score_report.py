from conversationgenome.validator.score_report import attach_scores, build_score_payloads


def _entry(hotkey, final, adjusted=None, penalties=None, components=None, scored=True):
    entry = {"hotkey": hotkey, "uuid": f"u-{hotkey}", "final_miner_score": final, "adjustedScore": adjusted if adjusted is not None else final}
    if scored:
        entry.update({
            "scored": True,
            "scoring_mechanism": "skill_coverage_scoring",
            "penalties": penalties or [],
            "components": components or {},
        })
    return entry


def test_build_payloads_shape_and_ranking():
    payloads = build_score_payloads([
        _entry("a", 0.5),
        _entry("b", 0.9, adjusted=0.95, penalties=["near_duplicate_tests"]),
        _entry("c", 0.5),
        _entry("d", 0.1),
    ])

    assert payloads["b"] == {
        "schema_version": 1,
        "scoring_mechanism": "skill_coverage_scoring",
        "final_miner_score": 0.9,
        "adjusted_score": 0.95,
        "penalties": ["near_duplicate_tests"],
        "rank": 1,
        "responses": 4,
        "components": {},
    }
    # Ties share a rank; the next rank skips (competition ranking).
    assert payloads["a"]["rank"] == payloads["c"]["rank"] == 2
    assert payloads["d"]["rank"] == 4


def test_build_payloads_omits_unscored_and_ambiguous_entries():
    payloads = build_score_payloads([
        _entry("failed", 0.0, scored=False),  # scoring raised / no output
        _entry("dup", 0.4),
        _entry("dup", 0.6),
        _entry("ok", 0.7),
        "not-a-dict",
    ])
    assert set(payloads) == {"ok"}
    assert payloads["ok"]["responses"] == 1


def test_build_payloads_numbers_only():
    import numpy as np

    payloads = build_score_payloads([_entry(
        "a", np.float64(0.123456789), adjusted=float("nan"),
        components={"section_scores": {"s1": np.float32(0.5)}, "tests_total": 18, "skill_coverage": np.float64(0.25)},
    )])
    payload = payloads["a"]
    assert payload["final_miner_score"] == 0.123457
    assert payload["adjusted_score"] == 0.0
    assert payload["components"] == {"section_scores": {"s1": 0.5}, "tests_total": 18, "skill_coverage": 0.25}
    assert type(payload["final_miner_score"]) is float
    assert type(payload["components"]["section_scores"]["s1"]) is float


def test_attach_scores_matches_by_hotkey_not_position():
    uploads = [
        {"hotkey": "validator-hk", "neuron_type": "validator", "task_id": None, "data": {"tags": []}},
        # Only b and a uploaded (in that order); c had no output so no upload.
        {"hotkey": "b", "neuron_type": "miner", "task_id": "task-1", "data": {"result": {}, "task": {}}},
        {"hotkey": "a", "neuron_type": "miner", "task_id": "task-1", "data": {"result": {}, "task": {}}},
        # Same hotkey, different task: must not receive this task's score.
        {"hotkey": "a", "neuron_type": "miner", "task_id": "task-2", "data": {"result": {}, "task": {}}},
    ]
    final_scores = [_entry("a", 0.2), _entry("b", 0.8), _entry("c", 0.0)]

    attached = attach_scores(uploads, "task-1", final_scores)

    assert attached == 2
    assert "score" not in uploads[0]["data"]
    assert uploads[1]["data"]["score"]["final_miner_score"] == 0.8
    assert uploads[2]["data"]["score"]["final_miner_score"] == 0.2
    assert "score" not in uploads[3]["data"]


def test_attach_scores_skips_responses_without_a_score():
    uploads = [{"hotkey": "a", "neuron_type": "miner", "task_id": "t", "data": {"result": {}, "task": {}}}]
    assert attach_scores(uploads, "t", [_entry("a", 0.0, scored=False)]) == 0
    assert "score" not in uploads[0]["data"]
