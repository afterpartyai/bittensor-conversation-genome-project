from unittest.mock import AsyncMock
from unittest.mock import MagicMock
from unittest.mock import patch

import pytest

from conversationgenome.base.validator import BaseValidatorNeuron
from tests.mocks.MockTaskBundle import MockTask
from tests.mocks.MockTaskBundle import MockTaskBundle


@pytest.mark.asyncio
async def test_forward_returns_false_if_not_enough_tasks(bare_validator, fake_libs, monkeypatch):
    validator = bare_validator
    validator.config.neuron.sample_size = 3
    validator.metagraph.n.item.return_value = 3
    fake_libs["vl"].reserve_task_bundle = AsyncMock(return_value=None)
    result = await validator.forward()
    assert result is False


@pytest.mark.asyncio
@patch("conversationgenome.api.ApiLib.c.get")
async def test_forward_respects_max_convo_lines(mock_config_get, bare_validator, fake_libs):
    # Override config values via config mock
    override_config = {
        ("validator", "minimum_number_of_tasks"): 10,
        ("validator", "max_convo_lines"): 2,  # Added this key for max_convo_lines
    }

    def config_side_effect(section, key, default=None):
        return override_config.get((section, key), default)

    mock_config_get.side_effect = config_side_effect

    validator = bare_validator
    validator.config.neuron.sample_size = 3
    validator.metagraph.n.item.return_value = 3

    async def reserve_task_bundle_side_effect(netuid=None):
        bundle = MockTaskBundle(num_tasks=override_config[("validator", "max_convo_lines")])
        max_lines = override_config[("validator", "max_convo_lines")]
        bundle.input.data.lines = bundle.input.data.lines[:max_lines]
        return bundle

    fake_libs["vl"].reserve_task_bundle = AsyncMock(side_effect=reserve_task_bundle_side_effect)
    fake_libs["vl"].put_task = AsyncMock()

    class DummyResponse:
        def __init__(self, hotkey):
            self.dendrite = MagicMock()
            self.dendrite.status_code = 200
            self.axon = MagicMock()
            self.axon.hotkey = hotkey
            self.cgp_output = [
                {
                    "result": "ok",
                    "hotkey": hotkey,
                    "adjustedScore": 1.0,
                    "final_miner_score": 1.0,
                    "tags": ["tag1", "tag2"],
                }
            ]

    validator.dendrite.forward = AsyncMock(side_effect=lambda axons, *_, **__: [DummyResponse(axon.hotkey) for axon in axons])
    result = await validator.forward(test_mode=True)
    assert result is True


@pytest.mark.asyncio
async def test_forward_handles_exception(bare_validator, fake_libs, monkeypatch):
    validator = bare_validator
    validator.config.neuron.sample_size = 3
    validator.metagraph.n.item.return_value = 3
    fake_libs["vl"].reserve_task_bundle = AsyncMock(side_effect=Exception("fail"))
    result = await validator.forward()
    assert result is False


@pytest.mark.asyncio
async def test_forward_returns_false_if_not_enough_tasks(bare_validator, fake_libs, monkeypatch):
    validator = bare_validator
    validator.config.neuron.sample_size = 3
    validator.metagraph.n.item.return_value = 3
    fake_libs["vl"].reserve_task_bundle = AsyncMock(return_value=None)
    result = await validator.forward()
    assert result is False


@pytest.mark.asyncio
async def test_forward_returns_true_with_enough_tasks(bare_validator, fake_libs, monkeypatch):
    validator = bare_validator
    validator.config.neuron.sample_size = 3
    validator.metagraph.n.item.return_value = 3

    task_bundle_guid = "guid"

    # Mock TaskBundle and its methods
    bundle = MockTaskBundle(num_tasks=5)
    bundle.to_mining_tasks = MagicMock(
        return_value=[MagicMock(bundle_guid=task_bundle_guid, guid="task_guid", input=MagicMock(data=MagicMock(window_idx=0)), type="type") for _ in range(10)]
    )
    bundle.input.metadata.model_dump = MagicMock(return_value={})
    bundle.format_results = AsyncMock(side_effect=lambda x: x)
    bundle.generate_result_logs = MagicMock(return_value="result_logs")
    bundle.evaluate = AsyncMock(return_value=([{"hotkey": "hk", "adjustedScore": 1.0, "final_miner_score": 1.0}], [1.0]))

    fake_libs["vl"].reserve_task_bundle = AsyncMock(return_value=bundle)
    fake_libs["vl"].put_task = AsyncMock()

    class DummyResponse:
        def __init__(self, hotkey):
            self.dendrite = MagicMock()
            self.dendrite.status_code = 200
            self.axon = MagicMock()
            self.axon.hotkey = hotkey
            self.cgp_output = [
                {
                    "result": "ok",
                    "hotkey": hotkey,
                    "adjustedScore": 1.0,
                    "final_miner_score": 1.0,
                    "tags": ["tag1", "tag2"],
                }
            ]

    validator.dendrite.forward = AsyncMock(side_effect=lambda axons, *_, **__: [DummyResponse(axon.hotkey) for axon in axons])
    validator.metagraph.hotkeys = ["hk"]
    validator.update_scores = MagicMock()

    result = await validator.forward(test_mode=True)
    assert result is True


@pytest.mark.asyncio
async def test_forward_handles_no_miners(bare_validator, fake_libs, monkeypatch):
    validator = bare_validator
    validator.config.neuron.sample_size = 3
    validator.metagraph.n.item.return_value = 3

    task_bundle_guid = "guid"

    bundle = MockTaskBundle(guid=task_bundle_guid, num_tasks=5)
    bundle.to_mining_tasks = MagicMock(
        return_value=[MagicMock(bundle_guid=task_bundle_guid, guid="task_guid", input=MagicMock(data=MagicMock(window_idx=0)), type="type") for _ in range(10)]
    )
    bundle.input.metadata.model_dump = MagicMock(return_value={})
    bundle.format_results = AsyncMock(side_effect=lambda x: x)
    bundle.generate_result_logs = MagicMock(return_value="result_logs")
    bundle.evaluate = AsyncMock(return_value=([{"hotkey": "hk", "adjustedScore": 1.0, "final_miner_score": 1.0}], [1.0]))

    fake_libs["vl"].reserve_task_bundle = AsyncMock(return_value=bundle)
    fake_libs["vl"].put_task = AsyncMock()

    # Patch get_random_uids to return empty list
    monkeypatch.setattr("conversationgenome.utils.uids.get_random_uids", lambda *args, **kwargs: [])

    validator.dendrite.forward = AsyncMock()
    validator.metagraph.hotkeys = ["hk"]
    validator.update_scores = MagicMock()

    result = await validator.forward(test_mode=True)
    assert result is None


@pytest.mark.asyncio
async def test_forward_handles_exception(bare_validator, fake_libs, monkeypatch):
    validator = bare_validator
    validator.config.neuron.sample_size = 3
    validator.metagraph.n.item.return_value = 3
    fake_libs["vl"].reserve_task_bundle = AsyncMock(side_effect=Exception("fail"))
    result = await validator.forward()
    assert result is False


@pytest.mark.asyncio
async def test_forward_retries_on_status_code(bare_validator, fake_libs, monkeypatch):
    validator = bare_validator
    validator.config.neuron.sample_size = 3
    validator.metagraph.n.item.return_value = 3

    bundle = MockTaskBundle(num_tasks=5)
    bundle.to_mining_tasks = MagicMock(
        return_value=[MagicMock(bundle_guid="guid", guid="task_guid", input=MagicMock(data=MagicMock(window_idx=0)), type="type") for _ in range(10)]
    )
    bundle.input.metadata.model_dump = MagicMock(return_value={})
    bundle.format_results = AsyncMock(side_effect=lambda x: x)
    bundle.generate_result_logs = MagicMock(return_value="result_logs")
    bundle.evaluate = AsyncMock(return_value=([{"hotkey": "hk", "adjustedScore": 1.0, "final_miner_score": 1.0}], [1.0]))

    fake_libs["vl"].reserve_task_bundle = AsyncMock(return_value=bundle)
    fake_libs["vl"].put_task = AsyncMock()

    class DummyResponse:
        def __init__(self, hotkey, status_code):
            self.dendrite = MagicMock()
            self.dendrite.status_code = status_code
            self.axon = MagicMock()
            self.axon.hotkey = hotkey
            self.cgp_output = [
                {
                    "result": "ok",
                    "hotkey": hotkey,
                    "adjustedScore": 1.0,
                    "final_miner_score": 1.0,
                    "tags": ["tag1", "tag2"],
                }
            ]

    # First call returns status_code 408 (should trigger retry), second call returns 200
    responses = [DummyResponse("hk", 408), DummyResponse("hk", 200), DummyResponse("hk", 200)]
    retry_responses = [DummyResponse("hk", 200)]

    validator.dendrite.forward = AsyncMock(side_effect=[responses, retry_responses])
    validator.metagraph.hotkeys = ["hk"]
    validator.update_scores = MagicMock()

    monkeypatch.setattr("conversationgenome.utils.uids.get_random_uids", lambda self, k: [0, 1, 2])
    validator.metagraph.axons = [MagicMock(hotkey="hk") for _ in range(3)]

    result = await validator.forward(test_mode=True)
    assert result is True


# ─── forced bulk refresh at start of forward ─────────────────────────

@pytest.mark.asyncio
async def test_forward_does_not_force_commitment_refresh(bare_validator, fake_libs, monkeypatch):
    """forward() must NOT call refresh_miner_endpoints itself.

    Refresh happens in resync_metagraph (periodic, debounced) and in
    _refresh_commitment_for_uid (on per-UID errors). Forcing refresh every
    forward stalls the async loop for validators on slow chain endpoints,
    causing en-masse dendrite timeouts (observed in production on
    operators using public finney).
    """
    validator = bare_validator
    validator.config.neuron.sample_size = 3
    validator.metagraph.n.item.return_value = 3

    fake_libs["vl"].reserve_task_bundle = AsyncMock(return_value=None)
    validator.refresh_miner_endpoints = MagicMock()

    await validator.forward(test_mode=True)

    validator.refresh_miner_endpoints.assert_not_called()


def test_init_refreshes_commitments_once_at_startup(monkeypatch):
    """Validator.__init__ must perform a one-shot bulk commitment refresh
    so committed_endpoints is populated before the first forward(). Without
    this, fresh boots wait a full epoch before the periodic resync fires,
    leaving every commitment miner unreachable."""
    import neurons.validator as validator_module
    from conversationgenome.base.validator import BaseValidatorNeuron

    # Skip the heavy parent init.
    monkeypatch.setattr(BaseValidatorNeuron, "__init__", lambda self, config=None: None)
    monkeypatch.setattr(validator_module.c, "get", lambda *_a, **_k: "00" * 32)
    monkeypatch.setattr(validator_module.c, "set", lambda *_a, **_k: None)

    instance = validator_module.Validator.__new__(validator_module.Validator)
    instance.config = type("C", (), {"netuid": 33, "neuron": type("N", (), {"sample_size": 6})()})()
    instance.load_state = lambda: None
    instance.refresh_miner_endpoints = MagicMock()

    validator_module.Validator.__init__(instance)

    instance.refresh_miner_endpoints.assert_called_once_with(force=True)


def test_refresh_miner_endpoints_force_bypasses_debounce(bare_validator, monkeypatch):
    """refresh_miner_endpoints(force=True) must bypass the 5-min debounce."""
    import time as _time

    v = bare_validator
    v._last_commitment_refresh = _time.time()  # "just refreshed"
    v._commitment_cache = {}
    v.committed_endpoints = {}
    v.metagraph.hotkeys = ["hk0"]
    v.subtensor = MagicMock()

    # COMMITMENT_PRIVATE_KEY must be set or refresh exits early.
    monkeypatch.setattr(
        "conversationgenome.base.validator.c.get",
        lambda section, key, default=None: "00" * 32 if key == "COMMITMENT_PRIVATE_KEY" else default,
    )

    captured = {"called": False}

    def fake_read_all(*a, **kw):
        captured["called"] = True
        return {}, {}

    monkeypatch.setattr(
        "conversationgenome.commitment.commitment.read_all_commitments",
        fake_read_all,
    )

    # Without force, debounce should skip (read_all_commitments not called)
    v.refresh_miner_endpoints()
    assert captured["called"] is False, "debounce should skip without force"

    # With force, debounce is bypassed
    v.refresh_miner_endpoints(force=True)
    assert captured["called"] is True, "force=True must bypass the debounce"


# ─── refresh-on-any-error / retry-only-on-subset ──────────────────────
#
# Pin the policy added in neurons/validator.py forward():
#   refresh:  any non-success outcome (non-200, missing payload, or None)
#   retry:    only {408, 422, 503, None}
# These tests lock both axes down so a future drift in the retry list
# doesn't silently re-open the leak/miss patterns.

def _dummy_response(hotkey, status_code, with_output=True):
    r = MagicMock()
    r.dendrite = MagicMock()
    r.dendrite.status_code = status_code
    r.axon = MagicMock()
    r.axon.hotkey = hotkey
    r.cgp_output = (
        [{"result": "ok", "hotkey": hotkey, "adjustedScore": 1.0, "final_miner_score": 1.0, "tags": ["t"]}]
        if with_output else None
    )
    return r


def _setup_forward(validator, fake_libs, monkeypatch, response_for_uid, retry_response_for_uid=None):
    """Wire up the minimum scaffolding needed to drive forward() once over 3 UIDs."""
    validator.config.neuron.sample_size = 3
    validator.metagraph.n.item.return_value = 3

    bundle = MockTaskBundle(num_tasks=5)
    bundle.to_mining_tasks = MagicMock(
        return_value=[MagicMock(bundle_guid=bundle.guid, guid=f"task_guid_{i}",
                                input=MagicMock(data=MagicMock(window_idx=0)), type="type")
                      for i in range(10)]
    )
    bundle.input.metadata.model_dump = MagicMock(return_value={})
    bundle.format_results = AsyncMock(side_effect=lambda x: x)
    bundle.generate_result_logs = MagicMock(return_value="result_logs")
    bundle.evaluate = AsyncMock(return_value=([{"hotkey": "hk", "adjustedScore": 1.0, "final_miner_score": 1.0}], [1.0]))
    fake_libs["vl"].reserve_task_bundle = AsyncMock(return_value=bundle)
    fake_libs["vl"].put_task = AsyncMock()

    forward_calls = []

    async def fake_forward(axons, *_, **__):
        forward_calls.append(len(axons))
        if len(forward_calls) == 1:
            return [response_for_uid(i) for i in range(len(axons))]
        # retry call
        return [retry_response_for_uid(i) for i in range(len(axons))]

    validator.dendrite.forward = AsyncMock(side_effect=fake_forward)
    validator.metagraph.hotkeys = ["hk0", "hk1", "hk2"]
    validator.metagraph.axons = [MagicMock(hotkey=f"hk{i}") for i in range(3)]
    validator.update_scores = MagicMock()
    monkeypatch.setattr("conversationgenome.utils.uids.get_random_uids", lambda self, k: [0, 1, 2])

    validator._refresh_commitment_for_uid = MagicMock()
    return forward_calls


@pytest.mark.asyncio
async def test_refresh_and_retry_on_status_code_none(bare_validator, fake_libs, monkeypatch):
    """ClientConnectorError-style failures (status_code=None) must refresh AND retry."""
    validator = bare_validator
    calls = _setup_forward(
        validator, fake_libs, monkeypatch,
        response_for_uid=lambda i: _dummy_response(f"hk{i}", None, with_output=False),
        retry_response_for_uid=lambda i: _dummy_response(f"hk{i}", 200, with_output=True),
    )

    await validator.forward(test_mode=True)

    # Refresh fired for each failing UID (3) — possibly multiple times across
    # the forward loop's task iterations, but at least 3.
    refresh_uids = {call.args[0] for call in validator._refresh_commitment_for_uid.call_args_list}
    assert refresh_uids == {0, 1, 2}, f"expected refresh for {{0,1,2}} got {refresh_uids}"

    # Retry actually happened (dendrite.forward called >1 time per task batch).
    assert any(c > 0 for c in calls[1:]), "retry call to dendrite.forward did not happen"


@pytest.mark.asyncio
async def test_refresh_no_retry_on_502(bare_validator, fake_libs, monkeypatch):
    """A 502 must refresh the commitment but NOT retry (server-side error, won't change)."""
    validator = bare_validator
    calls = _setup_forward(
        validator, fake_libs, monkeypatch,
        response_for_uid=lambda i: _dummy_response(f"hk{i}", 502, with_output=False),
        retry_response_for_uid=lambda i: _dummy_response(f"hk{i}", 200, with_output=True),
    )

    await validator.forward(test_mode=True)

    refresh_uids = {call.args[0] for call in validator._refresh_commitment_for_uid.call_args_list}
    assert refresh_uids == {0, 1, 2}

    # Only the initial batch calls — no retry batch. Each per-task forward
    # call counts in `calls`; with no retries we should see no element of
    # `calls` that comes AFTER an initial batch for the same task.
    # Simpler invariant: total dendrite.forward calls == number of tasks
    # (each task calls forward exactly once when there is no retry).
    task_count = validator.dendrite.forward.await_count
    assert task_count > 0 and len(calls) == task_count, \
        f"expected one forward per task and no retries, got calls={calls}"


@pytest.mark.asyncio
async def test_refresh_no_retry_on_200_without_output(bare_validator, fake_libs, monkeypatch):
    """200 with empty cgp_output must refresh (miner is up but produced nothing) but NOT retry."""
    validator = bare_validator
    calls = _setup_forward(
        validator, fake_libs, monkeypatch,
        response_for_uid=lambda i: _dummy_response(f"hk{i}", 200, with_output=False),
        retry_response_for_uid=lambda i: _dummy_response(f"hk{i}", 200, with_output=True),
    )

    await validator.forward(test_mode=True)

    refresh_uids = {call.args[0] for call in validator._refresh_commitment_for_uid.call_args_list}
    assert refresh_uids == {0, 1, 2}, "refresh must fire when the miner returns 200 with no payload"

    task_count = validator.dendrite.forward.await_count
    assert len(calls) == task_count, "no retry should fire for 200/no-output"


@pytest.mark.asyncio
async def test_no_refresh_no_retry_on_clean_success(bare_validator, fake_libs, monkeypatch):
    """Clean 200 + payload must not trigger refresh or retry."""
    validator = bare_validator
    calls = _setup_forward(
        validator, fake_libs, monkeypatch,
        response_for_uid=lambda i: _dummy_response(f"hk{i}", 200, with_output=True),
        retry_response_for_uid=lambda i: _dummy_response(f"hk{i}", 200, with_output=True),
    )

    await validator.forward(test_mode=True)

    assert validator._refresh_commitment_for_uid.call_count == 0, \
        "refresh must not fire on a clean 200 + payload"

    task_count = validator.dendrite.forward.await_count
    assert len(calls) == task_count, "no retry should fire on clean success"


@pytest.mark.asyncio
async def test_refresh_and_retry_on_422(bare_validator, fake_libs, monkeypatch):
    """422 stays in the retry set (regression for the existing case)."""
    validator = bare_validator
    calls = _setup_forward(
        validator, fake_libs, monkeypatch,
        response_for_uid=lambda i: _dummy_response(f"hk{i}", 422, with_output=False),
        retry_response_for_uid=lambda i: _dummy_response(f"hk{i}", 200, with_output=True),
    )

    await validator.forward(test_mode=True)

    assert validator._refresh_commitment_for_uid.call_count > 0
    assert any(c > 0 for c in calls[1:]), "422 must trigger a retry"


@pytest.mark.asyncio
async def test_forward_handles_missing_cgp_output(bare_validator, fake_libs, monkeypatch):
    validator = bare_validator
    validator.config.neuron.sample_size = 3
    validator.metagraph.n.item.return_value = 3

    bundle_guid = "test-guid"
    bundle = MockTaskBundle(num_tasks=5, guid=bundle_guid)
    bundle.to_mining_tasks = MagicMock(
        return_value=[MagicMock(bundle_guid=bundle_guid, guid=f"task_guid_{i}", input=MagicMock(data=MagicMock(window_idx=0)), type="type") for i in range(5)]
    )
    bundle.input.metadata.model_dump = MagicMock(return_value={})
    bundle.format_results = AsyncMock(side_effect=lambda x: x)
    bundle.generate_result_logs = MagicMock(return_value="result_logs")
    bundle.evaluate = AsyncMock(return_value=([{"hotkey": "hk", "adjustedScore": 1.0, "final_miner_score": 1.0}], [1.0]))

    fake_libs["vl"].reserve_task_bundle = AsyncMock(return_value=bundle)
    fake_libs["vl"].put_task = AsyncMock()

    class DummyResponseNoCGP:
        def __init__(self, hotkey):
            self.dendrite = MagicMock()
            self.dendrite.status_code = 200
            self.axon = MagicMock()
            self.axon.hotkey = hotkey
            self.cgp_output = None  # Simulate missing cgp_output

    validator.dendrite.forward = AsyncMock(side_effect=lambda axons, *_, **__: [DummyResponseNoCGP(axon.hotkey) for axon in axons])
    validator.metagraph.hotkeys = ["hk0", "hk1", "hk2"]
    validator.update_scores = MagicMock()

    result = await validator.forward(test_mode=True)
    assert result is True


@pytest.mark.asyncio
async def test_forward_continues_when_format_results_raises(bare_validator, fake_libs, monkeypatch):
    # miner_result is untrusted, miner-controlled data -- a malformed or
    # malicious response must not be able to raise out of format_results()
    # and abort scoring for the whole batch. See the try/except guard around
    # task_bundle.format_results() in neurons/validator.py.
    validator = bare_validator
    validator.config.neuron.sample_size = 3
    validator.metagraph.n.item.return_value = 3

    bundle_guid = "test-guid"
    bundle = MockTaskBundle(num_tasks=5, guid=bundle_guid)
    bundle.to_mining_tasks = MagicMock(
        return_value=[MagicMock(bundle_guid=bundle_guid, guid=f"task_guid_{i}", input=MagicMock(data=MagicMock(window_idx=0)), type="type") for i in range(5)]
    )
    bundle.input.metadata.model_dump = MagicMock(return_value={})
    bundle.format_results = AsyncMock(side_effect=ValueError("malformed miner_result"))
    bundle.generate_result_logs = MagicMock(return_value="result_logs")
    bundle.evaluate = AsyncMock(return_value=([{"hotkey": "hk", "adjustedScore": 1.0, "final_miner_score": 1.0}], [1.0]))

    fake_libs["vl"].reserve_task_bundle = AsyncMock(return_value=bundle)
    fake_libs["vl"].put_task = AsyncMock()

    class DummyResponse:
        def __init__(self, hotkey):
            self.dendrite = MagicMock()
            self.dendrite.status_code = 200
            self.axon = MagicMock()
            self.axon.hotkey = hotkey
            self.cgp_output = [{"skill": object(), "section_tests": "garbage"}]

    validator.dendrite.forward = AsyncMock(side_effect=lambda axons, *_, **__: [DummyResponse(axon.hotkey) for axon in axons])
    validator.metagraph.hotkeys = ["hk0", "hk1", "hk2"]
    validator.update_scores = MagicMock()

    result = await validator.forward(test_mode=True)

    # Every response's format_results() raises, yet the round as a whole
    # still completes and still reaches scoring rather than aborting partway
    # through (the pre-fix behavior would raise out of forward() entirely and
    # never call update_scores at all).
    assert result is True
    assert validator.update_scores.call_count > 0


# ─── deferred put_task uploads (ground-truth leak fix) ────────────────
def _wire_deferred_upload_test(validator, fake_libs, bundles, events=None):
    """Scaffold forward() over the given bundles, capturing every put_task
    kwargs dict. When `events` is a list, also record an ordered log of
    ("dispatch"|"evaluate"|"put_task", ...) entries."""
    put_calls = []

    fake_libs["vl"].reserve_task_bundle = AsyncMock(side_effect=list(bundles) + [None] * 10)

    async def record_put_task(*a, **k):
        if events is not None:
            events.append(("put_task", k.get("neuron_type")))
        put_calls.append(k)

    fake_libs["vl"].put_task = AsyncMock(side_effect=record_put_task)

    for bundle in bundles:
        orig_evaluate = bundle.evaluate

        async def evaluate_wrapper(miner_responses, _orig=orig_evaluate):
            if events is not None:
                events.append(("evaluate", None))
            return await _orig(miner_responses=miner_responses)

        bundle.evaluate = evaluate_wrapper

    async def fake_dispatch(axons, *_, **__):
        if events is not None:
            events.append(("dispatch", None))
        return [_dummy_response(axon.hotkey, 200, with_output=True) for axon in axons]

    validator.dendrite.forward = AsyncMock(side_effect=fake_dispatch)
    validator.update_scores = MagicMock()
    return put_calls


@pytest.mark.asyncio
async def test_put_task_deferred_until_after_all_dispatch_and_scoring(bare_validator, fake_libs):
    events = []
    bundle = MockTaskBundle(guid="bundle-1", num_tasks=2)
    put_calls = _wire_deferred_upload_test(bare_validator, fake_libs, [bundle], events=events)

    result = await bare_validator.forward(test_mode=True)
    assert result is True

    kinds = [e[0] for e in events]
    assert "dispatch" in kinds and "evaluate" in kinds and "put_task" in kinds

    first_put = kinds.index("put_task")
    last_dispatch = len(kinds) - 1 - kinds[::-1].index("dispatch")
    last_evaluate = len(kinds) - 1 - kinds[::-1].index("evaluate")
    assert first_put > last_dispatch, "put_task ran while miners could still be queried"
    assert first_put > last_evaluate, "put_task ran before scoring finished"

    # Both the ground truth and the miner results were uploaded in the flush.
    assert {k["neuron_type"] for k in put_calls} == {"validator", "miner"}


@pytest.mark.asyncio
async def test_ground_truth_still_uploaded_when_not_enough_tasks(bare_validator, fake_libs):
    # The early "not enough tasks" return must still flush buffered ground
    # truth (finally path), or reserved bundles silently vanish server-side.
    bundle = MockTaskBundle(guid="bundle-1", num_tasks=2)
    bundle.to_mining_tasks = MagicMock(return_value=[MockTask(guid="t0", bundle_guid="bundle-1")])
    put_calls = _wire_deferred_upload_test(bare_validator, fake_libs, [bundle])

    result = await bare_validator.forward(test_mode=True)
    assert result is False

    validator_puts = [k for k in put_calls if k["neuron_type"] == "validator"]
    assert len(validator_puts) == 1
    assert validator_puts[0]["task_bundle_id"] == "bundle-1"


@pytest.mark.asyncio
async def test_ground_truth_still_uploaded_when_dispatch_raises(bare_validator, fake_libs):
    bundle = MockTaskBundle(guid="bundle-1", num_tasks=2)
    put_calls = _wire_deferred_upload_test(bare_validator, fake_libs, [bundle])
    bare_validator.dendrite.forward = AsyncMock(side_effect=RuntimeError("network down"))

    result = await bare_validator.forward(test_mode=True)
    assert result is False

    validator_puts = [k for k in put_calls if k["neuron_type"] == "validator"]
    assert len(validator_puts) == 1, "finally block must flush ground truth after a crash"
    assert not [k for k in put_calls if k["neuron_type"] == "miner"]


@pytest.mark.asyncio
async def test_miner_uploads_use_their_bundles_batch_number(bare_validator, fake_libs, monkeypatch):
    # Regression: miner rows used to be stamped with whatever batch_num the
    # LAST bundle-reservation iteration left behind, not their own bundle's.
    import neurons.validator as validator_module

    batch_sequence = iter([111111, 222222])
    monkeypatch.setattr(validator_module.random, "randint", lambda a, b: next(batch_sequence))

    bundle_1 = MockTaskBundle(guid="bundle-1", num_tasks=2)
    bundle_2 = MockTaskBundle(guid="bundle-2", num_tasks=2)
    put_calls = _wire_deferred_upload_test(bare_validator, fake_libs, [bundle_1, bundle_2])

    result = await bare_validator.forward(test_mode=True)
    assert result is True

    gt_batch = {k["task_bundle_id"]: k["batch_number"] for k in put_calls if k["neuron_type"] == "validator"}
    assert gt_batch == {"bundle-1": 111111, "bundle-2": 222222}

    miner_puts = [k for k in put_calls if k["neuron_type"] == "miner"]
    assert miner_puts
    for upload in miner_puts:
        assert upload["batch_number"] == gt_batch[upload["task_bundle_id"]]



@pytest.mark.asyncio
async def test_miner_uploads_carry_scores_matched_by_hotkey(bare_validator, fake_libs):
    bundle = MockTaskBundle(guid="bundle-1", num_tasks=2)

    async def scored_evaluate(miner_responses):
        hotkeys = [response.axon.hotkey for response in miner_responses]
        # Deliberately reversed relative to the responses, and the last
        # response's scoring "failed" (no scored flag): it must get no score.
        scores = []
        for position, hotkey in enumerate(reversed(hotkeys)):
            entry = {"hotkey": hotkey, "adjustedScore": 0.5, "final_miner_score": 0.1 * (position + 1)}
            if hotkey != hotkeys[-1]:
                entry.update({"scored": True, "scoring_mechanism": "skill_coverage_scoring", "penalties": [], "components": {"tests_total": 3}})
            scores.append(entry)
        return scores, [entry["final_miner_score"] for entry in scores]

    bundle.evaluate = scored_evaluate
    put_calls = _wire_deferred_upload_test(bare_validator, fake_libs, [bundle])

    result = await bare_validator.forward(test_mode=True)
    assert result is True

    validator_puts = [k for k in put_calls if k["neuron_type"] == "validator"]
    assert validator_puts and all("score" not in k["data"] for k in validator_puts)

    miner_puts = [k for k in put_calls if k["neuron_type"] == "miner"]
    assert miner_puts
    scored_puts = [k for k in miner_puts if "score" in k["data"]]
    unscored_puts = [k for k in miner_puts if "score" not in k["data"]]
    assert scored_puts and unscored_puts
    for upload in scored_puts:
        score = upload["data"]["score"]
        assert score["schema_version"] == 1
        assert score["scoring_mechanism"] == "skill_coverage_scoring"
        assert score["components"] == {"tests_total": 3}
        assert "result" in upload["data"] and "task" in upload["data"]


def test_get_burn_uid(bare_validator):
    """Ensure `get_burn_uid` queries the subnet owner hotkey and resolves its UID."""
    v = bare_validator

    # Prepare expected values and mocks
    expected_hotkey = "owner_hk"
    expected_uid = 1234

    # Ensure netuid is defined on config (bare_validator provides one)
    v.config.netuid = 99

    # Mock subtensor with the two calls used in get_burn_uid
    v.subtensor = MagicMock()
    v.subtensor.query_subtensor.return_value = expected_hotkey
    v.subtensor.get_uid_for_hotkey_on_subnet.return_value = expected_uid

    # Call the method under test
    uid = v.get_burn_uid()

    # Assertions
    assert uid == expected_uid
    v.subtensor.query_subtensor.assert_called_once_with("SubnetOwnerHotkey", params=[v.config.netuid])
    v.subtensor.get_uid_for_hotkey_on_subnet.assert_called_once_with(hotkey_ss58=expected_hotkey, netuid=v.config.netuid)


def test_set_weights_full_burn_sends_all_weight_to_owner_uid(bare_validator):
    """With burn_rate 1.0, set_weights ignores miner scores and emits a single weight on the owner UID."""
    v = bare_validator
    v.burn_rate = 1.0
    v.scores = None  # full burn must not depend on miner scores
    v.get_burn_uid = MagicMock(return_value=2)
    v._emit_weights = MagicMock()

    v.set_weights()

    v._emit_weights.assert_called_once()
    raw_weights = v._emit_weights.call_args[0][0]
    assert list(raw_weights) == [0.0, 0.0, 1.0]


def test_set_weights_full_burn_skips_when_burn_uid_missing(bare_validator):
    """If the owner hotkey is not registered on the subnet, no weights are emitted."""
    v = bare_validator
    v.burn_rate = 1.0
    v.get_burn_uid = MagicMock(return_value=None)
    v._emit_weights = MagicMock()

    v.set_weights()

    v._emit_weights.assert_not_called()


def test_run_full_burn_never_contacts_task_api_or_miners(bare_validator, monkeypatch):
    """In full burn the main loop must keep syncing/setting weights with the task API
    unreachable: forward() is never called and no HTTP request is attempted."""
    import requests
    import conversationgenome.base.validator as base_validator_module
    from conversationgenome.validator.ValidatorLib import ValidatorLib

    def no_network(*args, **kwargs):
        raise AssertionError("network call attempted in full burn mode")

    monkeypatch.setattr(requests, "request", no_network)
    monkeypatch.setattr(requests, "get", no_network)
    monkeypatch.setattr(requests, "post", no_network)
    monkeypatch.setattr(requests, "put", no_network)
    monkeypatch.setattr(ValidatorLib, "__init__", no_network)
    monkeypatch.setattr(base_validator_module.time, "sleep", lambda s: None)

    v = bare_validator
    v.burn_rate = 1.0
    v.step = 0
    v.should_exit = False
    v.concurrent_forward = MagicMock(side_effect=AssertionError("forward called in full burn mode"))
    v.subtensor = MagicMock()
    v.subtensor.get_current_block.return_value = 100

    sync_calls = []

    def fake_sync():
        sync_calls.append(v.step)
        if len(sync_calls) >= 3:
            v.should_exit = True

    v.sync = fake_sync

    v.run()

    # One startup sync plus one per loop iteration until exit was requested.
    assert sync_calls == [0, 0, 1]
    v.concurrent_forward.assert_not_called()


def test_init_configures_llm_override_lockdown(monkeypatch):
    """Validator.__init__ must wire netuid through to configure_llm_override_lockdown
    so mainnet validators get the LLM-override lockdown (and testnet/miners don't).

    Bypasses the heavy parent init (wallet/subtensor/metagraph) and stubs c.get/c.set
    the same way test_init_refreshes_commitments_once_at_startup does above -- this
    must NOT depend on a real COMMITMENT_PRIVATE_KEY from a local .env file, or it
    passes locally but fails on any CI checkout that has no .env.
    """
    import neurons.validator as validator_module

    monkeypatch.setattr(BaseValidatorNeuron, "__init__", lambda self, config=None: None)
    monkeypatch.setattr(validator_module.c, "get", lambda *_a, **_k: "00" * 32)
    monkeypatch.setattr(validator_module.c, "set", lambda *_a, **_k: None)

    mock_configure_lockdown = MagicMock()
    monkeypatch.setattr(validator_module, "configure_llm_override_lockdown", mock_configure_lockdown)

    instance = validator_module.Validator.__new__(validator_module.Validator)
    instance.config = type("C", (), {"netuid": 33, "neuron": type("N", (), {"sample_size": 6})()})()
    instance.load_state = lambda: None
    instance.refresh_miner_endpoints = MagicMock()

    validator_module.Validator.__init__(instance)

    mock_configure_lockdown.assert_called_once_with(33)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tasks_per_bundle,target,max_bundles,expected_reservations",
    [
        (5, 50, 30, 10),  # 5-task bundles: stops after 10, same volume as before
        (2, 50, 30, 25),  # capped conversation bundles: reserves more conversations
        (1, 50, 30, 30),  # never exceeds the max bundle count
        (5, 0, 4, 4),     # target disabled -> fixed bundle count
    ],
)
async def test_forward_reserves_bundles_until_target_task_count(
    bare_validator, fake_libs, tasks_per_bundle, target, max_bundles, expected_reservations
):
    import neurons.validator as validator_module

    overrides = {
        ("validator", "number_of_task_bundles"): max_bundles,
        ("validator", "number_of_task_per_bundle"): tasks_per_bundle,
        ("validator", "target_number_of_tasks"): target,
        ("validator", "minimum_number_of_tasks"): 10_000,  # abort before dispatch; we only check reservation
    }
    original_get = validator_module.c.get

    def get(section, key, default=None, *a, **k):
        if (section, key) in overrides:
            return overrides[(section, key)]
        return original_get(section, key, default, *a, **k)

    reserve = AsyncMock(side_effect=lambda *a, **k: MockTaskBundle(num_tasks=tasks_per_bundle))
    fake_libs["vl"].reserve_task_bundle = reserve
    fake_libs["vl"].put_task = AsyncMock()

    with patch.object(validator_module.c, "get", side_effect=get):
        result = await bare_validator.forward()

    assert result is False
    assert reserve.await_count == expected_reservations
