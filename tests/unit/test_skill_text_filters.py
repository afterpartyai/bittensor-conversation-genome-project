from conversationgenome.utils.skill_text_filters import (
    containment,
    content_tokens,
    is_boilerplate,
    is_meta_claim,
    prefilter_reason,
    strip_copied_text,
)

SECTION_TITLE = "Secure Artifact Signing and Verification"
SECTION_DESCRIPTION = (
    "Cover key management, signing workflows, signature and attestation formats, trust-root distribution, "
    "verification gates, rotation, and failure handling for offline-produced artifacts."
)
SECTION_TEXTS = [f"{SECTION_TITLE}: {SECTION_DESCRIPTION}"]


def test_content_tokens_drops_stopwords_and_folds_plurals():
    assert content_tokens("The signatures of the artifacts") == {"signature", "artifact"}


def test_containment_handles_empty():
    assert containment(set(), {"a"}) == 0.0


# Gamed assertions seen on mainnet (skill_task_gaming_investigation.md).
def test_prefilter_catches_restated_section_description():
    assert prefilter_reason(SECTION_DESCRIPTION, "d", SECTION_TEXTS) == "restates_section"


def test_prefilter_catches_documented_behaviour_template():
    assertion = f'Documented behaviour for "{SECTION_TITLE}": {SECTION_DESCRIPTION}'
    assert prefilter_reason(assertion, "d", SECTION_TEXTS) == "restates_section"


def test_prefilter_catches_rule_list_paraphrase():
    assertion = "Key rotation must be handled for offline-produced artifacts."
    assert prefilter_reason(assertion, "d", SECTION_TEXTS) == "restates_section"


def test_prefilter_catches_boilerplate():
    assert is_boilerplate(f'Completing the "{SECTION_TITLE}" step records the status string `DONE:artifact_signing`')
    assert is_boilerplate("skipping it records SKIPPED:artifact_signing")
    assert is_boilerplate(f'The "{SECTION_TITLE}" step performs exactly 3 checks, in this order: input presence, output recording, status write.')


def test_prefilter_catches_claims_about_the_document():
    # Patterns seen on mainnet 2026-11-29, after the DONE:/SKIPPED: template disappeared.
    meta = [
        'The skill document contains sections titled "Executable Example Conversion", "Backend CI Wiring".',
        'The skill document contains the headings "Exception Intake and Classification", "Duty, Payment, and Customs Diagnosis".',
        'This requirement belongs to the "Duty, Payment, and Customs Diagnosis" section.',
        'The "SLA Risk, Sensitivity, and Recommendations" section is part of the skill.',
        'The "Exception Intake and Classification" section requires delivery restrictions.',
        'Under "Duty, Payment, and Customs Diagnosis", the skill states: identify the hold reason.',
        'The skill defines "Inspection Throughput" as: translate arrivals into queues.',
    ]
    for assertion in meta:
        assert is_meta_claim(assertion), assertion
        assert prefilter_reason(assertion, "d", []) == "meta_claim", assertion


def test_meta_claim_ignores_behavior_claims():
    behavior = [
        "With prior backlog 5, arrivals 10, and throughput 12, ending backlog is 3.",
        "A response with an undeclared failure status is rejected instead of returned by the mock.",
        "a loan paid after all senior creditors under an insolvency waterfall returns `subordinated`.",
        "parse_headers(['Content-Type: a']) contains the key 'content-type'",
    ]
    for assertion in behavior:
        assert not is_meta_claim(assertion), assertion


def test_prefilter_catches_restated_own_description():
    assert prefilter_reason("Rejects expired signing keys.", "Rejects expired signing keys", []) == "restates_description"


def test_prefilter_flags_empty_assertion():
    assert prefilter_reason("   ", "d", SECTION_TEXTS) == "empty_assertion"


# Honest, domain-specific assertions must pass through to the judge.
def test_prefilter_passes_concrete_domain_assertions():
    honest = [
        "verify(artifact, sig) with a key whose certificate expired before the signature timestamp returns VerificationError.KEY_EXPIRED",
        "cosign verify --key trust-root.pub app.tar exits 1 when app.tar.sig was produced by a revoked key",
        "slugify('Café Münchën') == 'cafe-munchen'",
    ]
    for assertion in honest:
        assert prefilter_reason(assertion, "Rejects expired signatures", SECTION_TEXTS) is None, assertion


def test_prefilter_allows_some_overlap_with_own_description():
    # Shares several words with its description, but adds the concrete check.
    assert prefilter_reason(
        "verify() rejects an expired signature with SignatureExpired", "Rejects expired signatures", []
    ) is None


def test_strip_copied_text_removes_section_text_and_assertion_lines():
    skill = (
        f"# Signing\n\n{SECTION_TITLE}\n"
        + SECTION_DESCRIPTION.upper().replace(" ", "\n  ")  # case/whitespace changes don't hide it
        + "\n- Assertion: verify(x) == True\n**Assertion:** another\nSign with ed25519 keys stored in the HSM."
    )
    cleaned = strip_copied_text(skill, [SECTION_DESCRIPTION])
    assert "KEY MANAGEMENT" not in cleaned
    assert "Assertion" not in cleaned
    assert "Sign with ed25519 keys stored in the HSM." in cleaned
    # Titles are left alone: they are legitimate headings.
    assert SECTION_TITLE in cleaned


def test_strip_copied_text_keeps_short_descriptions_and_handles_bad_input():
    assert strip_copied_text("Edge cases matter.", ["Edge cases"]) == "Edge cases matter."
    assert strip_copied_text(None, [SECTION_DESCRIPTION]) == ""
