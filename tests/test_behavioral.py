"""Unit tests for client-side behavioral feature extraction (#63)."""
from __future__ import annotations

from metalins_drift.behavioral import (
    ERROR_CLASSES,
    compute_behavioral_features,
)


# Full schema the server validates + the κ-engine reads back.
_SCHEMA_KEYS = {
    "output_length_chars",
    "output_length_tokens",
    "had_code_block",
    "had_list",
    "had_markdown",
    "input_length_chars",
    "sentence_count_output",
    "mean_sentence_length_output",
    "tool_calls",
    "latency_ms",
    "error_class",
    "format_markers",
    "token_bag_lsh",
}


def test_schema_is_complete_and_typed():
    feats = compute_behavioral_features(
        "What is 2 + 2?",
        "The answer is 4. It is a simple sum.",
        tool_calls=["calculator"],
        latency_ms=123.4,
        error_class="none",
    )
    assert set(feats) == _SCHEMA_KEYS

    assert isinstance(feats["output_length_chars"], int)
    assert isinstance(feats["output_length_tokens"], int)
    assert isinstance(feats["had_code_block"], bool)
    assert isinstance(feats["had_list"], bool)
    assert isinstance(feats["had_markdown"], bool)
    assert isinstance(feats["input_length_chars"], int)
    assert isinstance(feats["sentence_count_output"], int)
    assert isinstance(feats["mean_sentence_length_output"], float)
    assert feats["tool_calls"] == ["calculator"]
    assert isinstance(feats["latency_ms"], float)
    assert feats["error_class"] in ERROR_CLASSES
    assert set(feats["format_markers"]) == {"code", "list", "markdown", "json"}
    assert all(isinstance(v, bool) for v in feats["format_markers"].values())
    assert isinstance(feats["token_bag_lsh"], str)


def test_lengths_and_counts_are_accurate():
    out = "First sentence here. Second one too! Third?"
    feats = compute_behavioral_features("hi", out)
    assert feats["output_length_chars"] == len(out)
    assert feats["input_length_chars"] == 2
    assert feats["sentence_count_output"] == 3
    assert feats["mean_sentence_length_output"] > 0


def test_code_and_list_markers():
    out = "Here:\n```python\nprint(1)\n```\n- item one\n- item two"
    feats = compute_behavioral_features("q", out)
    assert feats["had_code_block"] is True
    assert feats["had_list"] is True
    assert feats["had_markdown"] is True
    assert feats["format_markers"]["code"] is True
    assert feats["format_markers"]["list"] is True


def test_plain_text_has_no_markers():
    feats = compute_behavioral_features("q", "Just a plain sentence with no formatting")
    assert feats["had_code_block"] is False
    assert feats["had_list"] is False
    assert feats["format_markers"]["json"] is False


def test_json_marker():
    feats = compute_behavioral_features("q", '{"answer": 4}')
    assert feats["format_markers"]["json"] is True


def test_unknown_error_class_coerced_to_none():
    feats = compute_behavioral_features("q", "a", error_class="banana")
    assert feats["error_class"] == "none"


def test_error_class_passthrough():
    feats = compute_behavioral_features("q", "a", error_class="timeout")
    assert feats["error_class"] == "timeout"


def test_missing_latency_is_none():
    feats = compute_behavioral_features("q", "a")
    assert feats["latency_ms"] is None


def test_token_bag_lsh_is_stable_and_comparable():
    a = compute_behavioral_features("q", "the quick brown fox jumps over")["token_bag_lsh"]
    b = compute_behavioral_features("q", "the quick brown fox jumps over")["token_bag_lsh"]
    c = compute_behavioral_features("q", "completely different vocabulary entirely here today")["token_bag_lsh"]
    # Deterministic for identical text.
    assert a == b
    # Different vocabulary → different fingerprint.
    assert a != c
    # Hex, fixed width (64 bits → 16 hex chars).
    assert len(a) == 16
    int(a, 16)


def test_token_bag_lsh_gated_for_low_entropy_output():
    """Short / low-entropy outputs do not emit a (recoverable) fingerprint."""
    from metalins_drift.behavioral import LSH_MIN_DISTINCT_TOKENS

    assert compute_behavioral_features("q", "yes")["token_bag_lsh"] == ""
    assert compute_behavioral_features("q", "ok sure")["token_bag_lsh"] == ""
    # At/above the distinct-token floor it emits.
    enough = " ".join(f"word{i}" for i in range(LSH_MIN_DISTINCT_TOKENS))
    assert compute_behavioral_features("q", enough)["token_bag_lsh"] != ""


def test_token_bag_lsh_is_keyed_by_salt():
    """Different agent salts produce different fingerprints for the same text."""
    text = "the quick brown fox jumps over the lazy dog"
    a = compute_behavioral_features("q", text, lsh_salt="aa" * 32)["token_bag_lsh"]
    b = compute_behavioral_features("q", text, lsh_salt="bb" * 32)["token_bag_lsh"]
    assert a and b and a != b


def test_huge_input_is_capped_not_crashing():
    from metalins_drift.behavioral import MAX_EXTRACT_CHARS

    big = " ".join(f"w{i}" for i in range(100_000))  # ~600k chars, many distinct tokens
    feats = compute_behavioral_features("x", big)
    # True length is still reported in full…
    assert feats["output_length_chars"] == len(big)
    # …and the LSH is a valid 16-hex fingerprint (computed over the prefix).
    assert len(feats["token_bag_lsh"]) == 16
    assert len(big) > MAX_EXTRACT_CHARS


def test_empty_output_is_safe():
    feats = compute_behavioral_features("", "")
    assert feats["output_length_chars"] == 0
    assert feats["sentence_count_output"] == 0
    assert feats["mean_sentence_length_output"] == 0.0
    # Empty output is below the distinct-token floor → no fingerprint, no crash.
    assert feats["token_bag_lsh"] == ""
