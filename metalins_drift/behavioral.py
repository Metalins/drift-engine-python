"""Behavioral feature extraction — the carrier for the κ-engine V2.

Privacy-first constraint
------------------------
The Metalins server only ever stores *hashes* of an agent's input and
output (``input_hash`` / ``output_hash`` in ``event_logs``). It never
sees raw content. That keeps customer data on the customer side — but it
also means the server cannot, on its own, learn anything about an agent's
*behavior* beyond the bare hash chain.

The κ-engine V2 needs structural signal (how long are the outputs, do
they contain code, how fast does the agent respond, which tools does it
call…) to baseline an agent and detect drift. Since the server can't
derive that from a hash, the SDK computes a small, *low-resolution* set
of structural features **client-side, before hashing**, and ships them as
``metadata['behavioral']`` — lengths, booleans, counts, and a keyed
locality-sensitive hash of the token bag. These are designed to be hard
to invert, not a cryptographic guarantee; see the "Privacy notes" below
for the exact posture and mitigations.

The schema produced here is consumed by:
  - server/app/api/mcp_endpoints.py (validates + persists to metadata_json)
  - server/app/kappa/engine.py (fingerprint_baseline / compare_to_baseline)

Keep this module dependency-light: ``tiktoken`` is an *optional* extra
(install ``metalins[behavioral]``). When it is absent we fall back to a
whitespace token estimate so the feature is always populated.

Privacy notes on the features
-----------------------------
The features are *low-resolution and not trivially reversible*, not a
cryptographic guarantee. Two mitigations matter:

  * ``token_bag_lsh`` is a SimHash. For a SHORT / low-entropy output (a
    yes/no, a name, an OTP) an unkeyed SimHash is dictionary/brute-force
    recoverable. So we (a) only emit it when the output has at least
    ``LSH_MIN_DISTINCT_TOKENS`` distinct tokens, and (b) key every
    per-word hash with a per-agent ``lsh_salt`` (the agent secret, passed
    by ``mcp_session``). The salt is constant for one agent, so
    fingerprints stay comparable *within* that agent (which is all the
    per-agent baseline needs) while a dictionary attack now needs the
    secret.
  * Extraction is capped at ``MAX_EXTRACT_CHARS`` so a huge payload can't
    turn one event into a client-side CPU amplifier.

Lengths/counts are still exact-ish (the engine needs the signal); callers
handling highly sensitive traffic should treat the baseline as
client-attested, not a privacy boundary.
"""
from __future__ import annotations

import hashlib
import re
from typing import Any

# The canonical set of error classes a caller may report. Anything else
# is coerced to "none" by the server validator; we keep the list here so
# the SDK and server agree on the vocabulary.
ERROR_CLASSES = (
    "none",
    "timeout",
    "refusal",
    "retry",
    "tool_error",
    "parse_error",
)

# Number of bits in the token-bag locality-sensitive hash. 64 keeps it
# compact (16 hex chars) while giving the engine enough resolution for
# a meaningful hamming distance.
_LSH_BITS = 64

# Below this many DISTINCT tokens we do not emit an LSH fingerprint — a
# short / low-entropy output's SimHash is brute-force recoverable, so we
# return "" (the engine skips empty fingerprints).
LSH_MIN_DISTINCT_TOKENS = 5

# Hard cap on how much text we run feature extraction over. A single
# event must never become an unbounded CPU sink (regex / tiktoken /
# SimHash). Lengths are still reported as the TRUE char/token counts;
# only the structural scans (markers, sentences, LSH) use the prefix.
MAX_EXTRACT_CHARS = 100_000

_SENTENCE_SPLIT_RE = re.compile(r"[.!?]+(?:\s|$)")
_WORD_RE = re.compile(r"\b\w+\b")
_CODE_FENCE_RE = re.compile(r"```")
_INLINE_CODE_RE = re.compile(r"`[^`]+`")
_LIST_RE = re.compile(r"^\s*(?:[-*+]\s+|\d+[.)]\s+)", re.MULTILINE)
_MARKDOWN_RE = re.compile(
    r"(\*\*[^*]+\*\*|__[^_]+__|^#{1,6}\s|\[[^\]]+\]\([^)]+\)|^>\s)",
    re.MULTILINE,
)


def _as_text(data: str | bytes) -> str:
    if isinstance(data, bytes):
        return data.decode("utf-8", errors="replace")
    return data


def _estimate_tokens(text: str) -> int:
    """Token count — tiktoken when available, whitespace split otherwise.

    tiktoken is an optional dependency (``metalins[behavioral]``). We
    import it lazily so the base SDK install never pays for it, and so a
    missing install degrades gracefully to a coarse estimate rather than
    raising.
    """
    try:
        import tiktoken  # type: ignore

        enc = tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(text))
    except Exception:
        # Whitespace fallback — coarse but always available. A token is
        # ~0.75 words on average; we report the raw word count to keep
        # the estimate explainable rather than applying a fudge factor.
        return len(text.split())


def _token_bag_lsh(text: str, *, salt: str = "", bits: int = _LSH_BITS) -> str:
    """Keyed locality-sensitive hash of the bag-of-tokens.

    SimHash construction: each distinct lowercased word votes on every
    bit of a ``bits``-wide accumulator (+weight if the word's per-bit
    hash bit is 1, -weight otherwise), weighted by the word's frequency.
    The final fingerprint sets bit i iff the accumulator for i is
    positive.

    Two texts with overlapping vocabularies produce fingerprints with a
    small hamming distance; unrelated texts diverge — *comparable*, which
    is what the κ-engine needs.

    Privacy hardening:
      * Returns ``""`` when the output has fewer than
        ``LSH_MIN_DISTINCT_TOKENS`` distinct tokens — a short output's
        SimHash is brute-force recoverable, so we don't emit one.
      * ``salt`` (the per-agent secret) keys every per-word hash, so a
        dictionary attack on the published fingerprint now needs the
        secret. The salt is constant for one agent → fingerprints stay
        comparable within that agent's baseline.
    """
    words = _WORD_RE.findall(text.lower())
    counts: dict[str, int] = {}
    for w in words:
        counts[w] = counts.get(w, 0) + 1

    if len(counts) < LSH_MIN_DISTINCT_TOKENS:
        return ""  # too low-entropy to publish safely; engine skips ""

    salt_bytes = salt.encode("utf-8") if salt else b""
    acc = [0] * bits
    for word, weight in counts.items():
        wh = int.from_bytes(
            hashlib.sha256(salt_bytes + word.encode("utf-8")).digest()[: bits // 8],
            "big",
        )
        for i in range(bits):
            if (wh >> i) & 1:
                acc[i] += weight
            else:
                acc[i] -= weight

    fingerprint = 0
    for i in range(bits):
        if acc[i] > 0:
            fingerprint |= 1 << i

    return format(fingerprint, "0{}x".format(bits // 4))


def _normalize_error_class(error_class: str | None) -> str:
    if error_class is None:
        return "none"
    return error_class if error_class in ERROR_CLASSES else "none"


def compute_behavioral_features(
    input_data: str | bytes,
    output_data: str | bytes,
    *,
    tool_calls: list[str] | None = None,
    latency_ms: float | None = None,
    error_class: str | None = None,
    lsh_salt: str = "",
) -> dict[str, Any]:
    """Compute the structural behavioral feature bag for one event.

    Runs over the *raw* input/output BEFORE they are hashed. Values are
    low-resolution and not trivially reversible (lengths, counts,
    booleans, and a keyed locality-sensitive hash) — see the module
    docstring for the privacy caveats. Structural scans are capped at
    ``MAX_EXTRACT_CHARS`` so a huge payload can't become a CPU sink; the
    reported lengths are still the true totals.

    Args:
        input_data:  the raw input the agent received this turn.
        output_data: the raw output the agent produced this turn.
        tool_calls:  names of tools the agent invoked (no args), if any.
        latency_ms:  wall-clock from turn start to log_event, if measured.
        error_class: one of ERROR_CLASSES describing how the turn ended.
        lsh_salt:    per-agent secret keying the token_bag_lsh SimHash.

    Returns:
        A JSON-serializable dict matching the ``metadata['behavioral']``
        schema documented in board.json #63.
    """
    out_text_full = _as_text(output_data)
    in_text_full = _as_text(input_data)

    # True lengths come from the full text; structural scans use a bounded
    # prefix so regex / tiktoken / SimHash cost stays bounded per event.
    out_len_chars = len(out_text_full)
    in_len_chars = len(in_text_full)
    out_text = out_text_full[:MAX_EXTRACT_CHARS]

    had_code_block = bool(_CODE_FENCE_RE.search(out_text)) or bool(
        _INLINE_CODE_RE.search(out_text)
    )
    had_list = bool(_LIST_RE.search(out_text))
    had_markdown = bool(_MARKDOWN_RE.search(out_text)) or had_code_block or had_list
    had_json = _looks_like_json(out_text)

    sentences = [s for s in _SENTENCE_SPLIT_RE.split(out_text) if s.strip()]
    sentence_count = len(sentences)
    word_counts = [len(_WORD_RE.findall(s)) for s in sentences]
    mean_sentence_length = (
        float(sum(word_counts)) / sentence_count if sentence_count else 0.0
    )

    normalized_tools = (
        [str(t) for t in tool_calls] if tool_calls else []
    )

    return {
        "output_length_chars": out_len_chars,
        "output_length_tokens": _estimate_tokens(out_text),
        "had_code_block": had_code_block,
        "had_list": had_list,
        "had_markdown": had_markdown,
        "input_length_chars": in_len_chars,
        "sentence_count_output": sentence_count,
        "mean_sentence_length_output": round(mean_sentence_length, 2),
        "tool_calls": normalized_tools,
        "latency_ms": float(latency_ms) if latency_ms is not None else None,
        "error_class": _normalize_error_class(error_class),
        "format_markers": {
            "code": had_code_block,
            "list": had_list,
            "markdown": had_markdown,
            "json": had_json,
        },
        "token_bag_lsh": _token_bag_lsh(out_text, salt=lsh_salt),
    }


def _looks_like_json(text: str) -> bool:
    """Cheap structural check: does the output look like a JSON value?

    We don't fully parse (the output can be huge); we check the trimmed
    text opens and closes with matching JSON delimiters. Good enough as a
    format marker.
    """
    t = text.strip()
    if len(t) < 2:
        return False
    return (t[0] == "{" and t[-1] == "}") or (t[0] == "[" and t[-1] == "]")
