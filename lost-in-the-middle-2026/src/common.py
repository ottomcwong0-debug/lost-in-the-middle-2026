"""Shared utilities: SQuAD answer normalization, EM/Subspan-EM/F1, refusal & quote diagnostics."""

from __future__ import annotations

import re
import string
from collections import Counter

_PUNCT = set(string.punctuation)
_ARTICLES_RE = re.compile(r"\b(a|an|the)\b", re.UNICODE)

# Patterns indicating the model refused / could not find the answer in context.
# All questions in this study are answerable by construction, so any refusal
# represents a retrieval failure from the provided documents.
_REFUSAL_PATTERNS = [
    r"don'?t know",
    r"do not know",
    r"cannot (be )?(determined|found|answered|known|verified)",
    r"can ?not (be )?(determined|found|answered)",
    r"not (provided|mentioned|given|stated|available|included|present|clear|specified)",
    r"there is no information",
    r"no information (is |was )?(provided|given|available)",
    r"insufficient information",
    r"does not (contain|provide|state|mention)",
    r"doesn'?t (contain|provide|state|mention)",
    r"unable to (answer|determine|find)",
    r"no answer",
    r"not answerable",
]
_REFUSAL_RE = re.compile("|".join(f"(?:{p})" for p in _REFUSAL_PATTERNS), re.IGNORECASE)

_ANSWER_MARKER_RE = re.compile(r"(?:^|\n)\s*(?:\*{0,2})(?:Final\s+)?Answer\s*[:：](?:\*{0,2})", re.IGNORECASE)
_LEADING_ANSWER_RE = re.compile(r"^(?:\*{0,2})(?:Final\s+)?Answer\s*[:：](?:\*{0,2})\s*", re.IGNORECASE)
_QUOTE_MARKER_RE = re.compile(r"(?:^|\n)\s*(?:\*{0,2})Quote\s*[:：](?:\*{0,2})", re.IGNORECASE)


def is_refusal(text: str | None) -> bool:
    """True if a completion or extracted answer indicates the model could not find the answer."""
    if not text:
        return False
    return bool(_REFUSAL_RE.search(text))


def squad_normalize(text: str) -> str:
    """Standard SQuAD normalization: lowercase, strip punctuation, remove articles, collapse whitespace."""
    text = text.lower()
    text = "".join(ch for ch in text if ch not in _PUNCT)
    text = _ARTICLES_RE.sub(" ", text)
    return " ".join(text.split())


def _clean_extracted_span(text: str) -> str:
    """Strip repeated leading 'Answer:' markers, outer markdown emphasis, and quotes."""
    text = text.strip()
    while True:
        stripped = _LEADING_ANSWER_RE.sub("", text).strip()
        if stripped == text:
            break
        text = stripped
    text = re.sub(r"^\*{1,2}(.*?)\*{1,2}$", r"\1", text).strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ('"', "'", "`"):
        text = text[1:-1].strip()
    return text


def extract_answer(completion: str | None, condition: str = "baseline") -> str:
    """Extract the short answer from a raw completion.

    All conditions instruct the model to emit 'Answer: <short answer>'.
    Falls back to the first non-empty line if the marker is absent.
    """
    if completion is None:
        return ""
    text = completion.strip()
    matches = list(_ANSWER_MARKER_RE.finditer(text))
    if matches:
        tail = text[matches[-1].end():].strip()
        for line in tail.splitlines():
            line = _clean_extracted_span(line)
            if line:
                return line
    for line in text.splitlines():
        line = _clean_extracted_span(line)
        if line:
            return line
    return _clean_extracted_span(text)


def extract_quote(completion: str | None) -> str:
    """Extract the quoted sentence from a quote_first completion."""
    if not completion:
        return ""
    text = completion.strip()
    q_match = _QUOTE_MARKER_RE.search(text)
    if not q_match:
        return ""
    after_q = text[q_match.end():]
    a_match = _ANSWER_MARKER_RE.search(after_q)
    quote_block = after_q[:a_match.start()] if a_match else after_q
    quote_block = " ".join(line.strip() for line in quote_block.splitlines() if line.strip())
    return _clean_extracted_span(quote_block)


def _contains_token_subsequence(haystack: list[str], needle: list[str]) -> bool:
    """True iff `needle` appears as a contiguous token subsequence of `haystack`."""
    if not needle or len(needle) > len(haystack):
        return False
    n = len(needle)
    for i in range(len(haystack) - n + 1):
        if haystack[i : i + n] == needle:
            return True
    return False


def exact_match(pred: str, golds: list[str]) -> bool:
    """True if normalized prediction exactly matches any normalized gold answer."""
    p = squad_normalize(pred)
    if not p:
        return False
    return any(p == squad_normalize(g) for g in golds)


def subspan_exact_match(pred: str, golds: list[str]) -> bool:
    """Liu et al. (2024) style Subspan Exact Match (word-boundary token subsequence).

    Returns True if any normalized gold answer appears as a contiguous token
    subsequence in the normalized prediction (and the prediction is not a refusal).
    """
    if is_refusal(pred):
        return False
    p_tokens = squad_normalize(pred).split()
    if not p_tokens:
        return False
    for g in golds:
        g_tokens = squad_normalize(g).split()
        if g_tokens and _contains_token_subsequence(p_tokens, g_tokens):
            return True
    return False


def token_f1(pred: str, golds: list[str]) -> float:
    """Best token-level F1 across gold answers (standard SQuAD evaluation)."""
    p_tokens = squad_normalize(pred).split()
    if not p_tokens:
        return 0.0
    pred_counter = Counter(p_tokens)
    best = 0.0
    for g in golds:
        gold_tokens = squad_normalize(g).split()
        if not gold_tokens:
            continue
        common = pred_counter & Counter(gold_tokens)
        num = sum(common.values())
        if num == 0:
            continue
        prec = num / len(p_tokens)
        rec = num / len(gold_tokens)
        f1 = 2 * prec * rec / (prec + rec)
        best = max(best, f1)
    return best


def quote_matches_context(quote: str, context: str) -> bool:
    """True if an extracted quote faithfully matches text inside `context`."""
    q_norm = squad_normalize(quote)
    c_norm = squad_normalize(context)
    q_tokens = q_norm.split()
    if len(q_tokens) < 3:
        return False
    if q_norm in c_norm:
        return True
    # Allow minor ellipsis/punctuation drift: >=85% of quote tokens present in context
    c_counter = Counter(c_norm.split())
    q_counter = Counter(q_tokens)
    overlap = sum((q_counter & c_counter).values())
    return (overlap / len(q_tokens)) >= 0.85
