"""Sample N answerable SQuAD v2 dev questions, each paired with (n_docs - 1)
distractor paragraphs drawn strictly from OTHER Wikipedia articles and filtered
so no distractor contains any gold answer string.

Supports two distractor selection strategies:
  - random : uniform seeded sample from other articles
  - tfidf  : top-(n_docs - 1) lexically similar paragraphs from other articles
             (pure-Python TF-IDF cosine similarity, inspired by retrieval-based
             hard distractors in Liu et al., 2024)

Writes outputs/questions.jsonl (or --output):
  {"id", "question", "golds", "gold_title", "gold_context", "distractors": [...]}
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from collections import Counter

import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import _contains_token_subsequence, squad_normalize  # noqa: E402
from download_data import ROOT, load_squad_v2_dev, resolve_path  # noqa: E402


def _tokenize_for_tfidf(text: str) -> list[str]:
    return [t for t in squad_normalize(text).split() if len(t) >= 2]


def _build_tfidf_index(docs: list[tuple[str, str]]) -> tuple[dict[str, float], list[dict[str, float]], list[float]]:
    """Build a lightweight TF-IDF representation for all candidate paragraphs."""
    n_docs = len(docs)
    df: Counter[str] = Counter()
    doc_tfs: list[Counter[str]] = []
    for _, text in docs:
        toks = _tokenize_for_tfidf(text)
        tf = Counter(toks)
        doc_tfs.append(tf)
        for tok in tf:
            df[tok] += 1

    idf = {tok: math.log((n_docs + 1) / (freq + 1)) + 1.0 for tok, freq in df.items()}
    doc_vecs: list[dict[str, float]] = []
    doc_norms: list[float] = []
    for tf in doc_tfs:
        vec = {tok: (1.0 + math.log(cnt)) * idf[tok] for tok, cnt in tf.items()}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        doc_vecs.append(vec)
        doc_norms.append(norm)
    return idf, doc_vecs, doc_norms


def _contains_any_gold(context_tokens: list[str], gold_token_lists: list[list[str]]) -> bool:
    for g_toks in gold_token_lists:
        if g_toks and _contains_token_subsequence(context_tokens, g_toks):
            return True
    return False


def sample_questions(
    cfg: dict,
    n_questions_override: int | None = None,
    n_docs_override: int | None = None,
    strategy_override: str | None = None,
) -> list[dict]:
    seed = int(cfg["seed"])
    n_questions = int(n_questions_override or cfg["experiment"]["n_questions"])
    n_docs = int(n_docs_override or cfg["experiment"]["n_docs"])
    strategy = (strategy_override or cfg["experiment"].get("distractor_strategy", "random")).lower()
    if strategy not in ("random", "tfidf"):
        raise ValueError(f"Unknown distractor_strategy: {strategy}")

    path = load_squad_v2_dev(cfg["data"]["cache_dir"], cfg["data"]["squad_v2_dev_url"])
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)

    # Collect unique (title, context) pairs and all answerable questions.
    all_docs: list[tuple[str, str]] = []
    seen_contexts: set[str] = set()
    questions: list[dict] = []
    for article in raw["data"]:
        title = article["title"]
        for para in article["paragraphs"]:
            context = para["context"].strip()
            if context and context not in seen_contexts:
                seen_contexts.add(context)
                all_docs.append((title, context))
            for qa in para["qas"]:
                if qa.get("is_impossible"):
                    continue
                golds = [a["text"].strip() for a in qa.get("answers", []) if a.get("text")]
                if not golds:
                    continue
                # Deduplicate identical gold strings while preserving order.
                golds = list(dict.fromkeys(golds))
                questions.append(
                    {
                        "id": qa["id"],
                        "question": qa["question"].strip(),
                        "golds": golds,
                        "gold_title": title,
                        "gold_context": context,
                    }
                )

    # Pre-tokenize all candidate paragraphs once for fast gold-leakage filtering.
    doc_norm_tokens = [squad_normalize(ctx).split() for _, ctx in all_docs]

    idf = doc_vecs = doc_norms = None
    if strategy == "tfidf":
        idf, doc_vecs, doc_norms = _build_tfidf_index(all_docs)

    rng = random.Random(seed)
    rng.shuffle(questions)

    # Prefer unique gold contexts first so questions span diverse paragraphs.
    selected: list[dict] = []
    used_contexts: set[str] = set()
    remainder: list[dict] = []
    for q in questions:
        if len(selected) >= n_questions:
            break
        if q["gold_context"] not in used_contexts:
            used_contexts.add(q["gold_context"])
            selected.append(q)
        else:
            remainder.append(q)
    if len(selected) < n_questions:
        selected.extend(remainder[: n_questions - len(selected)])

    out: list[dict] = []
    n_needed = n_docs - 1
    for i, q in enumerate(selected):
        gold_token_lists = [squad_normalize(g).split() for g in q["golds"]]
        gold_token_lists = [gt for gt in gold_token_lists if gt]

        # Strictly exclude same-article paragraphs AND any paragraph containing a gold answer.
        valid_indices = [
            idx
            for idx, (title, ctx) in enumerate(all_docs)
            if title != q["gold_title"]
            and ctx != q["gold_context"]
            and not _contains_any_gold(doc_norm_tokens[idx], gold_token_lists)
        ]
        if len(valid_indices) < n_needed:
            raise RuntimeError(
                f"Only {len(valid_indices)} valid distractors for question {q['id']} (need {n_needed})."
            )

        if strategy == "random":
            rng_q = random.Random(seed + 1000 + i)
            rng_q.shuffle(valid_indices)
            chosen_indices = valid_indices[:n_needed]
        else:
            assert idf is not None and doc_vecs is not None and doc_norms is not None
            q_tf = Counter(_tokenize_for_tfidf(q["question"]))
            q_vec = {tok: (1.0 + math.log(cnt)) * idf[tok] for tok, cnt in q_tf.items() if tok in idf}
            q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0

            scored: list[tuple[float, int]] = []
            for idx in valid_indices:
                d_vec = doc_vecs[idx]
                dot = sum(val * d_vec[tok] for tok, val in q_vec.items() if tok in d_vec)
                sim = dot / (q_norm * doc_norms[idx]) if dot > 0 else 0.0
                scored.append((sim, idx))
            # Highest similarity first; deterministic tie-break by seeded shuffle key.
            rng_q = random.Random(seed + 1000 + i)
            tie_rank = {idx: rng_q.random() for idx in valid_indices}
            scored.sort(key=lambda pair: (-pair[0], tie_rank[pair[1]]))
            chosen_indices = [idx for _, idx in scored[:n_needed]]

        distractors = [all_docs[idx][1] for idx in chosen_indices]
        rec = dict(q)
        rec["distractors"] = distractors
        rec["distractor_strategy"] = strategy
        out.append(rec)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Sample SQuAD v2 questions with clean distractors.")
    parser.add_argument("--config", default=os.path.join(ROOT, "config.yaml"))
    parser.add_argument("--n-questions", type=int, default=None)
    parser.add_argument("--n-docs", type=int, default=None)
    parser.add_argument("--strategy", choices=["random", "tfidf"], default=None)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    records = sample_questions(
        cfg,
        n_questions_override=args.n_questions,
        n_docs_override=args.n_docs,
        strategy_override=args.strategy,
    )
    out_dir = resolve_path(cfg["output_dir"])
    os.makedirs(out_dir, exist_ok=True)
    out_path = resolve_path(args.output) if args.output else os.path.join(out_dir, "questions.jsonl")
    with open(out_path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    n_gold_chars = sum(len(r["gold_context"]) for r in records)
    n_dist_chars = sum(sum(len(d) for d in r["distractors"]) for r in records)
    strategy = records[0]["distractor_strategy"] if records else "n/a"
    n_docs = (1 + len(records[0]["distractors"])) if records else 0
    print(f"Wrote {len(records)} questions ({n_docs} docs/prompt, strategy={strategy}) to {out_path}")
    print(
        f"Average gold length: {n_gold_chars / max(len(records), 1):.0f} chars | "
        f"Average total doc chars/prompt: {(n_gold_chars + n_dist_chars) / max(len(records), 1):.0f} chars"
    )


if __name__ == "__main__":
    main()
