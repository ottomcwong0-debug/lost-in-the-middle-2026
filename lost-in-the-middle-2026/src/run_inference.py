"""Run the Lost-in-the-Middle experiment across gold paragraph positions and
prompting conditions with batched, deterministic greedy decoding.

Prompt conditions (all share the exact same concise 'Answer:' output format
to avoid answer-length confounding):
  baseline    - Documents -> Question -> short Answer instruction
  quote_first - Documents -> Question -> verbatim Quote then short Answer
  query_first - Question -> Documents -> Question -> short Answer (query-aware)

Writes JSONL records with:
  {"id", "question", "golds", "condition", "gold_position", "completion",
   "pred", "quote", "quote_from_gold", "em", "subspan_em", "f1", "refusal",
   "prompt_tokens", "output_tokens"}
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import sys
import time
from typing import Any

import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (  # noqa: E402
    exact_match,
    extract_answer,
    extract_quote,
    is_refusal,
    quote_matches_context,
    subspan_exact_match,
    token_f1,
)
from download_data import ROOT, resolve_path  # noqa: E402

SYSTEM_PROMPT = (
    "You are a helpful assistant that answers questions accurately based only on the provided documents."
)

BASELINE_INSTR = (
    "Answer the question using only the documents above. "
    "Give a concise, short answer on a single line beginning with 'Answer:'. "
    "If the answer is not present in the documents, write 'Answer: I do not know.'"
)

QUOTE_FIRST_INSTR = (
    "First, quote verbatim the single sentence from the documents above that is most relevant to the question "
    "on a line beginning with 'Quote:'. "
    "Then, on a new line beginning with 'Answer:', give a concise, short answer to the question. "
    "Use only the documents above. If the answer is not present in the documents, write 'Answer: I do not know.'"
)

QUERY_FIRST_INSTR = BASELINE_INSTR


def build_prompt(question: str, docs: list[str], condition: str, tokenizer: Any) -> str:
    """Build a chat-templated prompt with numbered documents."""
    doc_blocks = [f"[Document {i}]\n{d}" for i, d in enumerate(docs, start=1)]
    docs_text = "\n\n".join(doc_blocks)

    if condition == "baseline":
        user_content = f"{docs_text}\n\nQuestion: {question}\n\n{BASELINE_INSTR}"
    elif condition == "quote_first":
        user_content = f"{docs_text}\n\nQuestion: {question}\n\n{QUOTE_FIRST_INSTR}"
    elif condition == "query_first":
        user_content = (
            f"Question: {question}\n\n"
            f"Read the following documents carefully to answer the question above.\n\n"
            f"{docs_text}\n\n"
            f"Question: {question}\n\n{QUERY_FIRST_INSTR}"
        )
    else:
        raise ValueError(f"Unknown condition: {condition}")

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
    template_kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    # For Qwen3 / hybrid thinking models, allow disabling thinking via config if supported.
    sig = inspect.signature(tokenizer.apply_chat_template)
    if "enable_thinking" in sig.parameters:
        template_kwargs["enable_thinking"] = False
    return tokenizer.apply_chat_template(messages, **template_kwargs)


def load_model(cfg: dict, model_override: str | None = None):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    name = model_override or cfg["model"]["name"]
    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    tf_major = int(transformers.__version__.split(".")[0])
    kwargs: dict[str, Any] = {
        "device_map": "auto",
        "low_cpu_mem_usage": True,
        "attn_implementation": cfg["model"].get("attn_implementation", "sdpa"),
    }
    if tf_major >= 5:
        kwargs["dtype"] = dtype
        # Disable auto hub-kernel loading (liger-kernels requires triton, unavailable on Windows).
        kwargs["use_kernels"] = False
    else:
        kwargs["torch_dtype"] = dtype

    if cfg["model"].get("load_in_4bit", False):
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )

    tokenizer = AutoTokenizer.from_pretrained(name)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(name, **kwargs)
    model.eval()
    # Clean greedy generation defaults to avoid noisy warnings when do_sample=False.
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.do_sample = False
        for attr in ("temperature", "top_p", "top_k"):
            if hasattr(model.generation_config, attr):
                setattr(model.generation_config, attr, None)
    return model, tokenizer


def generate_batch(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    max_new_tokens: int,
) -> list[tuple[str, int, int]]:
    """Generate completions for a batch of prompts with automatic OOM fallback."""
    import torch

    inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
    padded_input_len = inputs["input_ids"].shape[1]
    prompt_lens = inputs["attention_mask"].sum(dim=1).tolist()

    try:
        with torch.inference_mode():
            out = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        results: list[tuple[str, int, int]] = []
        for idx in range(len(prompts)):
            new_tokens = out[idx, padded_input_len:]
            # Count non-pad/non-eos generated tokens for diagnostics.
            completion = tokenizer.decode(new_tokens, skip_special_tokens=True)
            n_out = int((new_tokens != tokenizer.pad_token_id).sum().item())
            results.append((completion, int(prompt_lens[idx]), n_out))
        del inputs, out
        return results
    except torch.cuda.OutOfMemoryError:
        del inputs
        torch.cuda.empty_cache()
        if len(prompts) == 1:
            raise
        mid = len(prompts) // 2
        print(f"[OOM] Splitting batch of {len(prompts)} into {mid} + {len(prompts) - mid}", flush=True)
        return generate_batch(model, tokenizer, prompts[:mid], max_new_tokens) + generate_batch(
            model, tokenizer, prompts[mid:], max_new_tokens
        )


def main() -> None:
    import torch

    parser = argparse.ArgumentParser(description="Run batched Lost-in-the-Middle inference.")
    parser.add_argument("--config", default=os.path.join(ROOT, "config.yaml"))
    parser.add_argument("--questions", default=None, help="Path to questions.jsonl")
    parser.add_argument("--output", default=None, help="Path to output results.jsonl")
    parser.add_argument("--model", default=None, help="Override model name")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None, help="Limit to first N questions")
    parser.add_argument("--conditions", nargs="+", default=None)
    parser.add_argument("--positions", nargs="+", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing output file")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    torch.manual_seed(int(cfg["seed"]))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(cfg["seed"]))

    out_dir = resolve_path(cfg["output_dir"])
    os.makedirs(out_dir, exist_ok=True)
    questions_path = resolve_path(args.questions) if args.questions else os.path.join(out_dir, "questions.jsonl")
    out_path = resolve_path(args.output) if args.output else os.path.join(out_dir, "results.jsonl")

    questions: list[dict] = []
    with open(questions_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                questions.append(json.loads(line))
    if args.limit is not None:
        questions = questions[: args.limit]

    positions = args.positions if args.positions is not None else [int(p) for p in cfg["experiment"]["gold_positions"]]
    conditions = args.conditions if args.conditions is not None else list(cfg["experiment"]["conditions"])
    batch_size = int(args.batch_size or cfg["model"].get("batch_size", 4))
    max_new_default = int(cfg["model"].get("max_new_tokens", 160))
    max_new_by_cond = {
        "baseline": int(cfg["model"].get("max_new_tokens_short", 64)),
        "query_first": int(cfg["model"].get("max_new_tokens_short", 64)),
        "quote_first": int(cfg["model"].get("max_new_tokens_quote", max_new_default)),
    }

    if args.overwrite and os.path.exists(out_path):
        os.remove(out_path)

    done: set[tuple[str, str, int]] = set()
    if os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                    done.add((r["id"], r["condition"], int(r["gold_position"])))
                except (json.JSONDecodeError, KeyError):
                    continue

    model_name = args.model or cfg["model"]["name"]
    total = len(questions) * len(positions) * len(conditions)
    print(
        f"Model: {model_name} | Questions: {len(questions)} | Conditions: {conditions} | "
        f"Positions: {positions} | Batch size: {batch_size}",
        flush=True,
    )
    print(f"Resume: {len(done)} / {total} records already computed.", flush=True)

    if len(done) >= total:
        print("All requested records already exist. Nothing to run.")
        return

    model, tokenizer = load_model(cfg, model_override=model_name)

    n_done = len(done)
    n_new = 0
    t0 = time.time()

    with open(out_path, "a", encoding="utf-8") as fout:
        for q in questions:
            base_docs = [q["gold_context"]] + q["distractors"]
            n_docs = len(base_docs)
            for condition in conditions:
                max_new = max_new_by_cond.get(condition, max_new_default)
                pending_positions = [pos for pos in positions if (q["id"], condition, pos) not in done]
                # Batch positions of the same (question, condition) together so all prompts
                # in a batch share virtually identical token lengths (minimal padding overhead).
                for start in range(0, len(pending_positions), batch_size):
                    pos_chunk = pending_positions[start : start + batch_size]
                    prompts: list[str] = []
                    for pos in pos_chunk:
                        if not (1 <= pos <= n_docs):
                            raise ValueError(f"gold_position {pos} out of range 1..{n_docs}")
                        ordered = list(base_docs)
                        gold = ordered.pop(0)
                        ordered.insert(pos - 1, gold)
                        prompts.append(build_prompt(q["question"], ordered, condition, tokenizer))

                    batch_outputs = generate_batch(model, tokenizer, prompts, max_new)
                    for pos, (completion, p_toks, o_toks) in zip(pos_chunk, batch_outputs):
                        pred = extract_answer(completion, condition)
                        quote = extract_quote(completion) if condition == "quote_first" else ""
                        q_from_gold = int(quote_matches_context(quote, q["gold_context"])) if quote else 0
                        refusal = int(is_refusal(pred) or (not pred and is_refusal(completion)))
                        rec = {
                            "id": q["id"],
                            "model": model_name,
                            "question": q["question"],
                            "golds": q["golds"],
                            "condition": condition,
                            "gold_position": pos,
                            "n_docs": n_docs,
                            "completion": completion,
                            "pred": pred,
                            "quote": quote,
                            "quote_from_gold": q_from_gold,
                            "em": int(exact_match(pred, q["golds"])),
                            "subspan_em": int(subspan_exact_match(pred, q["golds"])),
                            "f1": round(token_f1(pred, q["golds"]), 4),
                            "refusal": refusal,
                            "prompt_tokens": p_toks,
                            "output_tokens": o_toks,
                        }
                        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        done.add((q["id"], condition, pos))
                        n_done += 1
                        n_new += 1
                    fout.flush()

                    if n_new % 20 < len(pos_chunk) or n_done == total:
                        elapsed = time.time() - t0
                        rate = n_new / max(elapsed, 1e-9)
                        remaining = max(total - n_done, 0)
                        eta_min = remaining / max(rate, 1e-9) / 60.0
                        print(
                            f"[{n_done}/{total}] +{n_new} new | {rate:.2f} rec/s | ETA {eta_min:.1f} min",
                            flush=True,
                        )

    elapsed_total = time.time() - t0
    print(f"Done: wrote {n_new} new records ({n_done} total) to {out_path} in {elapsed_total / 60:.1f} min.")


if __name__ == "__main__":
    main()
