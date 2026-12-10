# Does "Lost in the Middle" Still Happen in 2026 Small/Medium LLMs?

**DASE7506 Final Project — Complete, Reproducible Implementation**

This repository investigates whether positional degradation (*"Lost in the Middle"*, Liu et al., 2024) persists in modern small/medium open-weights LLMs (`Qwen/Qwen2.5-7B-Instruct`), and tests whether an explicit extractive grounding instruction (**Quote-First**: *"First quote the relevant sentence verbatim, then answer"*) eliminates the U-shaped accuracy curve.

---

## Key Verified Results (`N = 200` SQuAD v2 Questions, `10` Documents, `4,000` Generations)

All metrics are generated deterministically from [outputs/results.jsonl](outputs/results.jsonl) via `python src/analyze.py` and recorded in [outputs/summary.json](outputs/summary.json) and [outputs/table1_position_breakdown.csv](outputs/table1_position_breakdown.csv).

| Metric | Baseline Prompt | Quote-First Prompt | Difference (`Quote-First - Baseline`) |
|---|---:|---:|---:|
| **Overall Subspan EM (%)** | 77.50% | **84.95%** | **+7.45 pp** (95% CI `[+3.15, +11.80]`, `p = 0.0008`) |
| **Edges (Pos. 1, 10) Subspan EM (%)** | 86.25% | 85.75% | -0.50 pp |
| **Middle (Pos. 4–7) Subspan EM (%)** | 75.25% | **84.12%** | **+8.88 pp** (95% CI `[+3.62, +14.12]`, `p = 0.0016`) |
| **U-Curve Drop (`Edges - Middle`)** | **+11.00 pp** (`p < 0.0002`) | **+1.62 pp** (`p = 0.331`, n.s.) | **-9.38 pp** (85% reduction, `p < 0.0002`) |
| **Strict SQuAD Exact Match (%)** | 31.30% | **34.15%** | +2.85 pp |
| **Mean Token F1** | 0.5383 | **0.5954** | **+0.0571** (`p = 0.0052`) |
| **False Refusal Rate (%)** | 12.75% | **2.75%** | **-10.00 pp** (`p < 0.0002`) |
| **Wrong-Answer / Hallucination Rate (%)** | 9.75% | 12.30% | +2.55 pp |
| **Gold-Quote Grounding Rate (%)** | — | **98.95%** | — |
| **Mean Prompt Tokens** | 1,828.1 | 1,858.1 | +30.0 tokens |
| **Mean Output Tokens** | 16.5 | 60.5 | +44.0 tokens |

### Main Takeaways
1. **Lost in the Middle persists in `Qwen/Qwen2.5-7B-Instruct`**: Even at ~1.83K prompt tokens with unrelated distractors, baseline Subspan EM drops **11.00 pp** in the middle (`86.25%` edges vs. `75.25%` middle; exact McNemar `pos 1 vs 5`: `p = 0.00031`, `pos 10 vs 5`: `p = 5.0e-6`).
2. **Failure is driven by false abstention, not hallucination**: Baseline false refusals spike from `4.0%–6.0%` at the edges to `15.0%–17.0%` in the middle (`+9.88 pp` middle spike, `p < 0.0002`), while wrong non-refusal answers remain nearly flat (`8.0%–12.5%`).
3. **Quote-First statistically eliminates the U-shaped drop**: Explicit verbatim quoting flattens the Subspan EM U-curve from `+11.00 pp` down to `+1.62 pp` (`p = 0.331`, not statistically different from zero), cuts false refusals by **78%** (`12.75% -> 2.75%`), and locates the gold paragraph **98.95%** of the time across all positions—at the cost of ~44 extra output tokens per query and a modest `+2.55 pp` rise in wrong non-refusal answers.

![Figure 1: U-curve and Failure Mode Decomposition](outputs/figure1_ucurve.png)

---

## Repository Structure

```text
lost-in-the-middle-2026/
├── config.yaml                          # Single source of truth for all experiment settings
├── reproduce.py                         # Single-command reproducibility entrypoint
├── requirements.txt                     # Pinned Python dependencies
├── README.md                            # This file
├── data/
│   └── dev-v2.json                      # Official SQuAD 2.0 dev split (auto-downloaded if missing)
├── src/
│   ├── common.py                        # SQuAD normalization, EM, Subspan EM, F1, refusal & quote diagnostics
│   ├── download_data.py                 # Downloads & caches SQuAD 2.0 dev split
│   ├── sample_questions.py              # Deterministic sampler (zero same-article & zero answer leakage)
│   ├── run_inference.py                 # Batched deterministic greedy inference with resume & OOM fallback
│   └── analyze.py                       # Tables (CSV + LaTeX), 95% bootstrap CIs, McNemar tests, figures
└── outputs/
    ├── questions.jsonl                  # 200 sampled SQuAD v2 questions + 9 clean distractors each
    ├── results.jsonl                    # Complete 4,000-record raw inference outputs
    ├── table1_position_breakdown.csv    # Full condition x position table (Table 1)
    ├── table1_latex.tex                 # IEEE booktabs LaTeX version of Table 1
    ├── figure1_ucurve.png / .pdf        # Main U-curve & failure mode figure (Figure 1)
    ├── figure2_metrics_detail.png/.pdf  # Token F1, Strict EM, and Quote-First grounding (Figure 2)
    └── summary.json                     # Complete numerical summary & hypothesis test results
```

---

## Hardware & Environment Setup

### Tested Reference Environment
- **OS**: Windows 11 (code is cross-platform and tested for Linux/Windows compatibility)
- **GPU**: NVIDIA GeForce RTX 3080 (10 GB VRAM; peaks at ~7.8 GB VRAM with 4-bit NF4 and `batch_size: 2`)
- **Python**: `3.13.14` (compatible with Python `3.10+`)
- **CUDA**: `12.6`
- **Model**: [`Qwen/Qwen2.5-7B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) — **ungated** public weights on HuggingFace Hub (no `HF_TOKEN` required; auto-downloaded on first run, ~15 GB disk space)

### Pinned Dependencies (`requirements.txt`)
- `torch==2.14.1` (`+cu126` wheel on CUDA 12.6)
- `transformers==5.27.0`
- `bitsandbytes==0.50.2`
- `accelerate==1.16.0`
- `huggingface-hub==2.6.0`
- `PyYAML==6.0.4`
- `numpy==2.5.5`
- `matplotlib==3.11.2`

### Installation

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
# .\.venv\Scripts\Activate.ps1

# 2. Install PyTorch matching your CUDA toolkit (example for CUDA 12.6)
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126

# 3. Install remaining pinned dependencies
pip install -r requirements.txt
```

---

## Exact Commands to Reproduce Main Results

### Option 1: Verify Tables, Statistics & Figures from Committed Raw Outputs (< 3 seconds, CPU-only)
Regenerates `table1_position_breakdown.csv`, `table1_latex.tex`, `figure1_ucurve.{png,pdf}`, `figure2_metrics_detail.{png,pdf}`, and `summary.json` directly from the 4,000 committed records in `outputs/results.jsonl`:

```bash
python reproduce.py --verify-only
```

### Option 2: Fast End-to-End Smoke Test (~1.5 minutes on RTX 3080)
Runs the entire pipeline (`download_data` → `sample_questions` → GPU `run_inference` → `analyze`) on 10 questions × 3 positions (`1, 5, 10`) × 2 conditions (`60` generations) into `outputs/smoke_test/` without modifying the main results:

```bash
python reproduce.py --smoke-test
```

### Option 3: Full From-Scratch Reproduction (~60–65 minutes on RTX 3080 10 GB)
Re-runs every stage from scratch (`4,000` greedy generations across `200` questions × `10` positions × `2` conditions):

```bash
python reproduce.py --overwrite
```

Or run each pipeline stage individually:

```bash
# Step 1: Download official SQuAD 2.0 dev split (cached at data/dev-v2.json)
python src/download_data.py

# Step 2: Sample 200 answerable questions + 9 clean cross-article distractors (seed=42)
python src/sample_questions.py

# Step 3: Run batched greedy inference (supports resume if interrupted; pass --overwrite to restart)
python src/run_inference.py --overwrite

# Step 4: Generate Table 1, Figures 1 & 2, and statistical tests in outputs/summary.json
python src/analyze.py
```

---

## Methodological & Reproducibility Safeguards

- **Zero distractor leakage**: `src/sample_questions.py` draws distractors strictly from *other* Wikipedia articles (`title != gold_title`) and excludes any distractor containing a normalized gold answer token subsequence.
- **Unconfounded prompt formatting**: Both `baseline` and `quote_first` instruct the model to produce a concise, short answer prefixed with `Answer:` and use identical refusal instructions (`Answer: I do not know.`), isolating the effect of the `Quote:` grounding step.
- **Multi-metric evaluation & exact error partition**: Every prediction is evaluated by Liu et al. (2024) token-boundary **Subspan Exact Match**, standard SQuAD **Exact Match** (with article stripping), **Token F1**, **False Refusal Rate**, **Wrong-Answer/Hallucination Rate** (`Subspan EM + Refusal + Hallucination = 100%`), and **Gold-Quote Grounding Rate**.
- **Determinism & portability**: Fixed seed (`42`) for question sampling, PyTorch, and bootstrap resampling (`5,000` draws); greedy decoding (`do_sample=False`); `use_kernels=False` in `transformers >= 5` to prevent Triton-only hub-kernel crashes on Windows; automatic batch-splitting on CUDA OOM. *(Note: minor ≤0.5% numeric variance may occur across different GPU architectures or CUDA/bitsandbytes versions due to NF4 kernel rounding.)*
