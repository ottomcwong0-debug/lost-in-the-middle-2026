"""Aggregate results.jsonl into publication-ready tables, statistical tests, and figures.

Deterministic given the same results.jsonl (fixed bootstrap seed).

Outputs (under outputs/ by default):
  table1_position_breakdown.csv   - Per condition x position metrics + 95% CIs
  table1_latex.tex                - Ready-to-include IEEE booktabs LaTeX table
  figure1_ucurve.png / .pdf       - Main U-curve (Subspan EM + Error/Refusal rates)
  figure2_metrics_detail.png/.pdf - Strict EM, Token F1, and Quote-First grounding diagnostic
  summary.json                    - Full summary stats, U-curve depth, paired tests
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from download_data import ROOT, resolve_path  # noqa: E402

BOOTSTRAP_SEED = 42
N_BOOTSTRAP = 5000


def load_results(path: str) -> list[dict]:
    rows: list[dict] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def bootstrap_mean_ci(values: list[float], n_boot: int = N_BOOTSTRAP, seed: int = BOOTSTRAP_SEED) -> tuple[float, float, float]:
    """Return (mean, ci95_low, ci95_high) via deterministic percentile bootstrap."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return (float("nan"), float("nan"), float("nan"))
    mean = float(arr.mean())
    if arr.size == 1 or float(arr.std()) == 0.0:
        return (mean, mean, mean)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    boot_means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return (mean, float(lo), float(hi))


def paired_bootstrap_diff(
    a_vals: list[float],
    b_vals: list[float],
    n_boot: int = N_BOOTSTRAP,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, float]:
    """Paired bootstrap for mean(a - b), 95% CI, and two-sided p-value."""
    a = np.asarray(a_vals, dtype=np.float64)
    b = np.asarray(b_vals, dtype=np.float64)
    assert a.shape == b.shape
    diff = a - b
    obs = float(diff.mean())
    if diff.size <= 1 or float(diff.std()) == 0.0:
        return {"diff": obs, "ci95_lo": obs, "ci95_hi": obs, "p_value": 1.0 if obs == 0.0 else 0.0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diff.size, size=(n_boot, diff.size))
    boot_means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    # Two-sided bootstrap p-value via centered shift or sign proportion
    p_le = float(np.mean(boot_means <= 0.0))
    p_ge = float(np.mean(boot_means >= 0.0))
    p_two = min(1.0, 2.0 * min(p_le, p_ge))
    return {"diff": obs, "ci95_lo": float(lo), "ci95_hi": float(hi), "p_value": p_two}


def exact_mcnemar_pvalue(b: int, c: int) -> float:
    """Exact two-sided McNemar binomial test p-value for discordant pairs (b, c)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Sum_{i=0..k} C(n, i) * 0.5^n in log space to avoid overflow for large n.
    log_half_n = -n * math.log(2.0)
    log_n_fact = math.lgamma(n + 1)
    tail = 0.0
    for i in range(k + 1):
        log_term = log_n_fact - math.lgamma(i + 1) - math.lgamma(n - i + 1) + log_half_n
        tail += math.exp(log_term)
    return min(1.0, 2.0 * tail)


def paired_mcnemar(a_bin: list[int], b_bin: list[int]) -> dict[str, float | int]:
    """Compare paired binary outcomes a vs b (returns delta = mean(a) - mean(b) and exact p)."""
    assert len(a_bin) == len(b_bin)
    n = len(a_bin)
    n10 = sum(1 for x, y in zip(a_bin, b_bin) if x == 1 and y == 0)
    n01 = sum(1 for x, y in zip(a_bin, b_bin) if x == 0 and y == 1)
    delta = (sum(a_bin) - sum(b_bin)) / max(n, 1)
    return {
        "n": n,
        "a_wins": n10,
        "b_wins": n01,
        "delta": round(delta, 4),
        "delta_pp": round(100.0 * delta, 2),
        "p_value": round(exact_mcnemar_pvalue(n10, n01), 6),
    }


def _hallucination_flag(r: dict) -> int:
    """Wrong answer without refusal: neither correct (Subspan EM) nor refusal."""
    return int(not r["refusal"] and not r["subspan_em"])


def compute_stats(rows: list[dict]) -> dict:
    """Compute per-(condition, position) statistics and paired hypothesis tests."""
    by_cp: dict[tuple[str, int], list[dict]] = defaultdict(list)
    by_c_q_p: dict[str, dict[str, dict[int, dict]]] = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        cond = r["condition"]
        pos = int(r["gold_position"])
        by_cp[(cond, pos)].append(r)
        by_c_q_p[cond][r["id"]][pos] = r

    conditions = sorted({k[0] for k in by_cp})
    positions = sorted({k[1] for k in by_cp})

    # Define edges vs middle positions cleanly for any n_docs.
    edge_positions = [positions[0], positions[-1]] if len(positions) >= 2 else positions
    if len(positions) >= 4:
        # Middle ~40% of positions (e.g., [4, 5, 6, 7] for 1..10).
        lo_idx = len(positions) // 3
        hi_idx = len(positions) - lo_idx
        middle_positions = positions[lo_idx:hi_idx]
    else:
        middle_positions = positions[1:-1] if len(positions) >= 3 else positions

    cell_stats: dict[str, dict] = {}
    for cond in conditions:
        for pos in positions:
            rs = by_cp.get((cond, pos), [])
            if not rs:
                continue
            sub_vals = [float(r["subspan_em"]) for r in rs]
            em_vals = [float(r["em"]) for r in rs]
            f1_vals = [float(r["f1"]) for r in rs]
            ref_vals = [float(r["refusal"]) for r in rs]
            hal_vals = [float(_hallucination_flag(r)) for r in rs]
            qfg_vals = [float(r.get("quote_from_gold", 0)) for r in rs]

            sub_m, sub_lo, sub_hi = bootstrap_mean_ci(sub_vals, seed=BOOTSTRAP_SEED + pos)
            em_m, em_lo, em_hi = bootstrap_mean_ci(em_vals, seed=BOOTSTRAP_SEED + 100 + pos)
            f1_m, f1_lo, f1_hi = bootstrap_mean_ci(f1_vals, seed=BOOTSTRAP_SEED + 200 + pos)
            ref_m, ref_lo, ref_hi = bootstrap_mean_ci(ref_vals, seed=BOOTSTRAP_SEED + 300 + pos)
            hal_m, hal_lo, hal_hi = bootstrap_mean_ci(hal_vals, seed=BOOTSTRAP_SEED + 400 + pos)

            cell_stats[f"{cond}|{pos}"] = {
                "condition": cond,
                "gold_position": pos,
                "n": len(rs),
                "subspan_em_pct": round(100.0 * sub_m, 2),
                "subspan_em_ci95": [round(100.0 * sub_lo, 2), round(100.0 * sub_hi, 2)],
                "em_pct": round(100.0 * em_m, 2),
                "em_ci95": [round(100.0 * em_lo, 2), round(100.0 * em_hi, 2)],
                "mean_f1": round(f1_m, 4),
                "f1_ci95": [round(f1_lo, 4), round(f1_hi, 4)],
                "refusal_pct": round(100.0 * ref_m, 2),
                "refusal_ci95": [round(100.0 * ref_lo, 2), round(100.0 * ref_hi, 2)],
                "hallucination_pct": round(100.0 * hal_m, 2),
                "hallucination_ci95": [round(100.0 * hal_lo, 2), round(100.0 * hal_hi, 2)],
                "quote_from_gold_pct": round(100.0 * float(np.mean(qfg_vals)), 2) if cond == "quote_first" else None,
                "mean_prompt_tokens": round(float(np.mean([r["prompt_tokens"] for r in rs])), 1),
                "mean_output_tokens": round(float(np.mean([r.get("output_tokens", 0) for r in rs])), 1),
            }

    # Condition-level summaries & U-curve depth (Edges minus Middle) via paired question averages.
    condition_summaries: dict[str, dict] = {}
    for cond in conditions:
        all_rs = [r for pos in positions for r in by_cp.get((cond, pos), [])]
        q_ids = sorted(
            qid
            for qid, pmap in by_c_q_p[cond].items()
            if all(p in pmap for p in edge_positions) and all(p in pmap for p in middle_positions)
        )
        edge_sub = [float(np.mean([by_c_q_p[cond][q][p]["subspan_em"] for p in edge_positions])) for q in q_ids]
        mid_sub = [float(np.mean([by_c_q_p[cond][q][p]["subspan_em"] for p in middle_positions])) for q in q_ids]
        edge_em = [float(np.mean([by_c_q_p[cond][q][p]["em"] for p in edge_positions])) for q in q_ids]
        mid_em = [float(np.mean([by_c_q_p[cond][q][p]["em"] for p in middle_positions])) for q in q_ids]
        edge_f1 = [float(np.mean([by_c_q_p[cond][q][p]["f1"] for p in edge_positions])) for q in q_ids]
        mid_f1 = [float(np.mean([by_c_q_p[cond][q][p]["f1"] for p in middle_positions])) for q in q_ids]
        edge_ref = [float(np.mean([by_c_q_p[cond][q][p]["refusal"] for p in edge_positions])) for q in q_ids]
        mid_ref = [float(np.mean([by_c_q_p[cond][q][p]["refusal"] for p in middle_positions])) for q in q_ids]

        drop_sub = paired_bootstrap_diff(edge_sub, mid_sub)
        drop_em = paired_bootstrap_diff(edge_em, mid_em)
        drop_f1 = paired_bootstrap_diff(edge_f1, mid_f1)
        spike_ref = paired_bootstrap_diff(mid_ref, edge_ref)

        # Also exact McNemar for pos_first vs mid_center, pos_last vs mid_center.
        mid_center = positions[len(positions) // 2 - (1 if len(positions) % 2 == 0 else 0)]
        p_first, p_last = positions[0], positions[-1]
        q_pos_paired = [
            q for q in q_ids if p_first in by_c_q_p[cond][q] and mid_center in by_c_q_p[cond][q] and p_last in by_c_q_p[cond][q]
        ]
        mcn_first_mid = paired_mcnemar(
            [int(by_c_q_p[cond][q][p_first]["subspan_em"]) for q in q_pos_paired],
            [int(by_c_q_p[cond][q][mid_center]["subspan_em"]) for q in q_pos_paired],
        )
        mcn_last_mid = paired_mcnemar(
            [int(by_c_q_p[cond][q][p_last]["subspan_em"]) for q in q_pos_paired],
            [int(by_c_q_p[cond][q][mid_center]["subspan_em"]) for q in q_pos_paired],
        )

        condition_summaries[cond] = {
            "n_records": len(all_rs),
            "overall_subspan_em_pct": round(100.0 * float(np.mean([r["subspan_em"] for r in all_rs])), 2),
            "overall_em_pct": round(100.0 * float(np.mean([r["em"] for r in all_rs])), 2),
            "overall_mean_f1": round(float(np.mean([r["f1"] for r in all_rs])), 4),
            "overall_refusal_pct": round(100.0 * float(np.mean([r["refusal"] for r in all_rs])), 2),
            "overall_hallucination_pct": round(100.0 * float(np.mean([_hallucination_flag(r) for r in all_rs])), 2),
            "overall_quote_from_gold_pct": (
                round(100.0 * float(np.mean([r.get("quote_from_gold", 0) for r in all_rs])), 2)
                if cond == "quote_first"
                else None
            ),
            "mean_prompt_tokens": round(float(np.mean([r["prompt_tokens"] for r in all_rs])), 1),
            "mean_output_tokens": round(float(np.mean([r.get("output_tokens", 0) for r in all_rs])), 1),
            "edge_positions": edge_positions,
            "middle_positions": middle_positions,
            "edge_subspan_em_pct": round(100.0 * float(np.mean(edge_sub)), 2) if edge_sub else None,
            "middle_subspan_em_pct": round(100.0 * float(np.mean(mid_sub)), 2) if mid_sub else None,
            "u_curve_drop_subspan_em_pp": {
                "diff_pp": round(100.0 * drop_sub["diff"], 2),
                "ci95_pp": [round(100.0 * drop_sub["ci95_lo"], 2), round(100.0 * drop_sub["ci95_hi"], 2)],
                "p_value": round(drop_sub["p_value"], 6),
            },
            "u_curve_drop_em_pp": {
                "diff_pp": round(100.0 * drop_em["diff"], 2),
                "ci95_pp": [round(100.0 * drop_em["ci95_lo"], 2), round(100.0 * drop_em["ci95_hi"], 2)],
                "p_value": round(drop_em["p_value"], 6),
            },
            "u_curve_drop_f1": {
                "diff": round(drop_f1["diff"], 4),
                "ci95": [round(drop_f1["ci95_lo"], 4), round(drop_f1["ci95_hi"], 4)],
                "p_value": round(drop_f1["p_value"], 6),
            },
            "middle_refusal_spike_pp": {
                "diff_pp": round(100.0 * spike_ref["diff"], 2),
                "ci95_pp": [round(100.0 * spike_ref["ci95_lo"], 2), round(100.0 * spike_ref["ci95_hi"], 2)],
                "p_value": round(spike_ref["p_value"], 6),
            },
            f"mcnemar_pos{p_first}_vs_pos{mid_center}_subspan_em": mcn_first_mid,
            f"mcnemar_pos{p_last}_vs_pos{mid_center}_subspan_em": mcn_last_mid,
        }

    # Cross-condition paired comparisons (quote_first vs baseline, and any other pairs vs baseline).
    comparisons: dict[str, dict] = {}
    if "baseline" in conditions:
        for other in conditions:
            if other == "baseline":
                continue
            shared_qs = sorted(set(by_c_q_p["baseline"]) & set(by_c_q_p[other]))
            # Overall paired bootstrap across per-question averages
            other_all_sub, base_all_sub = [], []
            other_mid_sub, base_mid_sub = [], []
            other_all_ref, base_all_ref = [], []
            other_mid_ref, base_mid_ref = [], []
            other_all_f1, base_all_f1 = [], []
            other_drop, base_drop = [], []
            for q in shared_qs:
                pb = by_c_q_p["baseline"][q]
                po = by_c_q_p[other][q]
                shared_p = [p for p in positions if p in pb and p in po]
                if not shared_p:
                    continue
                other_all_sub.append(float(np.mean([po[p]["subspan_em"] for p in shared_p])))
                base_all_sub.append(float(np.mean([pb[p]["subspan_em"] for p in shared_p])))
                other_all_ref.append(float(np.mean([po[p]["refusal"] for p in shared_p])))
                base_all_ref.append(float(np.mean([pb[p]["refusal"] for p in shared_p])))
                other_all_f1.append(float(np.mean([po[p]["f1"] for p in shared_p])))
                base_all_f1.append(float(np.mean([pb[p]["f1"] for p in shared_p])))
                if all(p in pb and p in po for p in middle_positions):
                    other_mid_sub.append(float(np.mean([po[p]["subspan_em"] for p in middle_positions])))
                    base_mid_sub.append(float(np.mean([pb[p]["subspan_em"] for p in middle_positions])))
                    other_mid_ref.append(float(np.mean([po[p]["refusal"] for p in middle_positions])))
                    base_mid_ref.append(float(np.mean([pb[p]["refusal"] for p in middle_positions])))
                if all(p in pb and p in po for p in edge_positions) and all(p in pb and p in po for p in middle_positions):
                    od = float(np.mean([po[p]["subspan_em"] for p in edge_positions])) - float(
                        np.mean([po[p]["subspan_em"] for p in middle_positions])
                    )
                    bd = float(np.mean([pb[p]["subspan_em"] for p in edge_positions])) - float(
                        np.mean([pb[p]["subspan_em"] for p in middle_positions])
                    )
                    other_drop.append(od)
                    base_drop.append(bd)

            def _fmt_pp(d: dict[str, float]) -> dict:
                return {
                    "diff_pp": round(100.0 * d["diff"], 2),
                    "ci95_pp": [round(100.0 * d["ci95_lo"], 2), round(100.0 * d["ci95_hi"], 2)],
                    "p_value": round(d["p_value"], 6),
                }

            mid_center = positions[len(positions) // 2 - (1 if len(positions) % 2 == 0 else 0)]
            q_mid_c = [q for q in shared_qs if mid_center in by_c_q_p["baseline"][q] and mid_center in by_c_q_p[other][q]]
            comparisons[f"{other}_vs_baseline"] = {
                "n_shared_questions": len(shared_qs),
                "overall_subspan_em_gain_pp": _fmt_pp(paired_bootstrap_diff(other_all_sub, base_all_sub)),
                "middle_subspan_em_gain_pp": _fmt_pp(paired_bootstrap_diff(other_mid_sub, base_mid_sub)),
                "overall_f1_gain": {
                    k: round(v, 4) if k != "p_value" else round(v, 6)
                    for k, v in paired_bootstrap_diff(other_all_f1, base_all_f1).items()
                },
                "overall_refusal_change_pp": _fmt_pp(paired_bootstrap_diff(other_all_ref, base_all_ref)),
                "middle_refusal_change_pp": _fmt_pp(paired_bootstrap_diff(other_mid_ref, base_mid_ref)),
                # Negative value means `other` has a SHALLOWER U-curve drop than baseline.
                "u_curve_depth_change_pp": _fmt_pp(paired_bootstrap_diff(other_drop, base_drop)),
                f"mcnemar_pos{mid_center}_subspan_em": paired_mcnemar(
                    [int(by_c_q_p[other][q][mid_center]["subspan_em"]) for q in q_mid_c],
                    [int(by_c_q_p["baseline"][q][mid_center]["subspan_em"]) for q in q_mid_c],
                ),
            }

    return {
        "model": rows[0].get("model", "unknown") if rows else "unknown",
        "n_questions": len({r["id"] for r in rows}),
        "n_records": len(rows),
        "conditions": conditions,
        "positions": positions,
        "edge_positions": edge_positions,
        "middle_positions": middle_positions,
        "condition_summaries": condition_summaries,
        "comparisons": comparisons,
        "by_condition_position": cell_stats,
    }


def write_csv(summary: dict, out_path: str) -> None:
    fields = [
        "condition",
        "gold_position",
        "n",
        "subspan_em_%",
        "subspan_em_ci95_lo",
        "subspan_em_ci95_hi",
        "exact_match_%",
        "mean_f1",
        "refusal_rate_%",
        "hallucination_rate_%",
        "quote_from_gold_%",
        "mean_prompt_tokens",
        "mean_output_tokens",
    ]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(fields)
        for cond in summary["conditions"]:
            for pos in summary["positions"]:
                c = summary["by_condition_position"].get(f"{cond}|{pos}")
                if not c:
                    continue
                w.writerow([
                    cond,
                    pos,
                    c["n"],
                    c["subspan_em_pct"],
                    c["subspan_em_ci95"][0],
                    c["subspan_em_ci95"][1],
                    c["em_pct"],
                    round(c["mean_f1"], 3),
                    c["refusal_pct"],
                    c["hallucination_pct"],
                    "" if c["quote_from_gold_pct"] is None else c["quote_from_gold_pct"],
                    c["mean_prompt_tokens"],
                    c["mean_output_tokens"],
                ])


def write_latex_table(summary: dict, out_path: str) -> None:
    """Write a clean IEEE-compatible booktabs LaTeX Table 1."""
    lines = [
        "% Auto-generated by src/analyze.py",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Position-wise performance on SQuAD v2 (10 documents per prompt, $N="
        + str(summary["n_questions"])
        + r"$ questions, \texttt{"
        + summary["model"].replace("_", r"\_")
        + r"}). Subspan EM + Refusal + Hallucination $= 100\%$.}",
        r"\label{tab:position_breakdown}",
        r"\begin{tabular}{lrrrrrrrr}",
        r"\toprule",
        r"Condition & Pos. & Subspan EM (\%) & EM (\%) & F1 & Refusal (\%) & Halluc. (\%) & Gold Quote (\%) & Prompt Tok. \\",
        r"\midrule",
    ]
    for ci, cond in enumerate(summary["conditions"]):
        label = cond.replace("_", r"\_")
        for pos in summary["positions"]:
            c = summary["by_condition_position"].get(f"{cond}|{pos}")
            if not c:
                continue
            qfg = "--" if c["quote_from_gold_pct"] is None else f"{c['quote_from_gold_pct']:.1f}"
            lines.append(
                f"{label} & {pos} & {c['subspan_em_pct']:.1f} & {c['em_pct']:.1f} & "
                f"{c['mean_f1']:.3f} & {c['refusal_pct']:.1f} & {c['hallucination_pct']:.1f} & "
                f"{qfg} & {c['mean_prompt_tokens']:.0f} \\\\"
            )
        cs = summary["condition_summaries"][cond]
        qfg_all = "--" if cs["overall_quote_from_gold_pct"] is None else f"{cs['overall_quote_from_gold_pct']:.1f}"
        lines.append(r"\midrule")
        lines.append(
            f"\\textbf{{{label} (Avg)}} & All & \\textbf{{{cs['overall_subspan_em_pct']:.1f}}} & "
            f"{cs['overall_em_pct']:.1f} & {cs['overall_mean_f1']:.3f} & "
            f"{cs['overall_refusal_pct']:.1f} & {cs['overall_hallucination_pct']:.1f} & "
            f"{qfg_all} & {cs['mean_prompt_tokens']:.0f} \\\\"
        )
        if ci < len(summary["conditions"]) - 1:
            lines.append(r"\midrule")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def make_figures(summary: dict, out_dir: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 10.5,
        "axes.titlesize": 11.5,
        "axes.labelsize": 10.5,
        "legend.fontsize": 9.5,
        "figure.titlesize": 12.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    positions = summary["positions"]
    conditions = summary["conditions"]
    styles = {
        "baseline": {"marker": "o", "ls": "-", "color": "#1f77b4", "label": "Baseline"},
        "quote_first": {"marker": "s", "ls": "--", "color": "#d62728", "label": "Quote-First"},
        "query_first": {"marker": "^", "ls": "-.", "color": "#2ca02c", "label": "Query-First"},
    }

    # ---- Figure 1: Main U-curve (Subspan EM + Error Breakdown) ----
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.3))

    # Panel A: Subspan EM with 95% bootstrap CI band
    ax = axes[0]
    for cond in conditions:
        st = styles.get(cond, {"marker": "o", "ls": "-", "color": "gray", "label": cond})
        ys, los, his = [], [], []
        for pos in positions:
            c = summary["by_condition_position"].get(f"{cond}|{pos}")
            ys.append(c["subspan_em_pct"] if c else float("nan"))
            los.append(c["subspan_em_ci95"][0] if c else float("nan"))
            his.append(c["subspan_em_ci95"][1] if c else float("nan"))
        ax.plot(positions, ys, marker=st["marker"], linestyle=st["ls"], color=st["color"], lw=2.0, ms=6, label=st["label"])
        ax.fill_between(positions, los, his, color=st["color"], alpha=0.14)
    ax.set_title("(a) Subspan Exact Match vs. Gold Position")
    ax.set_xlabel("Gold paragraph position (1 = first, 10 = last)")
    ax.set_ylabel("Subspan Exact Match (%)")
    ax.set_xticks(positions)
    ax.set_ylim(50, 100)
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False, loc="lower left")

    # Panel B: Refusal Rate (solid) and Hallucination Rate (dotted)
    ax = axes[1]
    for cond in conditions:
        st = styles.get(cond, {"marker": "o", "ls": "-", "color": "gray", "label": cond})
        refs, ref_lo, ref_hi, hals = [], [], [], []
        for pos in positions:
            c = summary["by_condition_position"].get(f"{cond}|{pos}")
            refs.append(c["refusal_pct"] if c else float("nan"))
            ref_lo.append(c["refusal_ci95"][0] if c else float("nan"))
            ref_hi.append(c["refusal_ci95"][1] if c else float("nan"))
            hals.append(c["hallucination_pct"] if c else float("nan"))
        ax.plot(
            positions, refs, marker=st["marker"], linestyle="-", color=st["color"],
            lw=2.0, ms=6, label=f"{st['label']} (Refusal)"
        )
        ax.fill_between(positions, ref_lo, ref_hi, color=st["color"], alpha=0.12)
        ax.plot(
            positions, hals, marker=st["marker"], linestyle=":", color=st["color"],
            lw=1.6, ms=4.5, alpha=0.85, label=f"{st['label']} (Wrong Ans.)"
        )
    ax.set_title("(b) Failure Modes: False Refusal & Wrong Answers")
    ax.set_xlabel("Gold paragraph position (1 = first, 10 = last)")
    ax.set_ylabel("Rate (%)")
    ax.set_xticks(positions)
    ax.set_ylim(0, max(35, min(100, max(
        max(summary["by_condition_position"][k]["refusal_pct"], summary["by_condition_position"][k]["hallucination_pct"])
        for k in summary["by_condition_position"]
    ) + 12)))
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False, ncol=2, fontsize=8.5, loc="upper right")

    fig.suptitle(
        f"Lost in the Middle: {summary['model']} on SQuAD v2 (N={summary['n_questions']}, 10 docs)",
        y=0.99,
    )
    fig.tight_layout()
    for ext in ("png", "pdf"):
        out_p = os.path.join(out_dir, f"figure1_ucurve.{ext}")
        fig.savefig(out_p, dpi=300, bbox_inches="tight")
        print(f"Wrote {out_p}")
    plt.close(fig)

    # ---- Figure 2: Strict EM, Token F1, and Quote Grounding Diagnostic ----
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.2))
    ax = axes[0]
    for cond in conditions:
        st = styles.get(cond, {"marker": "o", "ls": "-", "color": "gray", "label": cond})
        f1s = [100.0 * summary["by_condition_position"][f"{cond}|{p}"]["mean_f1"] for p in positions]
        ems = [summary["by_condition_position"][f"{cond}|{p}"]["em_pct"] for p in positions]
        ax.plot(positions, f1s, marker=st["marker"], linestyle="-", color=st["color"], lw=2.0, ms=6, label=f"{st['label']} (F1)")
        ax.plot(positions, ems, marker=st["marker"], linestyle=":", color=st["color"], lw=1.6, ms=4.5, alpha=0.85, label=f"{st['label']} (Strict EM)")
    ax.set_title("(a) Token F1 and Strict Exact Match")
    ax.set_xlabel("Gold paragraph position (1 = first, 10 = last)")
    ax.set_ylabel("Score (%)")
    ax.set_xticks(positions)
    ax.set_ylim(0, 100)
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False, ncol=2, fontsize=8.5)

    ax = axes[1]
    if "quote_first" in conditions:
        qfg = [summary["by_condition_position"][f"quote_first|{p}"]["quote_from_gold_pct"] for p in positions]
        sub_qf = [summary["by_condition_position"][f"quote_first|{p}"]["subspan_em_pct"] for p in positions]
        ax.plot(positions, qfg, "-D", color="#2ca02c", lw=2.0, ms=6, label="Quote from Gold Doc (%)")
        ax.plot(positions, sub_qf, "--s", color="#d62728", lw=2.0, ms=6, label="Quote-First Subspan EM (%)")
        if "baseline" in conditions:
            sub_bl = [summary["by_condition_position"][f"baseline|{p}"]["subspan_em_pct"] for p in positions]
            ax.plot(positions, sub_bl, "-o", color="#1f77b4", lw=1.8, ms=5.5, alpha=0.8, label="Baseline Subspan EM (%)")
        ax.set_title("(b) Quote-First Mechanism: Gold Quote vs. Accuracy")
        ax.set_xlabel("Gold paragraph position (1 = first, 10 = last)")
        ax.set_ylabel("Rate (%)")
        ax.set_xticks(positions)
        ax.set_ylim(55, 104)
        ax.grid(True, alpha=0.3)
        ax.legend(frameon=False, loc="lower left")
    else:
        ax.axis("off")

    fig.tight_layout()
    for ext in ("png", "pdf"):
        out_p = os.path.join(out_dir, f"figure2_metrics_detail.{ext}")
        fig.savefig(out_p, dpi=300, bbox_inches="tight")
        print(f"Wrote {out_p}")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze Lost-in-the-Middle results.")
    parser.add_argument("--input", default=None, help="Path to results.jsonl (default: outputs/results.jsonl)")
    parser.add_argument("--output-dir", default=None, help="Directory for tables/figures (default: outputs)")
    args = parser.parse_args()

    out_dir = resolve_path(args.output_dir) if args.output_dir else os.path.join(ROOT, "outputs")
    os.makedirs(out_dir, exist_ok=True)
    in_path = resolve_path(args.input) if args.input else os.path.join(out_dir, "results.jsonl")

    rows = load_results(in_path)
    if not rows:
        print(f"No results found at {in_path}. Run src/run_inference.py first.")
        sys.exit(1)

    summary = compute_stats(rows)

    csv_path = os.path.join(out_dir, "table1_position_breakdown.csv")
    write_csv(summary, csv_path)
    print(f"Wrote {csv_path}")

    tex_path = os.path.join(out_dir, "table1_latex.tex")
    write_latex_table(summary, tex_path)
    print(f"Wrote {tex_path}")

    try:
        make_figures(summary, out_dir)
    except ImportError:
        print("matplotlib not installed; skipping figures.")

    summary_path = os.path.join(out_dir, "summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Wrote {summary_path}")

    # Concise console report for quick verification.
    print("\n=== SUMMARY ===")
    for cond, cs in summary["condition_summaries"].items():
        drop = cs["u_curve_drop_subspan_em_pp"]
        print(
            f"{cond:12s} | Overall SubEM={cs['overall_subspan_em_pct']:5.1f}% | "
            f"EM={cs['overall_em_pct']:5.1f}% | F1={cs['overall_mean_f1']:.3f} | "
            f"Refusal={cs['overall_refusal_pct']:4.1f}% | Halluc={cs['overall_hallucination_pct']:4.1f}% | "
            f"Edges={cs['edge_subspan_em_pct']:5.1f}% vs Mid={cs['middle_subspan_em_pct']:5.1f}% "
            f"(Drop={drop['diff_pp']:+.2f} pp, 95% CI {drop['ci95_pp']}, p={drop['p_value']:.4g})"
        )
    for cname, comp in summary["comparisons"].items():
        g_all = comp["overall_subspan_em_gain_pp"]
        g_mid = comp["middle_subspan_em_gain_pp"]
        d_chg = comp["u_curve_depth_change_pp"]
        print(
            f"{cname}: overall SubEM {g_all['diff_pp']:+.2f} pp (p={g_all['p_value']:.4g}) | "
            f"middle SubEM {g_mid['diff_pp']:+.2f} pp (p={g_mid['p_value']:.4g}) | "
            f"U-curve depth change {d_chg['diff_pp']:+.2f} pp (p={d_chg['p_value']:.4g})"
        )


if __name__ == "__main__":
    main()
