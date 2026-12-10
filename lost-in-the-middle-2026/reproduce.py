"""Single-command reproducibility entrypoint for the Lost-in-the-Middle 2026 project.

Usage:
  python reproduce.py                  # Full end-to-end reproduction (download -> sample -> infer -> analyze)
  python reproduce.py --smoke-test     # Fast 10-question, 3-position verification (~1.5 min on RTX 3080)
  python reproduce.py --verify-only    # Re-run analysis on existing outputs/results.jsonl (<3 s)
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable


def run_step(cmd: list[str]) -> None:
    print(f"\n>>> Running: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce Lost-in-the-Middle 2026 results.")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a fast 10-question, 3-position (1, 5, 10) end-to-end check into outputs/smoke_test/.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Re-run src/analyze.py on existing outputs/results.jsonl without GPU inference.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing outputs/results.jsonl instead of resuming.",
    )
    parser.add_argument("--batch-size", type=int, default=None, help="Override inference batch size.")
    args = parser.parse_args()

    if args.verify_only:
        run_step([PY, os.path.join("src", "analyze.py")])
        return

    run_step([PY, os.path.join("src", "download_data.py")])

    if args.smoke_test:
        smoke_dir = os.path.join("outputs", "smoke_test")
        os.makedirs(os.path.join(ROOT, smoke_dir), exist_ok=True)
        q_path = os.path.join(smoke_dir, "questions.jsonl")
        r_path = os.path.join(smoke_dir, "results.jsonl")
        run_step([PY, os.path.join("src", "sample_questions.py"), "--n-questions", "10", "--output", q_path])
        infer_cmd = [
            PY,
            os.path.join("src", "run_inference.py"),
            "--questions", q_path,
            "--output", r_path,
            "--positions", "1", "5", "10",
            "--batch-size", str(args.batch_size or 3),
            "--overwrite",
        ]
        run_step(infer_cmd)
        run_step([PY, os.path.join("src", "analyze.py"), "--input", r_path, "--output-dir", smoke_dir])
        print(f"\nSmoke test succeeded! Outputs written to {smoke_dir}/")
        return

    run_step([PY, os.path.join("src", "sample_questions.py")])
    infer_cmd = [PY, os.path.join("src", "run_inference.py")]
    if args.overwrite:
        infer_cmd.append("--overwrite")
    if args.batch_size is not None:
        infer_cmd.extend(["--batch-size", str(args.batch_size)])
    run_step(infer_cmd)
    run_step([PY, os.path.join("src", "analyze.py")])
    print("\nFull reproduction complete! See outputs/table1_position_breakdown.csv, outputs/figure1_ucurve.png, and outputs/summary.json.")


if __name__ == "__main__":
    main()
