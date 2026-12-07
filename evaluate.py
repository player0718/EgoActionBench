"""Evaluate model predictions on EgoActionBench."""

import argparse
import json
import os
import sqlite3
from fractions import Fraction
from pathlib import Path
from tempfile import NamedTemporaryFile

from egoactionbench.evaluator import evaluate_files
from egoactionbench.inputs import ContractError


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True, help="HF annotations.jsonl")
    parser.add_argument(
        "--predictions", type=Path, required=True, help="One predicted action per JSONL row"
    )
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="Scorecard and reusable Judge responses"
    )
    parser.add_argument(
        "--judge-url", default="http://localhost:8000/v1", help="OpenAI-compatible vLLM base URL"
    )
    parser.add_argument("--judge-model", default="Qwen3-32B", help="Served model name")
    parser.add_argument("--max-tokens", default=8192, type=int, help="Maximum Judge output tokens")
    parser.add_argument("--workers", default=32, type=int, help="Concurrent Judge requests")
    parser.add_argument(
        "--overlap", default="0.5", type=Fraction, help="Minimum overlap / shorter interval"
    )
    parser.add_argument(
        "--offline", action="store_true", help="Use saved judgments from the output directory"
    )
    args = parser.parse_args()
    if not 0 < args.overlap <= 1 or args.workers < 1 or args.max_tokens < 1:
        parser.error("overlap must be in (0, 1], and workers and max-tokens must be positive")
    try:
        report = evaluate_files(
            args.annotations,
            args.predictions,
            args.output_dir,
            judge_url=None if args.offline else args.judge_url,
            judge_model=args.judge_model,
            max_tokens=args.max_tokens,
            workers=args.workers,
            overlap=args.overlap,
        )
        with NamedTemporaryFile("w", dir=args.output_dir, delete=False, encoding="utf-8") as out:
            json.dump(report, out, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            out.write("\n")
        path = args.output_dir / "scores.json"
        os.replace(out.name, path)
        print(json.dumps(report["scores"], indent=2))
        print(f"Scorecard: {path}")
    except (ContractError, OSError, sqlite3.Error) as exc:
        parser.exit(1, f"Evaluation failed: {exc}\n")


if __name__ == "__main__":
    main()
