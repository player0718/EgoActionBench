"""Coordinate EgoActionBench candidate judging and dataset-level scoring."""

import json
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from fractions import Fraction
from pathlib import Path

from .inputs import index_annotations, prediction_intervals, read_jsonl
from .judge.client import Judge, judge_candidates, open_store
from .scoring import aggregate, candidates, score_video


def evaluate(videos, predictions, threshold, judgments):
    intervals = prediction_intervals(predictions, videos)
    by_video = defaultdict(list)
    for pred in predictions:
        by_video[pred["video_id"]].append(pred)

    selected, matches = [], []
    num_pairs = 0
    for index, vid in enumerate(sorted(videos), start=1):
        video = videos[vid]
        ordered_predictions = sorted(by_video[vid], key=lambda p: p["prediction_id"])
        pairs = candidates(video, ordered_predictions, intervals, threshold)
        rows, matched = score_video(video, pairs, judgments(pairs))
        selected.extend(rows)
        matches.extend(matched)
        num_pairs += len(pairs)
        if index % 100 == 0:
            print(f"Scored {index}/{len(videos)} videos", file=sys.stderr, flush=True)
    return {
        **aggregate(selected, len(predictions), len(matches)),
        "video_count": len(videos),
        "candidate_pair_count": num_pairs,
        "candidate_overlap_threshold": str(threshold),
        "selected": selected,
        "event_matching": matches,
    }


def evaluate_files(
    annotations: Path,
    predictions: Path,
    output_dir: Path,
    *,
    judge_url: str | None,
    judge_model: str,
    max_tokens: int,
    workers: int,
    overlap: Fraction,
):
    videos = index_annotations(read_jsonl(annotations))
    records = list(read_jsonl(predictions))
    judge = None if judge_url is None else Judge(judge_url, judge_model, max_tokens)
    output_dir.mkdir(parents=True, exist_ok=True)
    with closing(open_store(output_dir / "judgments.sqlite", judge)) as db:
        with ThreadPoolExecutor(max_workers=workers) as pool:

            def judgments(pairs):
                return judge_candidates(pairs, db, pool, judge)

            report = evaluate(videos, records, overlap, judgments)
        settings = json.loads(db.execute("SELECT value FROM settings WHERE id=1").fetchone()[0])
    report["judge"] = settings["inference"]
    return report
