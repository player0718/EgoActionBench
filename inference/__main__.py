"""Run a video model or export saved responses for EgoActionBench."""

import argparse
import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

from egoactionbench.inputs import read_jsonl

from .api import APIModel, endpoint
from .data import (
    clips_from,
    export_actions,
    export_cohort,
    export_predictions,
    read_records,
    save_json,
)
from .frames import API_FPS

PACKAGE = Path(__file__).parent


def read_models():
    return json.loads((PACKAGE / "models.json").read_text(encoding="utf-8"))


def selected_videos(clips, requested):
    if not requested:
        return set(clips)
    selected = set(requested)
    unknown = selected - clips.keys()
    if unknown:
        raise ValueError(f"Unknown public video ID: {min(unknown)}")
    return selected


def read_aliases(path):
    aliases = {}
    if path:
        for row in read_jsonl(path):
            source = row["source_id"] if "source_id" in row else row["legacy_video_id"]
            if source in aliases:
                raise ValueError(f"Duplicate ID mapping for {source}")
            aliases[source] = row["video_id"]
    return aliases


def generate(args, clips, selected, preset):
    api = preset["family"] == "api"
    if api and not args.api_model:
        raise ValueError("Supply --api-model with the model ID served by your endpoint")
    if not api and (args.api_model or args.base_url):
        raise ValueError("API options require a proprietary model preset")
    if api and (args.checkpoint or args.processor):
        raise ValueError("Checkpoint and processor paths are for open-weight models")
    if preset.get("checkpoint_step") and not args.checkpoint:
        raise ValueError(f"Supply --checkpoint for the trained {preset['label']} weights")

    template = (PACKAGE / "prompts" / "hand-actions.txt").read_text(encoding="utf-8")
    output = args.output_dir
    responses = output / "responses"
    responses.mkdir(parents=True, exist_ok=True)
    settings = {
        "model": args.model,
        "preset": preset,
        "prompt": template,
        "dataset": str(args.dataset.resolve()),
        "checkpoint": str(args.checkpoint.resolve()) if args.checkpoint else None,
        "processor": str(args.processor.resolve()) if args.processor else None,
        "api_model": args.api_model,
        "endpoint": endpoint(preset, args.base_url) if api else None,
        "clips": {v: [clips[v].file_name, clips[v].duration] for v in sorted(selected)},
    }
    if api:
        settings["sampling_fps"] = API_FPS

    # Hold one writer per output directory while issuing model requests.
    with closing(sqlite3.connect(output / "run.lock", timeout=0)) as lock:
        lock.execute("BEGIN IMMEDIATE")
        path = output / "run.json"
        if path.exists():
            previous = json.loads(path.read_text(encoding="utf-8"))
            if api and previous.get("sampling_fps") != API_FPS:
                raise ValueError(
                    "Saved API sampling rate is missing or different. "
                    "Use a new output directory or export saved responses with 'convert'."
                )
            # Compare the recorded template text across both preset layouts.
            previous["preset"].pop("prompt", None)
            previous["preset"].pop("recipe_source", None)
            if previous != settings:
                raise ValueError(
                    "Run settings, clip selection, or durations changed. Use a new output directory."
                )
        else:
            if any(responses.glob("*.json")):
                raise ValueError(
                    "Existing responses have no run settings. Use convert to export them."
                )
            save_json(path, settings)
        runtime = None
        for index, vid in enumerate(sorted(selected), 1):
            dest = responses / (vid + ".json")
            if dest.exists():
                continue
            clip = clips[vid]
            duration = clip.duration
            prompt = template.replace("{duration_sec}", str(duration))
            if runtime is None:
                if api:
                    runtime = APIModel(preset, args.api_model, args.base_url)
                else:
                    from .open_models import OpenModel

                    runtime = OpenModel(preset, args.checkpoint, args.processor)
            result = runtime.generate(args.dataset / clip.file_name, prompt, duration)
            save_json(dest, {"video_id": vid, "duration_s": duration, **result})
            print(f"[{index}/{len(selected)}] {vid}", file=sys.stderr, flush=True)
        output_file = output / "predictions.jsonl"
        count, _ = export_predictions(read_records(responses), clips, selected, output_file)
    return output_file, count


def main():
    models = read_models()
    parser = argparse.ArgumentParser(prog="python -m inference", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="Show the available model presets")
    run = sub.add_parser("run", help="Generate responses and write evaluator-ready predictions")
    convert = sub.add_parser("convert", help="Convert saved model responses offline")
    for command in (run, convert):
        command.add_argument(
            "--dataset",
            type=Path,
            required=True,
            help="HF dataset directory containing metadata.jsonl",
        )
        command.add_argument(
            "--video-id", action="append", help="Restrict to these public IDs (repeatable)"
        )
    run.add_argument("--model", choices=models, required=True)
    run.add_argument("--output-dir", type=Path, required=True)
    run.add_argument("--checkpoint", type=Path, help="Local weight directory")
    run.add_argument("--processor", type=Path, help="Local snapshot of the base processor")
    run.add_argument("--api-model", help="Deployed model ID for an API preset")
    run.add_argument("--base-url", help="Chat Completions base URL for the selected API provider")
    inputs = convert.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--actions", type=Path, help="Existing flat action submission")
    inputs.add_argument(
        "--responses",
        type=Path,
        help="Per-video JSON directory, JSON array or JSONL file",
    )
    convert.add_argument(
        "--id-map", type=Path, help="Optional source-to-public video ID mapping in JSONL"
    )
    target = convert.add_mutually_exclusive_group(required=True)
    target.add_argument("--output", type=Path, help="Strict export for the entire selection")
    target.add_argument(
        "--cohort-dir",
        type=Path,
        help="Export parseable videos, matching annotations and a coverage report",
    )
    args = parser.parse_args()
    if args.command == "list":
        for key, preset in models.items():
            label = preset["label"]
            if preset.get("implementation") == "reconstructed":
                label += " (reconstructed API client)"
            print(f"{key:24} {label}")
        return

    try:
        clips = clips_from(args.dataset)
        selected = selected_videos(clips, args.video_id)
        video_count = len(selected)
        if args.command == "convert":
            records = read_records(args.actions or args.responses)
            aliases = read_aliases(args.id_map)
            if args.actions:
                if args.cohort_dir:
                    parser.error("Selecting a parseable cohort requires per-video --responses")
                path = args.output
                count = export_actions(records, clips, selected, path, aliases)
            elif args.cohort_dir:
                path = args.cohort_dir / "predictions.jsonl"
                count, video_count = export_cohort(
                    records,
                    clips,
                    selected,
                    args.cohort_dir,
                    args.dataset / "annotations.jsonl",
                    aliases,
                )
            else:
                path = args.output
                count, _ = export_predictions(records, clips, selected, path, aliases)
        else:
            path, count = generate(args, clips, selected, models[args.model])
    except (
        OSError,
        ImportError,
        KeyError,
        TypeError,
        ValueError,
        RuntimeError,
        sqlite3.Error,
    ) as exc:
        parser.exit(1, f"Inference: {exc}\n")
    print(f"{video_count}/{len(selected)} videos, {count} actions -> {path}")


if __name__ == "__main__":
    main()
