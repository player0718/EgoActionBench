"""Public clip metadata and per-video model responses."""

import gzip
import json
import os
import re
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from egoactionbench.inputs import (
    ContractError,
    parse_json,
    prediction_intervals,
    read_jsonl,
)

TRACKS = {"left_hand": "left", "right_hand": "right", "both_hands": "both"}


@dataclass(frozen=True)
class Clip:
    video_id: str
    file_name: str
    duration: float


def clips_from(dataset):
    clips = {}
    for row in read_jsonl(dataset / "metadata.jsonl"):
        vid = row["video_id"]
        if vid in clips:
            raise ValueError(f"Duplicate video in metadata: {vid}")
        duration = round(row["num_frames"] / row["fps"], 6)
        clips[vid] = Clip(vid, row["file_name"], duration)
    return clips


@contextmanager
def atomic_text(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as staging:
        temp = Path(staging) / path.name
        with temp.open("w", encoding="utf-8") as stream:
            yield stream
        os.replace(temp, path)


def save_json(path, value):
    with atomic_text(path) as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def read_records(path):
    if path.is_dir():
        for file in sorted(path.glob("*.json")):
            yield parse_json(file.read_text(encoding="utf-8"))
        return
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt", encoding="utf-8") as stream:
        if path.name.removesuffix(".gz").endswith(".jsonl"):
            for line in stream:
                if line.strip():
                    yield parse_json(line)
        else:
            records = parse_json(stream.read())
            if isinstance(records, dict) and isinstance(records.get("predictions"), list):
                records = records["predictions"]
            if isinstance(records, list):
                yield from records
            else:
                yield records


def parse_response(text):
    if not isinstance(text, str):
        raise TypeError("Expected model response text")
    text = text.strip()
    if text.startswith("<think>"):
        _, end, text = text.partition("</think>")
        if not end:
            raise ValueError("Unclosed reasoning block")
        text = text.strip()
    fence = re.fullmatch(
        r"(`{3,}|~{3,})(?:json)?[ \t]*\r?\n(.*?)\r?\n\1", text, re.IGNORECASE | re.DOTALL
    )
    return parse_json(fence[2].strip() if fence else text)


def action_rows(record, clip):
    rows = []
    if "prediction" in record or "response" in record:
        raw = record.get("response")
        tracks = parse_response(raw) if isinstance(raw, str) else record.get("prediction")
        if not isinstance(tracks, dict) or set(tracks) != set(TRACKS):
            raise ValueError("Expected the three hand-track arrays")
        for track, hand in TRACKS.items():
            if not isinstance(tracks[track], list):
                raise TypeError(f"Expected an array for {track}")
            for index, action in enumerate(tracks[track], 1):
                if not isinstance(action, dict):
                    raise TypeError(f"Expected an action object in {track}")
                rows.append(
                    {
                        "video_id": clip.video_id,
                        "prediction_id": action.get("prediction_id", f"{track}:{index}"),
                        "hand": hand,
                        "start": action.get("start"),
                        "end": action.get("end"),
                        "caption": action.get("caption"),
                    }
                )
    else:
        parsed = record.get("parsed")
        if not isinstance(parsed, dict) or not isinstance(parsed.get("actions"), list):
            raise ValueError("Missing per-video response")
        if "raw" in record:
            raw = parse_response(record["raw"])
            if isinstance(raw, list) and len(raw) == 1 and isinstance(raw[0], dict):
                raw = raw[0]
            elif isinstance(raw, dict) and isinstance(raw.get("object"), dict):
                raw = raw["object"]
            if json.dumps(raw, sort_keys=True, allow_nan=False) != json.dumps(
                parsed, sort_keys=True, allow_nan=False
            ):
                raise ValueError("Raw and parsed responses disagree")
        for index, action in enumerate(parsed["actions"], 1):
            if not isinstance(action, dict) or action.get("track") not in TRACKS:
                raise ValueError("Unrecognized action track")
            caption = next((action[k] for k in ("caption", "text_zh", "text") if k in action), None)
            rows.append(
                {
                    "video_id": clip.video_id,
                    "prediction_id": action.get("prediction_id", f"action:{index}"),
                    "hand": TRACKS[action["track"]],
                    "start": action.get("start", action.get("start_sec")),
                    "end": action.get("end", action.get("end_sec")),
                    "caption": caption,
                }
            )
    # The scorer counts every identifiable prediction, including invalid time intervals.
    prediction_intervals(rows, {clip.video_id: {"duration": clip.duration}})
    return rows


def public_id(source, clips, aliases):
    vid = aliases.get(source, source)
    if vid not in clips:
        raise ValueError(f"Unknown video {source!r}; supply the corresponding public video ID")
    return vid


def write_action(stream, row):
    json.dump(row, stream, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    stream.write("\n")


def export_actions(records, clips, selected, output, aliases):
    """Remap a prepared, possibly sparse, action submission onto the public videos."""
    rows = []
    for record in records:
        vid = public_id(record["video_id"], clips, aliases)
        if vid in selected:
            rows.append(
                {
                    "video_id": vid,
                    **{
                        k: record.get(k)
                        for k in ("prediction_id", "hand", "start", "end", "caption")
                    },
                }
            )
    prediction_intervals(rows, {vid: {"duration": clips[vid].duration} for vid in selected})
    with atomic_text(output) as stream:
        for row in rows:
            write_action(stream, row)
    return len(rows)


def export_predictions(records, clips, selected, output, id_map=None, *, parseable_only=False):
    aliases = id_map or {}
    seen = set()
    excluded = {}
    count = 0
    with atomic_text(output) as stream:
        for row in records:
            source = row.get("episode_id", row.get("segment_id", row.get("video_id")))
            vid = public_id(source, clips, aliases)
            if vid not in selected:
                continue
            if vid in seen:
                raise ValueError(f"Duplicate response for {vid}")
            seen.add(vid)
            if row.get("status", "ok") != "ok":
                raise ValueError(f"{vid}: inference status is {row['status']!r}")
            try:
                actions = action_rows(row, clips[vid])
            except (KeyError, TypeError, ValueError) as exc:
                excluded[vid] = str(exc)
                continue
            for action in actions:
                json.dump(
                    action, stream, ensure_ascii=False, allow_nan=False, separators=(",", ":")
                )
                stream.write("\n")
            count += len(actions)
        missing = selected - seen
        if missing:
            raise ValueError(
                f"{len(missing)} videos missing a response, beginning with {min(missing)}"
            )
        if excluded and not parseable_only:
            details = "\n".join(f"{vid}: {error}" for vid, error in excluded.items())
            raise ContractError(f"{len(excluded)} unparseable responses:\n{details}")
    return count, excluded


def export_cohort(records, clips, selected, destination, annotations, aliases):
    """Publish predictions together with their exact reference cohort and exclusions."""
    if destination.exists():
        raise ValueError("Choose a new directory for the cohort export")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as staging:
        folder = Path(staging) / "cohort"
        folder.mkdir()
        count, excluded = export_predictions(
            records, clips, selected, folder / "predictions.jsonl", aliases, parseable_only=True
        )
        retained = selected - excluded.keys()
        if not retained:
            raise ValueError("No parseable responses in the selected videos")
        written = set()
        with annotations.open("rb") as source, (folder / "annotations.jsonl").open("wb") as output:
            for line in source:
                vid = json.loads(line)["video_id"]
                if vid in retained:
                    if vid in written:
                        raise ValueError(f"Duplicate reference video: {vid}")
                    output.write(line)
                    written.add(vid)
        if written != retained:
            raise ValueError("Missing reference annotations for the retained cohort")
        save_json(
            folder / "coverage.json",
            {
                "requested_videos": len(selected),
                "evaluated_videos": len(retained),
                "predictions": count,
                "unparseable": excluded,
            },
        )
        folder.rename(destination)
    return count, len(retained)
