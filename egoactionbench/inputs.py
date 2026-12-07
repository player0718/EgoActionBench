"""Read benchmark annotations and model predictions in their public JSONL formats."""

import json
import math
import re
from decimal import ROUND_HALF_EVEN, Decimal
from fractions import Fraction
from pathlib import Path

FIELDS = ("verb", "objects", "tools", "motion")
HANDS = ("left", "right", "both")
MOTIONS = {"reach", "translate", "lift", "lower", "rotate", "press", "oscillate", "static"}
APPLICABLE = {"required"}
STATUSES = APPLICABLE | {"skip", "not_applicable"}


class ContractError(ValueError):
    pass


def _unique(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ContractError(f"duplicate JSON key: {key}")
        obj[key] = value
    return obj


def parse_json(text: str):
    def invalid(value):
        raise ContractError(f"non-JSON numeric constant: {value}")

    return json.loads(text, object_pairs_hook=_unique, parse_constant=invalid)


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if line.strip():
                try:
                    yield parse_json(line)
                except ValueError as exc:
                    raise ContractError(f"{path}:{line_number}: {exc}") from exc


def text_id(value, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ContractError(f"{label} must be a nonempty string")
    return value


def micros(value) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ContractError("time must be a finite JSON number")
    return int((Decimal(str(value)) * 1_000_000).to_integral_value(rounding=ROUND_HALF_EVEN))


def interval(record: dict, duration: float) -> tuple[int, int]:
    s, e = record.get("start"), record.get("end")
    start, end, limit = micros(s), micros(e), micros(duration)
    # Raw bounds must also be valid; quantization must not repair invalid intervals.
    if not 0 <= s < e <= duration or not 0 <= start < end <= limit:
        raise ContractError("invalid interval (bounds or nonpositive quantized duration)")
    return start, end


def ratios(g: tuple[int, int], p: tuple[int, int]) -> tuple[Fraction, Fraction]:
    overlap = max(0, min(g[1], p[1]) - max(g[0], p[0]))
    glen, plen = g[1] - g[0], p[1] - p[0]
    return Fraction(overlap, min(glen, plen)), Fraction(overlap, glen + plen - overlap)


def exact(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def index_annotations(rows):
    videos = {}
    for video in rows:
        if not isinstance(video, dict):
            raise ContractError("GT video must be an object")
        vid = text_id(video.get("video_id"), "video_id")
        if vid in videos:
            raise ContractError(f"duplicate GT video: {vid}")
        duration = video.get("duration")
        if micros(duration) <= 0:
            raise ContractError(f"nonpositive duration: {vid}")
        if not isinstance(video.get("gt"), list):
            raise ContractError(f"missing GT array: {vid}")
        seen = set()
        numbers = {h: [] for h in HANDS}
        for g in video["gt"]:
            if not isinstance(g, dict) or g.get("video_id") != vid or g.get("hand") not in HANDS:
                raise ContractError(f"invalid GT identity in {vid}")
            gid = text_id(g.get("gt_id"), "gt_id")
            prefix = {"left": "l", "right": "r", "both": "bh"}[g["hand"]]
            match = re.fullmatch(prefix + r"_([1-9][0-9]*)", gid)
            if not match or gid in seen:
                raise ContractError(f"invalid/duplicate GT ID: {vid}/{gid}")
            seen.add(gid)
            numbers[g["hand"]].append(int(match[1]))
            interval(g, duration)
            text_id(g.get("caption"), "GT caption")
            facet = g.get("facet")
            if not isinstance(facet, dict) or set(facet) != set(FIELDS):
                raise ContractError(f"GT needs exactly four facets: {vid}/{gid}")
            for field in FIELDS:
                f = facet[field]
                if not isinstance(f, dict) or f.get("status") not in STATUSES:
                    raise ContractError(f"invalid facet status: {vid}/{gid}/{field}")
                if f["status"] == "required":
                    if field in ("objects", "tools"):
                        items = f.get("items")
                        if not isinstance(items, list) or not items:
                            raise ContractError("required objects/tools need reference items")
                        ids = set()
                        for item in items:
                            if not isinstance(item, dict):
                                raise ContractError("reference item must be an object")
                            iid = text_id(item.get("item_id"), "item_id")
                            if iid in ids:
                                raise ContractError("duplicate reference item_id")
                            ids.add(iid)
                            text_id(item.get("role"), "reference role")
                            text_id(item.get("value"), "reference value")
                    else:
                        value = text_id(f.get("value"), "reference value")
                        if field == "motion" and value not in MOTIONS:
                            raise ContractError(f"unknown motion: {value}")
                elif field in ("objects", "tools") and f.get("items", []) != []:
                    raise ContractError("non-required item field must have empty items")
            if facet["verb"]["status"] != "required":
                raise ContractError("GT core operation must be confirmed (verb required)")
        for hand, indices in numbers.items():
            if sorted(indices) != list(range(1, len(indices) + 1)):
                raise ContractError(f"GT IDs must be consecutive from 1: {vid}/{hand}")
        videos[vid] = video
    return videos


def prediction_intervals(predictions: list, videos: dict) -> dict:
    if not isinstance(predictions, list):
        raise ContractError("predictions must be an array of raw records")
    intervals = {}
    for p in predictions:
        if not isinstance(p, dict):
            raise ContractError("prediction record must be an object")
        vid, pid = p.get("video_id"), text_id(p.get("prediction_id"), "prediction_id")
        if not isinstance(vid, str) or vid not in videos or p.get("hand") not in HANDS:
            raise ContractError(f"unknown video/hand: {vid}/{pid}")
        key = (vid, pid)
        if key in intervals:
            raise ContractError(f"duplicate prediction_id: {key}")
        try:
            intervals[key] = interval(p, videos[vid]["duration"])
        except ContractError:
            # Invalid intervals still count in the event precision denominator.
            intervals[key] = None
    return intervals
