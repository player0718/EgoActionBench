"""Frame selection from native presentation timestamps."""

import json
import math
import subprocess
from bisect import bisect_left
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

API_FPS = 2


def nearest_indices(pts, targets):
    indices = []
    for time in targets:
        right = min(bisect_left(pts, time), len(pts) - 1)
        left = max(0, right - 1)
        indices.append(min((left, right), key=lambda i: (abs(pts[i] - time), i)))
    return indices


@dataclass
class Sample:
    arrays: object
    indices: list
    timestamps: list
    frame_count: int
    source_fps: float
    duration: float


def read_two_fps(video):
    from decord import VideoReader, cpu

    reader = VideoReader(str(video), ctx=cpu(0), num_threads=1)
    times = reader.get_frame_timestamp(list(range(len(reader)))).tolist()
    origin = times[0][0]
    pts = [start - origin for start, _ in times]
    duration = times[-1][1] - origin
    targets = [i / 2 for i in range(math.ceil(duration * 2 - 1e-8))]
    indices = nearest_indices(pts, targets)
    return Sample(
        reader.get_batch(indices).asnumpy(),
        indices,
        [pts[i] for i in indices],
        len(reader),
        reader.get_avg_fps(),
        duration,
    )


def api_targets(duration):
    """Sample from time zero up to, but excluding, the end of the clip."""
    count = math.ceil(duration * API_FPS - 1e-8)
    return [i / API_FPS for i in range(count)]


def timestamped_jpegs(video, duration):
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_frames",
            "-show_entries",
            "frame=best_effort_timestamp_time",
            "-of",
            "json",
            str(video),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    pts = [
        float(frame["best_effort_timestamp_time"]) for frame in json.loads(probe.stdout)["frames"]
    ]
    times = [t - pts[0] for t in pts]
    indices = nearest_indices(times, api_targets(duration))
    unique = sorted(set(indices))
    select = "+".join(f"eq(n\\,{i})" for i in unique)
    scale = "scale=w='min(768,iw)':h='min(768,ih)':force_original_aspect_ratio=decrease"
    with TemporaryDirectory() as folder:
        directory = Path(folder)
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-i",
                str(video),
                "-map",
                "0:v:0",
                "-vf",
                f"select={select},{scale}",
                "-fps_mode",
                "passthrough",
                "-q:v",
                "3",
                str(directory / "%04d.jpg"),
            ],
            check=True,
        )
        images = {
            index: (directory / f"{i:04d}.jpg").read_bytes() for i, index in enumerate(unique, 1)
        }
    return [(times[i], images[i]) for i in indices]
