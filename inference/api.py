"""Reconstructed image-message clients for the three proprietary baselines."""

import json
import os
from base64 import b64encode
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from .frames import timestamped_jpegs

PROVIDERS = {
    "openai": ("https://api.openai.com/v1", "OPENAI_API_KEY"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai", "GEMINI_API_KEY"),
}


def endpoint(preset, override):
    url = (override or PROVIDERS[preset["provider"]][0]).rstrip("/")
    parsed = urlsplit(url)
    if (
        parsed.scheme not in ("http", "https")
        or not parsed.netloc
        or parsed.username is not None
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError(
            "Use a plain API base URL and supply credentials through the provider environment variable"
        )
    return url


def request_body(preset, model_id, prompt, frames):
    content = [
        {"type": "text", "text": prompt},
        {
            "type": "text",
            "text": "The following images are video frames in chronological order. Each label gives the "
            "actual frame time in seconds from the clip start.",
        },
    ]
    for number, (time, jpeg) in enumerate(frames, 1):
        content.append({"type": "text", "text": f"Frame {number} at {time:.6f}s:"})
        image = {"url": "data:image/jpeg;base64," + b64encode(jpeg).decode("ascii")}
        if preset["provider"] == "openai":
            image["detail"] = "high"
        content.append({"type": "image_url", "image_url": image})
    return {
        "model": model_id,
        "messages": [{"role": "user", "content": content}],
        "stream": False,
        **preset.get("generation", {}),
    }


class APIModel:
    def __init__(self, preset, model_id, base_url):
        _, key_name = PROVIDERS[preset["provider"]]
        key = os.environ.get(key_name)
        if not key:
            raise ValueError(f"Set {key_name} for the selected endpoint")
        self.authorization = f"Bearer {key}"
        self.url = endpoint(preset, base_url) + "/chat/completions"
        self.preset = preset
        self.model_id = model_id

    def generate(self, video, prompt, duration):
        frames = timestamped_jpegs(video, duration)
        body = request_body(self.preset, self.model_id, prompt, frames)
        request = Request(
            self.url,
            data=json.dumps(body, ensure_ascii=False).encode(),
            headers={"Content-Type": "application/json"},
        )
        request.add_unredirected_header("Authorization", self.authorization)
        try:
            with urlopen(request, timeout=600) as reply:
                response = json.load(reply)
        except HTTPError as exc:
            raise ValueError(f"Model endpoint returned HTTP {exc.code}: {exc.reason}") from exc
        choice = response["choices"][0]
        text = choice["message"]["content"]
        if not isinstance(text, str):
            raise TypeError(f"Endpoint returned no caption text ({choice.get('finish_reason')})")
        return {
            "response": text,
            "response_model": response.get("model"),
            "finish_reason": choice.get("finish_reason"),
        }
