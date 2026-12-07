"""Check API frame sampling and resumption without calling a model endpoint."""

import json
import unittest
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from inference.__main__ import generate, read_models
from inference.data import clips_from, save_json
from inference.frames import api_targets


class SamplingTests(unittest.TestCase):
    def test_samples_stop_before_the_clip_end(self):
        self.assertEqual(api_targets(0.25), [0.0])
        self.assertEqual(api_targets(1.0), [0.0, 0.5])
        self.assertEqual(api_targets(1.000001), [0.0, 0.5, 1.0])

    def test_long_clips_keep_the_same_interval(self):
        for seconds in (60, 61, 90, 150):
            with self.subTest(seconds=seconds):
                self.assertEqual(api_targets(seconds), [i / 2 for i in range(2 * seconds)])


class APIRunTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        self.args = Namespace(
            model="gpt-6-astra",
            api_model="test-model",
            base_url=None,
            checkpoint=None,
            processor=None,
            dataset=root,
            output_dir=root / "run",
        )
        self.settings = self.args.output_dir / "run.json"
        self.video_id = "EAB_000270"
        save_json(
            root / "metadata.jsonl",
            {"video_id": self.video_id, "file_name": "clip.mp4", "num_frames": 332, "fps": 30},
        )
        self.clips = clips_from(root)
        self.response = self.args.output_dir / "responses" / f"{self.video_id}.json"
        self.preset = read_models()[self.args.model]
        with patch("inference.__main__.APIModel") as model:
            model.return_value.generate.return_value = {
                "response": '{"left_hand": [], "right_hand": [], "both_hands": []}'
            }
            self.run_inference()
            self.request = model.return_value.generate.call_args

    def run_inference(self):
        return generate(self.args, self.clips, set(self.clips), self.preset)

    def test_metadata_duration_is_used_throughout_inference(self):
        expected = 11.066667
        _, prompt, duration = self.request.args
        self.assertEqual(duration, expected)
        self.assertIn(f"Video duration: {expected} seconds.", prompt)
        settings = json.loads(self.settings.read_bytes())
        self.assertEqual(settings["clips"][self.video_id][1], expected)
        self.assertEqual(json.loads(self.response.read_bytes())["duration_s"], expected)

    def test_changed_clip_duration_prevents_resume(self):
        settings = json.loads(self.settings.read_bytes())
        settings["clips"][self.video_id][1] = round(self.clips[self.video_id].duration, 2)
        save_json(self.settings, settings)
        original = self.response.read_bytes()
        with self.assertRaisesRegex(ValueError, "new output directory"):
            self.run_inference()
        self.assertEqual(self.response.read_bytes(), original)

    def test_resume_reuses_saved_response(self):
        self.assertEqual(json.loads(self.settings.read_bytes())["sampling_fps"], 2)
        with patch("inference.__main__.APIModel") as model:
            self.run_inference()
            model.assert_not_called()

    def test_unknown_or_mismatched_rate_prevents_resume(self):
        settings = json.loads(self.settings.read_bytes())
        original = self.response.read_bytes()
        for rate in (None, 1):
            with self.subTest(rate=rate):
                if rate is None:
                    del settings["sampling_fps"]
                else:
                    settings["sampling_fps"] = rate
                save_json(self.settings, settings)
                with self.assertRaisesRegex(ValueError, "sampling rate"):
                    self.run_inference()
                self.assertEqual(self.response.read_bytes(), original)
