# Model inference

Generate timed hand-action captions for EgoActionBench with nine open-weight VLMs, the two trained EgoAction models, or three proprietary API models. All 14 presets use the same [hand-action task prompt](prompts/hand-actions.txt), with the clip duration filled in at inference time. Each preset produces one response per clip and exports the six action fields consumed by `evaluate.py`. The runner uses public clip metadata and video pixels.

## Open-weight models

Run from the repository root with Python 3.10 or 3.11 on a CUDA host. Use `python -m inference list` to inspect the model presets. Download the videos and metadata from Hugging Face. For scoring, include `annotations.jsonl` in the same download.

```bash
hf download play0718/EgoActionBench --repo-type dataset --local-dir data/EgoActionBench
python -m pip install -r inference/requirements/open-vlm.txt
python -m inference run --model qwen3-vl-4b --dataset data/EgoActionBench --output-dir runs/qwen4
python evaluate.py --annotations data/EgoActionBench/annotations.jsonl \
  --predictions runs/qwen4/predictions.jsonl --output-dir scores/qwen4
```

Start the semantic judge before running the last command. [Judge setup](../README.md#start-the-semantic-judge)

| Preset | Visual input |
|---|---|
| `qwen2.5-vl-72b` | Native Qwen video processor at 2 fps with a 200,704-pixel limit. |
| `qwen3-vl-32b`, `qwen3-vl-8b` | Native Qwen video processor at 2 fps. The 8B run also supplies a model-specific output-format instruction. |
| `qwen3-vl-4b` | Nearest native frame to each half-second grid point, with presentation timestamps passed to the Qwen processor. |
| `internvl3.5-8b` | Up to 32 uniformly spaced midpoint frames, each with its timestamp and a single 448×448 image tile. |
| `minicpm-v-4.5` | Midpoint frames at up to 5 fps, capped at 540, with native temporal packing and the model's caption-format instruction. |
| `molmo2-8b` | The checkpoint's native video processor and chat template. |
| `videollama3-7b` | Native VideoLLaMA3 decoding at 1 fps, capped at 180 frames. |
| `llava-ov2-8b` | Nearest native frames at 2 fps, preserving native frame indices, timestamps and OV2 spatial processing. |
| `egoaction-qwen` | Trained Qwen3-VL-4B, GRPO step 170. Native Qwen video processor at 2 fps. |
| `egoaction-llava` | Trained LLaVA-OV2-8B, GRPO step 200. Same timestamp-based visual input as the OV2 baseline. |

The local runners use BF16 generation with an 8,192-token ceiling and the per-model settings in [the model registry](models.json). For the two large Qwen checkpoints, expose sufficient GPU memory with `CUDA_VISIBLE_DEVICES`. The recorded 32B and 72B runs used two and four GPUs respectively. Use a separate Python environment with [the OV2 requirements](requirements/llava.txt) for both OV2 models and [the VideoLLaMA3 requirements](requirements/videollama.txt) for VideoLLaMA3. All other local models use [the open VLM requirements](requirements/open-vlm.txt). The video backends require FFmpeg and its shared libraries.

For EgoAction, download the selected checkpoint with an approved Hugging Face account. The directory patterns below identify the paper weights in each public repository. Pass the local directory containing the configuration and weight shards to `--checkpoint`. Both trained models use their base visual processor. Use `--processor` for a local snapshot of that processor.

| Model | Checkpoint directory in the linked repository |
|---|---|
| [EgoAction Qwen weights](https://huggingface.co/play0718/EgoAction-Qwen3-VL-4B-RL-Checkpoints) | `*fields*/train_200steps/checkpoints/checkpoint-170/` |
| [EgoAction LLaVA weights](https://huggingface.co/play0718/EgoAction-LLaVA-OV2-8B-RL-Checkpoints) | `*fields*/train_200steps_stable/checkpoints/checkpoint-200/` |

```bash
python -m inference run --model egoaction-qwen --checkpoint /path/to/checkpoint-170 \
  --dataset data/EgoActionBench --output-dir runs/egoaction-qwen
python -m inference run --model egoaction-llava --checkpoint /path/to/checkpoint-200 \
  --dataset data/EgoActionBench --output-dir runs/egoaction-llava
```

## Reconstructed API clients

| Preset | Generation settings | Credentials |
|---|---|---|
| `gpt-6-astra` | Medium reasoning effort, up to 16,384 completion tokens, provider-default temperature. | `OPENAI_API_KEY` |
| `gpt-5.6-sol` | Provider defaults. | `OPENAI_API_KEY` |
| `gemini-3.1-pro-preview` | Provider defaults. | `GEMINI_API_KEY` |

The API clients send timestamped JPEGs in chronological order, with a maximum long edge of 768 pixels. They sample frames at 2 fps for the full duration of each clip.

Install FFmpeg with `ffprobe` and support for `-fps_mode passthrough` on the client host. Set the corresponding credential in your environment and supply the deployed model ID available to your account. The clients use Chat Completions and accept `--base-url` for a compatible endpoint. The Gemini preset defaults to Google's compatibility endpoint. [Google Gemini compatibility guide](https://ai.google.dev/gemini-api/docs/openai)

```bash
python -m inference run --model gpt-6-astra --api-model "$DEPLOYED_MODEL_ID" \
  --dataset data/EgoActionBench --output-dir runs/astra
```

## Saved responses and offline export

Each run stores raw text in `responses/<video_id>.json`. Repeat the same command to resume from saved replies. The run settings and clip scope are recorded in `run.json`. Add `--video-id EAB_000001` to select a clip, or repeat the option for a subset. Use the matching reference subset when scoring a subset experiment.

API runs record the sampling rate in `run.json` as `sampling_fps`. If the rate is missing or differs from the current rate, use a new output directory for inference. You can still export the saved responses with `convert`.

To export existing responses without running a model, use the following command. It accepts a directory of per-video JSON files, a JSON array, or JSONL. Gzip-compressed JSON and JSONL are supported.

```bash
python -m inference convert --dataset data/EgoActionBench \
  --responses runs/astra/responses --output runs/astra/predictions.jsonl
```

The native response is a JSON object with `left_hand`, `right_hand` and `both_hands` arrays. Each action supplies `start`, `end` (seconds) and `caption`. Empty arrays represent genuine empty tracks. For older exports with source episode IDs, pass a JSONL `--id-map` with `source_id` and `video_id` per row. Export preserves action order, original times and caption text. Strict export reports missing, failed or unparseable clips by ID and writes a full prediction file only when all selected videos can be parsed.

For a prepared action submission, pass `--actions` in place of `--responses`. The input can be flat JSONL, an array of actions, or a JSON object with a `predictions` array. This copies the scored hand, timing, caption and prediction ID, and applies the optional video ID mapping. Sparse action submissions may omit videos with no predictions. Their evaluation scope is defined by the reference file supplied to `evaluate.py`.

Some archived models returned malformed text for a subset of videos. To evaluate just the videos with parseable replies, explicitly export a **paired cohort** to a new directory. This writes the predictions, their matching reference rows, and a coverage report listing every excluded video and reason. Missing replies and transport failures still require completing the selected run.

```bash
python -m inference convert --dataset data/EgoActionBench --responses runs/qwen4/responses \
  --cohort-dir runs/qwen4-cohort
python evaluate.py --annotations runs/qwen4-cohort/annotations.jsonl \
  --predictions runs/qwen4-cohort/predictions.jsonl --output-dir scores/qwen4-cohort
```

In the saved VideoLLaMA3 responses, `EAB_001155` contains a complete action followed by repeated JSON and a truncated suffix. Strict raw conversion yields 2,794 actions. The paper's prepared submission retains one action for this clip and contains 2,795. The per-video response files preserve the text for review.

To reproduce a historical table value, use its reference annotations, evaluated clip set and saved semantic judgments. The current Hugging Face release supplies the references for new evaluations.
