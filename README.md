<div align="center">

# EgoActionBench: Benchmarking Dense Action Captioning for Egocentric Human Videos

**ICLR 2027**

<a href="https://egoaction-bench.github.io"><img src="https://img.shields.io/badge/Project_Page-online-green" alt="Project Page"></a>
<a href="https://huggingface.co/datasets/play0718/EgoActionBench"><img src="https://img.shields.io/badge/Hugging_Face-available-green?logo=huggingface" alt="Hugging Face dataset"></a>
<a href="https://arxiv.org/abs/2611.03646"><img src="https://img.shields.io/badge/arXiv-2611.03646-b31b1b" alt="arXiv:2611.03646"></a>
<a href="assets/egoaction-film.mp4"><img src="https://img.shields.io/badge/Demo-MP4-ff0000" alt="Demo"></a>
<img src="https://img.shields.io/badge/Benchmark-released-green" alt="Benchmark released">
<a href="evaluate.py"><img src="https://img.shields.io/badge/Evaluation-code-green" alt="Evaluation toolkit"></a>
<img src="https://img.shields.io/badge/Models-coming_soon-blue" alt="Models">

</div>

<p align="center">
  <img src="assets/teaser.webp" alt="EgoActionBench teaser" width="900">
</p>

## 🚀 News

🎉 2026-12: [EgoActionBench](https://arxiv.org/abs/2611.03646) has been accepted to **ICLR 2027**!

🛠️ 2026-12: The [EgoActionScore evaluation toolkit](evaluate.py) is available.

🌟 2026-11: Benchmark videos, annotations, and metadata are available on [Hugging Face](https://huggingface.co/datasets/play0718/EgoActionBench).

📖 2026-11: Our [paper](https://arxiv.org/abs/2611.03646) is available on arXiv.

🎬 2026-10: The [project page](https://egoaction-bench.github.io/) and [demo video](assets/egoaction-film.mp4) are online.

## Introduction

**EgoActionBench** is a benchmark for dense action captioning in egocentric
human videos. It represents continuous human manipulation as temporally
localized atomic actions, each associated with the left hand, right hand, or
both hands. Given a clip, a model must recover *what* the camera wearer does,
*when* each action happens, and *which hand* performs it.

EgoActionBench contains **1,407 episodes** with **41,118 human-refined action
annotations**. We benchmark
20 baseline models and systems and introduce **EgoAction**, adapted from Qwen3-VL-4B
and LLaVA-OneVision-2-8B through supervised fine-tuning followed by
reinforcement learning.

## Evaluation Protocol

The evaluator compares each reference action to predictions from the same video.
By default, a candidate must overlap at least half of the shorter interval. Both-hand actions
are compared with both-hand predictions. Left- and right-hand predictions compete
for single-hand references.

Qwen3-32B judges the predicted caption against the applicable reference fields
(verb, objects, tools, and motion). The highest positive mean field score wins.
Ties are resolved by hand agreement, temporal IoU, earlier start, earlier end,
and prediction ID, in that order.

| Metric | Computation |
|---|---|
| Semantic | For each reference, average its selected prediction's applicable field credits and hand agreement, then average over references. |
| m-tIoU | Average the temporal IoU of the selected predictions over references. |
| F1 | Compute a maximum-cardinality one-to-one matching on all positive candidate pairs in each video. Pool the counts over the dataset, with every submitted prediction in the denominator. |
| Temporal | Average of m-tIoU and F1. |
| EgoActionScore | Average of Semantic and Temporal. |

A reference with no positive candidate contributes zero to Semantic and m-tIoU.
Scores are reported on a 0–100 scale.

## Highlights

- Atomic, temporally localized action annotations on Left, Right, and Both hand tracks.
- A protocol that jointly evaluates what happens, when it happens, and which hand performs it.
- A benchmark of 20 baseline models and systems.
- EgoAction improves EgoActionScore by 15.9 and 23.2 points on its two backbones and outperforms all open-source baselines.

## TODO List

Benchmark videos, annotations, and metadata are available on
[Hugging Face](https://huggingface.co/datasets/play0718/EgoActionBench).

- [x] Release paper and arXiv.
- [x] Publish the project page.
- [x] Add the demo MP4.
- [x] Release EgoActionBench videos, annotations, and metadata.
- [x] Open-source the evaluation toolkit (EgoActionScore).
- [ ] Release predictions for the 20 evaluated baseline models and systems.
- [ ] Release EgoAction checkpoints.
- [ ] Release automatically annotated training data and training scripts (SFT and RL).
- [ ] Add license and detailed environment instructions.

## Quick Start

### Get the annotations

Run the evaluator from the repository root with Python 3.10 or later. The scoring
client uses the Python standard library. Download the annotations with the
Hugging Face CLI.

```bash
python -m pip install huggingface_hub
hf download play0718/EgoActionBench annotations.jsonl --repo-type dataset --local-dir data/EgoActionBench
```

The full dataset also includes `videos/` for model inference and `metadata.jsonl`
for clip properties. To download all three, omit `annotations.jsonl` from the
command. [Dataset and access instructions](https://huggingface.co/datasets/play0718/EgoActionBench)

### Generate predictions

The [model inference suite](inference/README.md) provides presets for the nine
general-purpose open-weight VLMs, both trained EgoAction models, and reconstructed
API clients for the three proprietary models. Use it to generate
`predictions.jsonl` from the benchmark videos or convert saved responses offline.
After installing the selected model environment, run a preset from the repository root.

```bash
python -m inference run --model qwen3-vl-4b --dataset data/EgoActionBench --output-dir runs/qwen4
```

### Start the semantic judge

From the repository root on a GPU host, start Qwen3-32B with vLLM. The launcher uses two GPUs and a
32,768-token context. The client sets temperature to zero, disables thinking,
and requests structured JSON judgments. [Model card](https://huggingface.co/Qwen/Qwen3-32B) · [vLLM serving options](https://docs.vllm.ai/en/v0.18.0/cli/serve/)

```bash
python -m pip install 'vllm==0.18.0'
./scripts/serve_judge.sh
```

### Score predictions

Use one action per line of `predictions.jsonl`. The dataset supplies the
`video_id`. Each `prediction_id` must be unique within its video. Use seconds
from the start of the clip and one of `left`, `right`, or `both` for `hand`.

```json
{"video_id":"EAB_000001","prediction_id":"p1","hand":"left","start":2.2,"end":2.6,"caption":"Reach for the domino."}
```

With the judge running, evaluate a model's predictions on the full dataset.

```bash
python evaluate.py --annotations data/EgoActionBench/annotations.jsonl \
  --predictions predictions.jsonl --judge-url http://localhost:8000/v1 --output-dir results
```

For the included single-video example, select the first video from the published
annotations and use the [sample predictions](examples/predictions.jsonl).

```bash
head -n 1 data/EgoActionBench/annotations.jsonl > data/example_annotations.jsonl
python evaluate.py --annotations data/example_annotations.jsonl \
  --predictions examples/predictions.jsonl --output-dir results-example
```

The annotation file defines the evaluation set. Videos with no submitted
predictions still count. `scores.json` contains dataset scores, field credits,
event counts, the selected prediction for every reference, and the one-to-one
event matches. Each validated Judge response is saved in `judgments.sqlite`.
Repeat the command to resume an interrupted run, or add `--offline` to score
from saved judgments. For an authenticated endpoint, set `EGOACTION_JUDGE_API_KEY`.

## Data Sources

EgoActionBench builds on videos from [Ego4D](https://ego4d-data.org),
[EgoLife](https://egolife-ai.github.io), and
[EPIC-KITCHENS-100](https://epic-kitchens.github.io). Access to the source
videos is governed by their original licenses and terms of use.

## Citation

If you find EgoActionBench helpful, please consider citing:

```bibtex
@misc{shen2026egoactionbench,
  title         = {EgoActionBench: Benchmarking Dense Action Captioning for Egocentric Human Videos},
  author        = {Shen, Yujiao and Song, Jiahe and Li, Haitian and Yang, Jingkang and Liu, Ziwei},
  year          = {2026},
  eprint        = {2611.03646},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2611.03646}
}
```
