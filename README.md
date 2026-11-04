<div align="center">

# EgoActionBench: Benchmarking Dense Action Captioning for Egocentric Human Videos

**Official repository for the paper**

<a href="https://egoaction-bench.github.io"><img src="https://img.shields.io/badge/Project_Page-online-green" alt="Project Page"></a>
<a href="https://huggingface.co/datasets/play0718/EgoActionBench"><img src="https://img.shields.io/badge/Hugging_Face-available-green?logo=huggingface" alt="Hugging Face dataset"></a>
<a href="https://arxiv.org/abs/2611.03646"><img src="https://img.shields.io/badge/arXiv-2611.03646-b31b1b" alt="arXiv:2611.03646"></a>
<a href="assets/egoaction-film.mp4"><img src="https://img.shields.io/badge/Demo-MP4-ff0000" alt="Demo"></a>
<img src="https://img.shields.io/badge/Benchmark-released-green" alt="Benchmark released">
<img src="https://img.shields.io/badge/Code-coming_soon-lightgrey" alt="Code">
<img src="https://img.shields.io/badge/Models-coming_soon-blue" alt="Models">

</div>

<p align="center">
  <img src="assets/teaser.webp" alt="EgoActionBench teaser" width="900">
</p>

## News

- **2026/11**: Benchmark videos, annotations, and metadata are available on [Hugging Face](https://huggingface.co/datasets/play0718/EgoActionBench).
- **2026/11**: The [paper](https://arxiv.org/abs/2611.03646) is available on arXiv.
- **2026/10**: Project page and demo video are online.
- **Coming soon**: Evaluation toolkit, model checkpoints, and training code.

## Introduction

**EgoActionBench** is a benchmark for dense action captioning in egocentric
human videos. It represents continuous human manipulation as temporally
localized atomic actions, each associated with the left hand, right hand, or
both hands. Given a clip, a model must recover *what* the camera wearer does,
*when* each action happens, and *which hand* performs it.

EgoActionBench contains **1,407 episodes** with **41,132 human-refined action
annotations**. We benchmark
19 vision-language models and introduce **EgoAction**, adapted from Qwen3-VL-4B
and LLaVA-OneVision-2-8B through supervised fine-tuning followed by
reinforcement learning.

## Evaluation Protocol

EgoActionBench uses a progressive evaluation protocol for dense predictions:

- **Candidate retrieval**: temporally eligible predictions are retrieved for each reference action.
- **Prediction selection**: one candidate is selected per reference action by content agreement.
- **Scoring**: semantic fidelity and temporal overlap are scored alongside action precision and recall, summarized as **EgoActionScore**.

## Highlights

- Atomic, temporally localized action annotations on Left, Right, and Both hand tracks.
- A protocol that jointly evaluates what happens, when it happens, and which hand performs it.
- A benchmark of 19 proprietary and open-source vision-language models.
- EgoAction improves EgoActionScore by 15.9 and 23.2 points on its two backbones and outperforms all open-source baselines.

## TODO List

Benchmark videos, annotations, and metadata are available on
[Hugging Face](https://huggingface.co/datasets/play0718/EgoActionBench).
The evaluation toolkit and training code are being prepared for release.

- [x] Release paper and arXiv.
- [x] Publish the project page.
- [x] Add the demo MP4.
- [x] Release EgoActionBench videos, annotations, and metadata.
- [ ] Open-source the evaluation toolkit (EgoActionScore).
- [ ] Release baseline predictions for the 19 evaluated VLMs.
- [ ] Release EgoAction checkpoints.
- [ ] Release automatically annotated training data and training scripts (SFT and RL).
- [ ] Add license and detailed environment instructions.

## Quick Start

Request access on the [Hugging Face dataset page](https://huggingface.co/datasets/play0718/EgoActionBench).
After approval, sign in with the same account and download the benchmark:

```bash
hf auth login
hf download play0718/EgoActionBench --repo-type dataset --local-dir EgoActionBench
```

The dataset includes `videos/`, `annotations.jsonl`, and `metadata.jsonl`.
See the dataset README for field definitions and loading examples, and the
[project page](https://egoaction-bench.github.io/) for annotation examples and
benchmark results. The public evaluation toolkit is being prepared for release.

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
