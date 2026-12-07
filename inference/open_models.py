"""GPU inference using each checkpoint's native visual processor."""

import math
import sys
from contextlib import contextmanager

from .frames import read_two_fps


@contextmanager
def temporary_method(obj, name, method):
    original = getattr(obj, name)
    setattr(obj, name, method)
    try:
        yield
    finally:
        setattr(obj, name, original)


def messages(video, prompt, system=None):
    chat = [
        {
            "role": "user",
            "content": [{"type": "video", "video": str(video)}, {"type": "text", "text": prompt}],
        }
    ]
    if system:
        chat.insert(0, {"role": "system", "content": [{"type": "text", "text": system}]})
    return chat


def qwen_pts_inputs(processor, chat, packet):
    from transformers.video_utils import VideoMetadata

    text = processor.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)

    class PresentationTimes(VideoMetadata):
        @property
        def timestamps(self):
            return list(packet.timestamps)

    metadata = PresentationTimes(
        total_num_frames=packet.frame_count,
        fps=packet.source_fps,
        duration=packet.duration,
        frames_indices=packet.indices,
        video_backend="decord",
    )

    def timestamps(indices, fps, merge_size):
        times = list(packet.timestamps)
        times += [times[-1]] * ((-len(times)) % merge_size)
        return [
            sum(times[i : i + merge_size]) / merge_size for i in range(0, len(times), merge_size)
        ]

    with temporary_method(processor, "_calculate_timestamps", timestamps):
        return processor(
            text=[text],
            videos=[packet.arrays],
            video_metadata=[metadata],
            do_sample_frames=False,
            padding=True,
            return_tensors="pt",
        )


def llava_pts_inputs(processor, chat, video, packet):
    import torch
    from PIL import Image
    from torchvision.transforms import InterpolationMode, functional

    text = processor.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
    module = sys.modules[type(processor.video_processor).__module__]

    def extract(**kwargs):
        height, width = packet.arrays.shape[1:3]
        patch = kwargs["patch_size"]
        size = module.smart_resize(
            height,
            width,
            patch,
            kwargs["min_pixels"],
            kwargs["max_pixels"],
            align_patch_size=patch * 2,
        )
        frames = torch.from_numpy(packet.arrays).permute(0, 3, 1, 2)
        if tuple(size) != (height, width):
            frames = functional.resize(
                frames, list(size), interpolation=InterpolationMode.BICUBIC, antialias=True
            )
        images = [Image.fromarray(frame) for frame in frames.permute(0, 2, 3, 1).numpy()]
        times = {str(i): "0:" + repr(t) for i, t in zip(packet.indices, packet.timestamps)}
        return images, torch.tensor(packet.indices), times

    # The path interface preserves native spatial processing and original frame IDs.
    with temporary_method(module, "extract_video_frames_to_pil", extract):
        return processor(text=[text], videos=[str(video)], padding=True, return_tensors="pt")


def context_budget(model, inputs, limit):
    config = model.config
    config = getattr(config, "text_config", None) or getattr(config, "llm_config", None) or config
    context = getattr(config, "max_position_embeddings", None)
    if context:
        limit = min(limit, context - inputs["input_ids"].shape[-1])
        if limit <= 0:
            raise ValueError("Video input exhausts the model's context")
    return limit


class OpenModel:
    def __init__(self, preset, checkpoint, processor=None):
        import torch
        import transformers as tr

        from .video_compat import torchcodec_index_lists, videollama_block_sdpa

        if not torch.cuda.is_available():
            raise RuntimeError("Open-weight inference requires a CUDA GPU")
        base = preset["weights"]
        family = self.family = preset["family"]
        self.preset = preset
        if preset.get("checkpoint_step") and not checkpoint:
            raise ValueError(f"Supply --checkpoint for the trained {preset['label']} weights")
        # The two trained models use their learned weights with the base visual processor.
        weights = str(checkpoint.resolve()) if checkpoint else base
        processor_source = (
            str(processor.resolve())
            if processor
            else (base if preset.get("checkpoint_step") else weights)
        )
        if family in ("qwen3", "qwen2.5", "molmo"):
            torchcodec_index_lists()
        common = {"trust_remote_code": True, "torch_dtype": torch.bfloat16}
        if family in ("internvl", "minicpm"):
            attention = "eager" if family == "internvl" else "sdpa"
            self.model = (
                tr.AutoModel.from_pretrained(weights, **common, attn_implementation=attention)
                .eval()
                .to("cuda:0")
            )
            self.processor = tr.AutoTokenizer.from_pretrained(
                processor_source, trust_remote_code=True, use_fast=False
            )
            if family == "internvl":
                self.model.language_model.config._attn_implementation = "sdpa"
        else:
            cls = (
                tr.AutoModelForCausalLM
                if family == "videollama"
                else tr.AutoModelForImageTextToText
            )
            placement = {"device_map": {"": "cuda:0"}}
            if preset.get("sharded"):
                placement = {
                    "device_map": "balanced",
                    "max_memory": {
                        i: min(55 * 1024**3, torch.cuda.mem_get_info(i)[0])
                        for i in range(torch.cuda.device_count())
                    },
                }
            self.model = cls.from_pretrained(
                weights, **common, **placement, attn_implementation="sdpa"
            ).eval()
            if preset.get("sharded") and any(
                str(device) in ("cpu", "disk") for device in self.model.hf_device_map.values()
            ):
                raise RuntimeError("Insufficient GPU memory for the selected checkpoint")
            self.processor = tr.AutoProcessor.from_pretrained(
                processor_source, trust_remote_code=True
            )
        if family == "llava":
            self.processor.video_processor.max_pixels = 200704
            encoder = self.model.model.visual.encoder
            forward = encoder.forward

            def last_layer(*args, **kwargs):
                kwargs["output_hidden_states"] = False
                return forward(*args, **kwargs)

            encoder.forward = last_layer
        elif family == "qwen3":
            self.processor.video_processor.max_frames = 512
        elif family == "videollama":
            videollama_block_sdpa(self.model)

    def chat_frames(self, video, prompt):
        import numpy as np
        import torch
        from decord import VideoReader, cpu
        from PIL import Image

        reader = VideoReader(str(video), ctx=cpu(0), num_threads=2)
        fps = float(reader.get_avg_fps())
        duration = len(reader) / fps
        n = 32 if self.family == "internvl" else min(540, round(duration * min(5, round(fps))))
        n = max(1, min(n, len(reader)))
        ids = np.minimum(((np.arange(n) + 0.5) * len(reader) / n).astype(int), len(reader) - 1)
        images = [Image.fromarray(x) for x in reader.get_batch(ids).asnumpy()]
        if self.family == "internvl":
            from torchvision import transforms
            from torchvision.transforms import InterpolationMode

            transform = transforms.Compose(
                [
                    transforms.Resize((448, 448), interpolation=InterpolationMode.BICUBIC),
                    transforms.ToTensor(),
                    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
                ]
            )
            pixels = torch.stack([transform(img.convert("RGB")) for img in images]).to(
                "cuda:0", dtype=torch.bfloat16
            )
            prefix = "".join(
                f"Frame{i + 1} at {t:.3f}s: <image>\n" for i, t in enumerate(ids / fps)
            )
            response = self.model.chat(
                self.processor,
                pixels,
                prefix + prompt,
                {"max_new_tokens": self.preset["max_new_tokens"], "do_sample": False},
                num_patches_list=[1] * n,
                history=None,
                return_history=False,
            )
        else:
            packing = min(3, max(1, math.ceil(duration * 5 / 180)))
            ticks = np.rint(ids / fps / 0.1).astype(int).tolist()
            groups = [ticks[i : i + packing] for i in range(0, n, packing)]
            response = self.model.chat(
                image=None,
                msgs=[{"role": "user", "content": images + [prompt]}],
                tokenizer=self.processor,
                use_image_id=False,
                max_slice_nums=1,
                temporal_ids=groups,
                max_new_tokens=self.preset["max_new_tokens"],
                sampling=False,
                system_prompt=self.preset["system"],
            )
        return response[0] if isinstance(response, tuple) else response

    def generate(self, video, prompt, duration):
        import torch

        torch.manual_seed(self.preset["seed"])
        with torch.inference_mode():
            if self.family in ("internvl", "minicpm"):
                return {"response": self.chat_frames(video, prompt)}
            chat = messages(video, prompt, self.preset.get("system"))
            processor = self.processor
            limit = self.preset["max_new_tokens"]
            if self.preset["sampling"] == "pts_2fps":
                packet = read_two_fps(video)
                if self.family == "llava":
                    inputs = llava_pts_inputs(processor, chat, video, packet)
                else:
                    inputs = qwen_pts_inputs(processor, chat, packet)
                limit = context_budget(self.model, inputs, limit)
            elif self.family in ("qwen2.5", "qwen3"):
                inputs = processor.apply_chat_template(
                    chat,
                    tokenize=True,
                    add_generation_prompt=True,
                    return_dict=True,
                    return_tensors="pt",
                    fps=2,
                    max_pixels=200704,
                )
            elif self.family == "molmo":
                inputs = processor.apply_chat_template(
                    chat,
                    tokenize=True,
                    add_generation_prompt=True,
                    return_dict=True,
                    return_tensors="pt",
                    padding=True,
                )
            elif self.family == "videollama":
                chat[-1]["content"][0]["video"] = {
                    "video_path": str(video),
                    "fps": 1,
                    "max_frames": 180,
                }
                chat.insert(0, {"role": "system", "content": "You are a helpful assistant."})
                inputs = processor(
                    conversation=chat,
                    add_system_prompt=True,
                    add_generation_prompt=True,
                    return_tensors="pt",
                )
            else:
                raise ValueError(f"Unknown visual processor: {self.family}")
            batch = {
                name: value.to(
                    "cuda:0", dtype=torch.bfloat16 if value.is_floating_point() else value.dtype
                )
                if torch.is_tensor(value)
                else value
                for name, value in inputs.items()
            }
            tokens = self.model.generate(**batch, max_new_tokens=limit, do_sample=False)
            if self.family != "videollama":
                tokens = tokens[:, batch["input_ids"].shape[1] :]
            return {"response": processor.batch_decode(tokens, skip_special_tokens=True)[0].strip()}
