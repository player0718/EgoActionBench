"""Video decoding and block-diagonal attention for the recorded model environments."""

import sys
import types
from itertools import pairwise


def torchcodec_index_lists():
    # The pinned Qwen2 sampler's float-step arange can emit an extra index
    # equal to numFrames (e.g. 307 frames, requested 30). Remove only invalid
    # indices before decoding, so video metadata records the actual samples.
    from transformers.models.qwen2_vl.video_processing_qwen2_vl import (
        Qwen2VLVideoProcessor,
    )

    sample = Qwen2VLVideoProcessor.sample_frames
    if not getattr(sample, "_bounds_compat", False):

        def bounded_sample(self, metadata, *args, **kwargs):
            indices = sample(self, metadata, *args, **kwargs)
            valid = (indices >= 0) & (indices < metadata.total_num_frames)
            self.last_sampling_bounds_repair = None
            if not bool(valid.all()):
                self.last_sampling_bounds_repair = {
                    "removed_indices": indices[~valid].tolist(),
                    "total_num_frames": metadata.total_num_frames,
                    "original_count": len(indices),
                    "actual_count": int(valid.sum()),
                }
                indices = indices[valid]
            return indices

        bounded_sample._bounds_compat = True
        Qwen2VLVideoProcessor.sample_frames = bounded_sample
    try:
        from torchcodec.decoders import VideoDecoder
    except ImportError:
        return
    original = VideoDecoder.get_frames_at
    if getattr(original, "_index_list_compat", False):
        return

    def get_frames_at(self, indices):
        if hasattr(indices, "tolist"):
            indices = indices.tolist()
        return original(self, indices)

    get_frames_at._index_list_compat = True
    VideoDecoder.get_frames_at = get_frames_at


def block_attention(query, key, value, boundaries):
    """Exactly the existing block-diagonal attention without its dense global mask."""
    import torch
    import torch.nn.functional as F

    bounds = boundaries.tolist()
    sizes = [b - a for a, b in pairwise(bounds)]
    # Video frames normally share a size: batch them for fused SDPA kernels.
    if len(set(sizes)) == 1:
        n = sizes[0]
        shape = (len(sizes), n, query.shape[1], query.shape[2])
        q, k, v = (x.reshape(shape).transpose(1, 2) for x in (query, key, value))
        return (
            F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
            .transpose(1, 2)
            .reshape(query.shape)
        )
    outputs = []
    for a, b in pairwise(bounds):
        q, k, v = (x[a:b].transpose(0, 1).unsqueeze(0) for x in (query, key, value))
        outputs.append(
            F.scaled_dot_product_attention(q, k, v, dropout_p=0.0).squeeze(0).transpose(0, 1)
        )
    return torch.cat(outputs, dim=0)


def videollama_block_sdpa(model):
    patched = 0
    for module in model.modules():
        if module.__class__.__name__ != "VisionSdpaAttention":
            continue
        rope = sys.modules[module.__class__.__module__].apply_rotary_pos_emb_vision

        def forward(self, hidden_states, cu_seqlens, rotary_pos_emb=None, _rope=rope):
            length = hidden_states.shape[0]
            q, k, v = (
                proj(hidden_states).view(length, self.num_heads, self.head_dim)
                for proj in (self.q_proj, self.k_proj, self.v_proj)
            )
            q = _rope(q.unsqueeze(0), rotary_pos_emb).squeeze(0)
            k = _rope(k.unsqueeze(0), rotary_pos_emb).squeeze(0)
            result = block_attention(q, k, v, cu_seqlens)
            return self.out_proj(result.reshape(length, -1))

        module.forward = types.MethodType(forward, module)
        patched += 1
    if not patched:
        raise RuntimeError("VideoLLaMA3 vision SDPA compatibility patch matched no layers")
