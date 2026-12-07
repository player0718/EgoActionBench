#!/usr/bin/env bash

export VLLM_BATCH_INVARIANT=1
exec vllm serve Qwen/Qwen3-32B --served-model-name Qwen3-32B \
  --host 127.0.0.1 --port 8000 --tensor-parallel-size 2 --dtype bfloat16 \
  --max-model-len 32768 --reasoning-parser qwen3
