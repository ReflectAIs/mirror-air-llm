# Installing AirLLM Adaptive on macOS (Apple Silicon)

This guide covers installing and running AirLLM Adaptive on an **Apple M1 Pro
with 16 GB unified memory**.

## 1. Prerequisites

- macOS 12+ (Monterey or newer).
- Apple Silicon (M1/M1 Pro/M1 Max/M2/M3).
- Python 3.9 – 3.11 (MLX requires a compatible Python).
- Homebrew (for installing Python if needed).

## 2. Create a Virtual Environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

## 3. Install Dependencies

Install the core MLX and transformers dependencies:

```bash
pip install --upgrade pip
pip install mlx mlx-lm transformers torch sentencepiece tqdm psutil safetensors
```

> **Note**: Do **not** install `bitsandbytes` on Apple Silicon — it does not
> support MPS. The adaptive engine does not require it.

## 4. Install AirLLM Adaptive

From the repository root:

```bash
pip install -e air_llm/
```

## 5. Verify the Install

```bash
python -c "import airllm; print('airllm OK')"
```

## 6. Run a Model with Adaptive Streaming

```python
from airllm.auto_model import AutoModel

model = AutoModel.from_pretrained(
    "meta-llama/Llama-2-7b-chat-hf",
    device="mps",
    adaptive_streaming=True,      # enable the adaptive engine
    window_size=2,                # 1, 2 or 3 resident layers
    max_resident_layers=3,
    memory_safety_reserve_gb=4,   # keep 4 GB free to avoid OOM
    prefetch_distance=1,
    auto_window=False,            # True to auto-select the window from memory
)

output = model.generate("Once upon a time", max_new_tokens=64)
print(output)
```

## 7. Recommended Settings for M1 Pro / 16 GB

| Setting | Recommended value | Rationale |
|---------|-------------------|-----------|
| `device` | `"mps"` | Uses the Apple GPU via PyTorch MPS. |
| `window_size` | `2` | Balances residency vs memory pressure on 16 GB. |
| `max_resident_layers` | `3` | Hard cap to bound memory use. |
| `memory_safety_reserve_gb` | `4` | Keeps 4 GB free for activations/KV cache. |
| `prefetch_distance` | `1` | Prefetch one layer ahead. |
| `auto_window` | `True` | Let the manager pick the window from memory. |

## 8. Running the Tests

The core adaptive components are dependency-light and can be tested without MLX:

```bash
cd air_llm
python -m unittest tests.test_adaptive_layer_manager \
    tests.test_prefetch_queue \
    tests.test_multi_layer_stream
```

## 9. Running the Benchmarks

Component-level benchmark (no model required):

```bash
python benchmarks/benchmark_component_level.py
```

End-to-end benchmark (requires a real checkpoint):

```bash
python benchmarks/benchmark_adaptive_streaming.py \
    --model meta-llama/Llama-2-7b-chat-hf \
    --prompt "Once upon a time" \
    --max-new-tokens 64 \
    --iterations 3 \
    --device mps \
    --output results.json
```

## 10. Troubleshooting

- **`ModuleNotFoundError: mlx`**: install MLX (`pip install mlx mlx-lm`).
- **OOM during generation**: lower `window_size` to `1` or increase
  `memory_safety_reserve_gb`.
- **Slow first token**: the first layer is loaded synchronously; a larger
  `prefetch_distance` does not help the very first layer.
- **Unsupported model on macOS**: the MLX backend only runs Llama-style models
  (`LlamaForCausalLM`, `MistralForCausalLM`).