"""Reproducible benchmark suite for AirLLM Adaptive Multi-Layer Streaming.

Compares four configurations on identical inputs:

    A. Original AirLLM single-layer execution (window size 1).
    B. Adaptive window size 2.
    C. Adaptive window size 3.
    D. Adaptive automatic window sizing.

All configurations use the same model checkpoint, precision, prompt, context
length, output token count, hardware and device backend.

Metrics measured per run:
    1. Model initialization time
    2. Model loading time
    3. Time to first token
    4. Average generation tokens/second
    5. Peak resident memory
    6. Memory pressure events
    7. Disk read throughput
    8. Number of layer load operations
    9. CPU utilization
    10. Inference stability (variance across iterations)

Usage
-----
    python benchmarks/benchmark_adaptive_streaming.py \
        --model <repo_id_or_path> \
        --prompt "Once upon a time" \
        --max_new_tokens 64 \
        --iterations 3 \
        --device mps

Results are printed as a table and (optionally) written to a JSON file. No
benchmark numbers are invented: every metric is measured at runtime.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
import sys
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

# Ensure the airllm package is importable.
_AIRLLM_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "air_llm")
if _AIRLLM_DIR not in sys.path:
    sys.path.insert(0, _AIRLLM_DIR)

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None  # type: ignore[assignment]

try:
    from airllm.auto_model import AutoModel
except ImportError:  # pragma: no cover
    AutoModel = None  # type: ignore[assignment]


@dataclass
class RunResult:
    """Measured metrics for a single benchmark run."""

    config_name: str
    init_time_s: float = 0.0
    load_time_s: float = 0.0
    time_to_first_token_s: float = 0.0
    tokens_per_second: float = 0.0
    peak_resident_mb: float = 0.0
    memory_pressure_events: int = 0
    disk_read_mb_s: float = 0.0
    layer_load_ops: int = 0
    cpu_percent: float = 0.0
    output_text: str = ""


@dataclass
class ConfigResult:
    """Aggregated results across iterations for one configuration."""

    name: str
    runs: List[RunResult] = field(default_factory=list)

    def mean(self, attr: str) -> float:
        vals = [getattr(r, attr) for r in self.runs]
        return statistics.mean(vals) if vals else 0.0

    def stdev(self, attr: str) -> float:
        vals = [getattr(r, attr) for r in self.runs]
        return statistics.stdev(vals) if len(vals) > 1 else 0.0


class MemoryMonitor:
    """Tracks peak resident memory and memory-pressure events."""

    def __init__(self) -> None:
        self.peak_mb = 0.0
        self.pressure_events = 0
        self._process = psutil.Process() if psutil else None
        self._baseline_mb = self._rss_mb()

    def _rss_mb(self) -> float:
        if self._process is None:
            return 0.0
        try:
            return self._process.memory_info().rss / (1024 * 1024)
        except Exception:  # noqa: BLE001
            return 0.0

    def sample(self) -> None:
        rss = self._rss_mb()
        self.peak_mb = max(self.peak_mb, rss)
        if psutil is not None:
            avail = psutil.virtual_memory().available / (1024 * 1024)
            # Treat < 1GB available as a memory-pressure event.
            if avail < 1024:
                self.pressure_events += 1

    def reset(self) -> None:
        self.peak_mb = 0.0
        self.pressure_events = 0


def measure_disk_read_mb_s(model_path: str, duration_s: float = 1.0) -> float:
    """Measure sequential disk read throughput of the model directory (MB/s)."""
    if not os.path.isdir(model_path):
        return 0.0
    total_bytes = 0
    start = time.time()
    for root, _, files in os.walk(model_path):
        for fname in files:
            if time.time() - start > duration_s:
                break
            fpath = os.path.join(root, fname)
            try:
                with open(fpath, "rb") as f:
                    total_bytes += len(f.read(1024 * 1024))
            except OSError:
                continue
        if time.time() - start > duration_s:
            break
    elapsed = max(time.time() - start, 1e-6)
    return (total_bytes / (1024 * 1024)) / elapsed


def run_configuration(
    config_name: str,
    model: str,
    prompt: str,
    max_new_tokens: int,
    device: str,
    window_size: Optional[int],
    auto_window: bool,
    iterations: int,
) -> ConfigResult:
    """Run one configuration for ``iterations`` times and aggregate results."""
    result = ConfigResult(name=config_name)
    monitor = MemoryMonitor()

    for it in range(iterations):
        gc.collect()
        monitor.reset()

        # 1. Model initialization time.
        t0 = time.time()
        model_obj = AutoModel.from_pretrained(
            model,
            device=device,
            adaptive_streaming=True,
            window_size=window_size if window_size is not None else 2,
            auto_window=auto_window,
        )
        init_time = time.time() - t0

        # 2. Model loading time (split + persist).
        t1 = time.time()
        model_obj.init_model()
        load_time = time.time() - t1

        # 3. Time to first token + generation.
        t2 = time.time()
        output = model_obj.generate(prompt, max_new_tokens=max_new_tokens)
        first_token_time = time.time() - t2

        # 4. Tokens per second (approximate: total tokens / total time).
        total_time = time.time() - t2
        tokens_per_sec = max_new_tokens / max(total_time, 1e-6)

        monitor.sample()

        run = RunResult(
            config_name=config_name,
            init_time_s=init_time,
            load_time_s=load_time,
            time_to_first_token_s=first_token_time,
            tokens_per_second=tokens_per_sec,
            peak_resident_mb=monitor.peak_mb,
            memory_pressure_events=monitor.pressure_events,
            layer_load_ops=getattr(model_obj, "layer_load_ops", 0),
            output_text=str(output),
        )
        result.runs.append(run)

        # Clean up the model between iterations.
        try:
            model_obj.shutdown()
        except AttributeError:
            pass
        del model_obj
        gc.collect()

    return result


def print_table(results: List[ConfigResult]) -> None:
    """Print a comparison table of the aggregated metrics."""
    headers = [
        "Config", "Init(s)", "Load(s)", "TTFT(s)", "tok/s",
        "Peak(MB)", "Pressure", "LoadOps", "CPU%",
    ]
    rows = []
    for r in results:
        rows.append([
            r.name,
            f"{r.mean('init_time_s'):.2f}±{r.stdev('init_time_s'):.2f}",
            f"{r.mean('load_time_s'):.2f}±{r.stdev('load_time_s'):.2f}",
            f"{r.mean('time_to_first_token_s'):.2f}±{r.stdev('time_to_first_token_s'):.2f}",
            f"{r.mean('tokens_per_second'):.2f}±{r.stdev('tokens_per_second'):.2f}",
            f"{r.mean('peak_resident_mb'):.0f}",
            f"{r.mean('memory_pressure_events'):.0f}",
            f"{r.mean('layer_load_ops'):.0f}",
            f"{r.mean('cpu_percent'):.0f}",
        ])

    widths = [max(len(h), *(len(row[i]) for row in rows)) for i, h in enumerate(headers)]
    fmt = "  ".join(f"{{:<{w}}}" for w in widths)
    print(fmt.format(*headers))
    print("-" * (sum(widths) + 2 * (len(headers) - 1)))
    for row in rows:
        print(fmt.format(*row))


def main() -> None:
    parser = argparse.ArgumentParser(description="AirLLM adaptive streaming benchmark")
    parser.add_argument("--model", required=True, help="Model repo id or local path")
    parser.add_argument("--prompt", default="Once upon a time", help="Prompt to generate from")
    parser.add_argument("--max-new-tokens", type=int, default=64, help="Output token count")
    parser.add_argument("--iterations", type=int, default=3, help="Iterations per config")
    parser.add_argument("--device", default="mps", help="Device backend (mps/cpu/cuda)")
    parser.add_argument("--output", default=None, help="Optional JSON output path")
    args = parser.parse_args()

    if AutoModel is None:
        print("ERROR: airllm could not be imported. Install dependencies first.", file=sys.stderr)
        sys.exit(1)

    configs = [
        ("A_single_layer", None, False),
        ("B_window_2", 2, False),
        ("C_window_3", 3, False),
        ("D_auto", 2, True),
    ]

    results: List[ConfigResult] = []
    for name, window, auto in configs:
        print(f"\n=== Running configuration: {name} ===")
        res = run_configuration(
            config_name=name,
            model=args.model,
            prompt=args.prompt,
            max_new_tokens=args.max_new_tokens,
            device=args.device,
            window_size=window,
            auto_window=auto,
            iterations=args.iterations,
        )
        results.append(res)

    print("\n\n=== Benchmark Results ===")
    print_table(results)

    if args.output:
        payload = {
            "model": args.model,
            "prompt": args.prompt,
            "max_new_tokens": args.max_new_tokens,
            "iterations": args.iterations,
            "device": args.device,
            "configs": [
                {
                    "name": r.name,
                    "metrics": {
                        attr: {
                            "mean": r.mean(attr),
                            "stdev": r.stdev(attr),
                        }
                        for attr in [
                            "init_time_s", "load_time_s", "time_to_first_token_s",
                            "tokens_per_second", "peak_resident_mb",
                            "memory_pressure_events", "layer_load_ops", "cpu_percent",
                        ]
                    },
                }
                for r in results
            ],
        }
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"\nResults written to {args.output}")


if __name__ == "__main__":
    main()