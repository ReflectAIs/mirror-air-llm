"""Scalable benchmark harness for AirLLM Adaptive Multi-Layer Streaming (Phase 6B).

Benchmarks multiple models across five configurations and four generation
lengths, measuring throughput, memory, disk I/O and correctness.

Configurations:
    A. Original implementation (adaptive_streaming=False).
    B. Adaptive window size 1.
    C. Adaptive window size 2.
    D. Adaptive window size 3.
    E. Adaptive automatic window sizing.

Infrastructure features:
    * Incremental JSONL result persistence (each run appended immediately).
    * Resume support (skips already-completed runs).
    * Graceful Ctrl+C handling (saves progress, exits cleanly).
    * Per-run timeout (marks timed-out runs explicitly).
    * Progress reporting with estimated remaining time.
    * Separate summary JSON generation.

Usage:
    python benchmarks/benchmark_scalability.py \
        --models HuggingFaceTB/SmolLM-135M,HuggingFaceTB/SmolLM2-360M-Instruct \
        --lengths 16,64 \
        --iterations 5 \
        --output-dir benchmarks/results
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import signal
import statistics
import sys
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "air_llm"))

try:
    import mlx.core as mx
    import psutil
    from airllm.auto_model import AutoModel
except ImportError as e:  # pragma: no cover
    print(f"ERROR: missing dependency: {e}", file=sys.stderr)
    sys.exit(1)


PROMPT = "Once upon a time in a small village, there lived a curious young girl named Lily who loved exploring the forest behind her house."

# Global interrupt flag for graceful Ctrl+C handling.
_interrupted = False


def _handle_sigint(signum, frame):  # noqa: ANN001
    global _interrupted
    _interrupted = True
    print("\n[benchmark] Ctrl+C received — will stop after current run and save progress.", file=sys.stderr)


signal.signal(signal.SIGINT, _handle_sigint)


@dataclass
class RunMetrics:
    """Metrics for a single measured run."""

    model: str
    config: str
    length: int
    iteration: int
    status: str = "ok"  # ok | failed | timed_out
    init_time_s: float = 0.0
    time_to_first_token_s: float = 0.0
    prefill_duration_s: float = 0.0
    steady_state_tok_s: float = 0.0
    total_gen_duration_s: float = 0.0
    peak_resident_mb: float = 0.0
    memory_pressure_events: int = 0
    swap_mb: float = 0.0
    disk_bytes_read: int = 0
    layer_loads_per_token: float = 0.0
    cache_hit_ratio: float = 0.0
    prefetch_wait_s: float = 0.0
    output_matches_reference: bool = True
    error: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


class MemoryMonitor:
    """Tracks peak RSS, memory-pressure events and swap usage."""

    def __init__(self) -> None:
        self.peak_mb = 0.0
        self.pressure_events = 0
        self._process = psutil.Process()

    def _rss_mb(self) -> float:
        try:
            return self._process.memory_info().rss / (1024 * 1024)
        except Exception:  # noqa: BLE001
            return 0.0

    def sample(self) -> None:
        self.peak_mb = max(self.peak_mb, self._rss_mb())
        avail = psutil.virtual_memory().available / (1024 * 1024)
        if avail < 1024:  # < 1 GB available = pressure
            self.pressure_events += 1

    def swap_mb(self) -> float:
        try:
            return psutil.swap_memory().used / (1024 * 1024)
        except Exception:  # noqa: BLE001
            return 0.0

    def reset(self) -> None:
        self.peak_mb = 0.0
        self.pressure_events = 0


class JsonlStore:
    """Incremental JSONL persistence with resume support."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._completed: set = set()
        self._load_existing()

    def _load_existing(self) -> None:
        """Load already-completed run keys so resume skips them."""
        if not self.path.exists():
            return
        with open(self.path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    self._completed.add(self._key(rec))
                except json.JSONDecodeError:
                    continue

    @staticmethod
    def _key(rec: dict) -> str:
        return f"{rec['model']}|{rec['config']}|{rec['length']}|{rec['iteration']}"

    def is_completed(self, model: str, config: str, length: int, iteration: int) -> bool:
        return f"{model}|{config}|{length}|{iteration}" in self._completed

    def append(self, rec: dict) -> None:
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        self._completed.add(self._key(rec))

    def load_all(self) -> List[dict]:
        recs = []
        if not self.path.exists():
            return recs
        with open(self.path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        recs.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
        return recs


def run_single(
    model_name: str,
    config: str,
    length: int,
    iteration: int,
    input_ids,
    reference_tokens: Optional[List[int]],
    monitor: MemoryMonitor,
    timeout_s: float,
) -> RunMetrics:
    """Run one (config, length, iteration) measurement with a timeout."""
    if config == "A":
        kwargs = {"adaptive_streaming": False}
    elif config == "B":
        kwargs = {"adaptive_streaming": True, "window_size": 1, "auto_window": False}
    elif config == "C":
        kwargs = {"adaptive_streaming": True, "window_size": 2, "auto_window": False}
    elif config == "D":
        kwargs = {"adaptive_streaming": True, "window_size": 3, "auto_window": False}
    else:  # E
        kwargs = {"adaptive_streaming": True, "window_size": 2, "auto_window": True}

    metrics = RunMetrics(model=model_name, config=config, length=length, iteration=iteration)
    monitor.reset()

    try:
        t0 = time.time()
        model = AutoModel.from_pretrained(model_name, device="mps", **kwargs)
        init_time = time.time() - t0

        x = mx.array(input_ids)
        t1 = time.time()
        gen = model.model_generate(x, temperature=0)
        first_token = next(gen)
        time_to_first = time.time() - t1
        prefill_dur = time_to_first

        t2 = time.time()
        tokens = [first_token]
        for _ in range(length - 1):
            tokens.append(next(gen))
            if time.time() - t1 > timeout_s:
                metrics.status = "timed_out"
                metrics.error = f"exceeded {timeout_s:.0f}s timeout"
                break
        steady_time = time.time() - t2
        total_gen = time.time() - t1

        metrics.init_time_s = init_time
        metrics.time_to_first_token_s = time_to_first
        metrics.prefill_duration_s = prefill_dur
        metrics.steady_state_tok_s = (len(tokens) - 1) / max(steady_time, 1e-6)
        metrics.total_gen_duration_s = total_gen
        monitor.sample()
        metrics.peak_resident_mb = monitor.peak_mb
        metrics.memory_pressure_events = monitor.pressure_events
        metrics.swap_mb = monitor.swap_mb()

        if reference_tokens is not None:
            metrics.output_matches_reference = list(tokens) == reference_tokens[:len(tokens)]

        if config != "A" and getattr(model, "adaptive_engine", None) is not None:
            stats = model.adaptive_engine.stats
            total_exec = length * model.model_args.n_layers
            metrics.layer_loads_per_token = stats["disk_loads"] / max(length, 1)
            metrics.cache_hit_ratio = stats["cache_hits"] / max(total_exec, 1)
            metrics.prefetch_wait_s = stats.get("prefetch_wait_s", 0.0)

        try:
            model.shutdown()
        except AttributeError:
            pass
        del model
        gc.collect()
    except Exception as exc:  # noqa: BLE001 - record and continue
        metrics.status = "failed"
        metrics.error = f"{type(exc).__name__}: {str(exc)[:200]}"

    return metrics


def _capture_reference(model_name: str, input_ids, length: int) -> List[int]:
    """Capture the reference token sequence from the original path."""
    model = AutoModel.from_pretrained(model_name, device="mps", adaptive_streaming=False)
    gen = model.model_generate(mx.array(input_ids), temperature=0)
    tokens = [next(gen) for _ in range(length)]
    try:
        model.shutdown()
    except AttributeError:
        pass
    del model
    gc.collect()
    return tokens


def benchmark_model(
    model_name: str,
    lengths: List[int],
    iterations: int,
    store: JsonlStore,
    timeout_s: float,
) -> None:
    """Benchmark one model across all configs and lengths, persisting incrementally."""
    monitor = MemoryMonitor()

    probe = AutoModel.from_pretrained(model_name, device="mps", adaptive_streaming=False)
    input_ids = probe.tokenizer(PROMPT, return_tensors="np")["input_ids"]
    try:
        probe.shutdown()
    except AttributeError:
        pass
    del probe
    gc.collect()

    configs = ["A", "B", "C", "D", "E"]
    reference_tokens = None

    total_runs = len(configs) * len(lengths) * iterations
    completed = 0
    t_start = time.time()

    for it in range(iterations):
        if _interrupted:
            print(f"[benchmark] interrupted at iteration {it}; stopping.", file=sys.stderr)
            break
        # Alternate config order each iteration to reduce bias.
        order = configs if it % 2 == 0 else list(reversed(configs))
        for config in order:
            for length in lengths:
                if _interrupted:
                    break
                if store.is_completed(model_name, config, length, it):
                    completed += 1
                    continue

                # Warm-up run (not measured).
                run_single(model_name, config, length, it, input_ids, None, monitor, timeout_s)

                # Measured run.
                metrics = run_single(model_name, config, length, it, input_ids, reference_tokens, monitor, timeout_s)
                store.append(metrics.to_dict())

                if config == "A" and reference_tokens is None and metrics.status == "ok":
                    reference_tokens = _capture_reference(model_name, input_ids, max(lengths))

                completed += 1
                # Progress + ETA.
                elapsed = time.time() - t_start
                per_run = elapsed / max(completed, 1)
                remaining = (total_runs - completed) * per_run
                print(f"[benchmark] {model_name} {config} len={length} it={it} "
                      f"({completed}/{total_runs}) tok/s={metrics.steady_state_tok_s:.2f} "
                      f"status={metrics.status} ETA={remaining/60:.1f}min", file=sys.stderr)


def write_summary(store: JsonlStore, out_path: Path, models: List[str], lengths: List[int]) -> None:
    """Aggregate the JSONL records into a summary JSON."""
    recs = store.load_all()
    summary = {
        "prompt": PROMPT,
        "lengths": lengths,
        "generated_at": datetime.now().isoformat(),
        "models": [],
    }
    for model in models:
        model_recs = [r for r in recs if r["model"] == model]
        model_summary = {"model": model, "runs": model_recs}
        summary["models"].append(model_summary)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[benchmark] summary written to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="AirLLM adaptive scalability benchmark")
    parser.add_argument("--models", default="HuggingFaceTB/SmolLM-135M", help="Comma-separated model list")
    parser.add_argument("--lengths", default="16,64", help="Comma-separated generation lengths")
    parser.add_argument("--iterations", type=int, default=5, help="Measured iterations per config")
    parser.add_argument("--output-dir", default="benchmarks/results", help="Output directory")
    parser.add_argument("--timeout", type=float, default=600, help="Per-run timeout in seconds")
    args = parser.parse_args()

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    lengths = [int(x) for x in args.lengths.split(",") if x.strip()]

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    store = JsonlStore(out_dir / "runs.jsonl")
    summary_path = out_dir / "summary.json"

    for model in models:
        print(f"\n=== Benchmarking {model} ===")
        benchmark_model(model, lengths, args.iterations, store, args.timeout)
        if _interrupted:
            print("[benchmark] interrupted; writing partial summary.", file=sys.stderr)
            break

    write_summary(store, summary_path, models, lengths)


if __name__ == "__main__":
    main()