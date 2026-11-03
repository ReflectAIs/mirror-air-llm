"""Generate graphs from benchmark results JSON (Phase 6B.8).

Produces:
1. Throughput vs model size (tok/s per config).
2. Memory usage vs window size.

Usage:
    python benchmarks/plot_results.py --input results.json --outdir plots/
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    print("matplotlib not installed; install with: pip install matplotlib")
    sys.exit(1)


def load_results(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def mean_of(runs, config, length, attr):
    vals = [r[attr] for r in runs if r["config"] == config and r["length"] == length]
    return statistics.mean(vals) if vals else 0.0


def plot_throughput_vs_model(data, outdir):
    """Throughput (tok/s) vs model size for each config."""
    models = []
    configs = ["A", "B", "C", "D", "E"]
    # Use length 64 as the representative length.
    length = 64
    tok_s_by_config = {c: [] for c in configs}

    for m in data["models"]:
        models.append(m["model"].split("/")[-1])
        for c in configs:
            tok_s_by_config[c].append(mean_of(m["runs"], c, length, "steady_state_tok_s"))

    x = range(len(models))
    for c in configs:
        plt.plot(x, tok_s_by_config[c], marker="o", label=f"Config {c}")
    plt.xticks(list(x), models, rotation=15)
    plt.xlabel("Model")
    plt.ylabel(f"Steady-state tok/s (length {length})")
    plt.title("Throughput vs Model Size")
    plt.legend()
    plt.tight_layout()
    os.makedirs(outdir, exist_ok=True)
    out = os.path.join(outdir, "throughput_vs_model.png")
    plt.savefig(out)
    plt.close()
    print(f"Saved {out}")


def plot_memory_vs_window(data, outdir):
    """Peak memory vs window size for the largest model."""
    if not data["models"]:
        return
    # Use the last (largest) model.
    m = data["models"][-1]
    length = 64
    configs = ["A", "B", "C", "D", "E"]
    labels = ["A(orig)", "B(W1)", "C(W2)", "D(W3)", "E(auto)"]
    peaks = [mean_of(m["runs"], c, length, "peak_resident_mb") for c in configs]

    plt.bar(labels, peaks, color=["#888", "#4c72b0", "#55a868", "#c44e52", "#8172b2"])
    plt.ylabel(f"Peak resident memory (MB), length {length}")
    plt.title(f"Memory vs Window Size ({m['model'].split('/')[-1]})")
    for i, v in enumerate(peaks):
        plt.text(i, v, f"{v:.0f}", ha="center", va="bottom")
    plt.tight_layout()
    os.makedirs(outdir, exist_ok=True)
    out = os.path.join(outdir, "memory_vs_window.png")
    plt.savefig(out)
    plt.close()
    print(f"Saved {out}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Results JSON path")
    parser.add_argument("--outdir", default="benchmarks/plots", help="Output dir")
    args = parser.parse_args()

    data = load_results(args.input)
    plot_throughput_vs_model(data, args.outdir)
    plot_memory_vs_window(data, args.outdir)


if __name__ == "__main__":
    main()