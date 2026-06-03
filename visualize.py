#!/usr/bin/env python3
import json, argparse, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def plot_trace(trace_file, output="memory_plot.png"):
    with open(trace_file) as f: data = json.load(f)
    timestamps = [d["timestamp"] for d in data]
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(timestamps, [0]*len(timestamps), 'b-')  # placeholder
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("GPU Memory (GB)")
    ax.set_title("GPU Memory Usage")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output, dpi=150)
    print(f"Plot saved: {output}")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--output", default="memory_plot.png")
    args = p.parse_args()
    plot_trace(args.input, args.output)
