#!/usr/bin/env python3
"""
GPU Memory Visualizer for AMD ROCm/HIP applications.

Parses rocprof --hip-trace JSON output and generates memory timeline plots.
Helps identify memory leaks, peak usage, and allocation patterns.

Usage:
    python visualizer.py --input trace.json --output memory_timeline.png
    python visualizer.py --input trace.json --format plotly --output report.html

Requires: matplotlib, numpy
Optional: plotly (for interactive HTML reports)
"""

import argparse
import json
import sys
import os
from collections import defaultdict
from dataclasses import dataclass, field
from typing import List, Dict, Optional

import matplotlib
matplotlib.use('Agg')  # no display needed
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np


@dataclass
class MemEvent:
    """Single memory allocation/free event."""
    timestamp: int  # nanoseconds
    event_type: str  # 'malloc' or 'free'
    ptr: int  # device pointer (as int)
    size: int  # bytes
    device_id: int = 0
    kind: str = ""  # 'hipMalloc', 'hipFree', etc.


@dataclass
class MemState:
    """Track current memory state."""
    total_allocated: int = 0
    peak_allocated: int = 0
    alloc_count: int = 0
    free_count: int = 0
    active_allocs: Dict[int, int] = field(default_factory=dict)  # ptr -> size
    timeline: List[tuple] = field(default_factory=list)  # (ts, total)


def parse_trace(json_path: str) -> List[MemEvent]:
    """Parse rocprof HIP trace JSON.
    
    The format varies between ROCm versions. This works for ROCm 5.x.
    For 6.0+ the trace structure might be different.
    
    TODO: handle both formats gracefully
    """
    with open(json_path) as f:
        data = json.load(f)

    events = []
    
    # rocprof JSON has a list of trace events
    # Format: {"cat": "hip", "name": "hipMalloc", "ts": ..., "args": {...}, ...}
    trace_events = data if isinstance(data, list) else data.get("traceEvents", data.get("events", []))
    
    for evt in trace_events:
        name = evt.get("name", "")
        
        # filter for memory operations only
        if name in ("hipMalloc", "hipMallocHost", "hipMallocManaged",
                     "hipFree", "hipFreeHost",
                     "hipMemcpy", "hipMemcpyAsync"):
            
            ts = evt.get("ts", 0)
            args = evt.get("args", {})
            
            ptr = 0
            size = 0
            
            # extract pointer and size from args
            # args format is inconsistent across rocprof versions...
            if "ptr" in args:
                ptr = int(args["ptr"], 16) if isinstance(args["ptr"], str) else args["ptr"]
            if "size" in args:
                size = args["size"]
            if "returnValue" in args and "ptr" not in args:
                # some versions put the returned pointer here
                ret = args["returnValue"]
                if isinstance(ret, str) and ret.startswith("0x"):
                    ptr = int(ret, 16)
            
            if name in ("hipMalloc", "hipMallocHost", "hipMallocManaged"):
                events.append(MemEvent(ts, "malloc", ptr, size, kind=name))
            elif name in ("hipFree", "hipFreeHost"):
                events.append(MemEvent(ts, "free", ptr, 0, kind=name))
    
    events.sort(key=lambda e: e.timestamp)
    
    if not events:
        print("WARNING: No memory events found in trace. Check format.", file=sys.stderr)
        print("  This parser works with ROCm 5.x trace output.", file=sys.stderr)
    
    return events


def simulate_memory_state(events: List[MemEvent]) -> MemState:
    """Walk through events and track memory state."""
    state = MemState()
    
    for evt in events:
        if evt.event_type == "malloc":
            state.total_allocated += evt.size
            state.alloc_count += 1
            state.active_allocs[evt.ptr] = evt.size
            state.peak_allocated = max(state.peak_allocated, state.total_allocated)
        elif evt.event_type == "free":
            if evt.ptr in state.active_allocs:
                freed = state.active_allocs.pop(evt.ptr)
                state.total_allocated -= freed
            state.free_count += 1
        
        state.timeline.append((evt.timestamp, state.total_allocated))
    
    return state


def plot_timeline(state: MemState, output_path: str, title: str = "GPU Memory Timeline"):
    """Generate matplotlib timeline plot."""
    if not state.timeline:
        print("No timeline data to plot.", file=sys.stderr)
        return
    
    # normalize timestamps to seconds from start
    t0 = state.timeline[0][0]
    times = [(ts - t0) / 1e9 for ts, _ in state.timeline]  # convert to seconds
    sizes = [size / (1024**3) for _, size in state.timeline]  # convert to GB
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), height_ratios=[3, 1])
    
    # top plot: memory usage over time
    ax1.fill_between(times, sizes, alpha=0.3, color='tab:blue')
    ax1.plot(times, sizes, color='tab:blue', linewidth=1)
    ax1.axhline(y=max(sizes), color='red', linestyle='--', alpha=0.7, label=f'Peak: {max(sizes):.2f} GB')
    ax1.set_ylabel("Allocated Memory (GB)")
    ax1.set_title(title)
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # bottom plot: allocation event count
    # bin events by time
    if len(times) > 1:
        n_bins = min(100, len(times))
        bins = np.linspace(times[0], times[-1], n_bins)
        alloc_counts = np.zeros(n_bins - 1)
        
        # this is rough but works for visualization
        for i in range(1, len(times)):
            bin_idx = np.searchsorted(bins[1:], times[i])
            if 0 <= bin_idx < len(alloc_counts):
                alloc_counts[bin_idx] += 1
        
        bin_centers = (bins[:-1] + bins[1:]) / 2
        ax2.bar(bin_centers, alloc_counts, width=(bins[1]-bins[0])*0.8, color='tab:orange', alpha=0.7)
    
    ax2.set_xlabel("Time (seconds)")
    ax2.set_ylabel("Events per bin")
    ax2.set_title("Memory Event Density")
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    print(f"[+] Saved plot to {output_path}")


def print_summary(state: MemState):
    """Print memory usage summary."""
    print("\n=== Memory Summary ===")
    print(f"  Peak allocated: {state.peak_allocated / (1024**3):.3f} GB")
    print(f"  Final allocated: {state.total_allocated / (1024**3):.3f} GB")
    print(f"  Total allocations: {state.alloc_count}")
    print(f"  Total frees: {state.free_count}")
    print(f"  Leaked (no free): {state.alloc_count - state.free_count}")
    
    if state.active_allocs:
        print(f"\n  !! {len(state.active_allocs)} allocations without matching free:")
        for ptr, size in list(state.active_allocs.items())[:5]:
            print(f"    0x{ptr:x}: {size / 1024:.1f} KB")
        if len(state.active_allocs) > 5:
            print(f"    ... and {len(state.active_allocs) - 5} more")
        print("  (might be false positive if trace was cut short)")


def main():
    parser = argparse.ArgumentParser(description="AMD GPU Memory Visualizer")
    parser.add_argument("--input", "-i", required=True, help="rocprof trace JSON file")
    parser.add_argument("--output", "-o", default="memory_timeline.png", help="Output plot file")
    parser.add_argument("--title", default="AMD GPU Memory Timeline", help="Plot title")
    args = parser.parse_args()
    
    if not os.path.exists(args.input):
        print(f"ERROR: {args.input} not found", file=sys.stderr)
        sys.exit(1)
    
    print(f"[*] Parsing {args.input}...")
    events = parse_trace(args.input)
    print(f"[*] Found {len(events)} memory events")
    
    state = simulate_memory_state(events)
    print_summary(state)
    
    plot_timeline(state, args.output, args.title)


if __name__ == "__main__":
    main()
