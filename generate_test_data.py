#!/usr/bin/env python3
"""
Generate a fake ROCm trace JSON for testing the visualizer.
Simulates a realistic memory allocation pattern: ramp up, steady state, cleanup.

Usage:
    python generate_test_data.py --output test_trace.json --events 500
"""

import json
import random
import argparse


def generate_trace(num_events=500, max_allocs=50, max_size_mb=512):
    """Generate synthetic HIP memory trace events."""
    events = []
    ts = 1_000_000_000  # start at 1 second (in ns)
    active_ptrs = {}
    ptr_counter = 0x7f0000000000

    for i in range(num_events):
        ts += random.randint(1000, 100000)  # 1us to 100us between events

        if len(active_ptrs) < max_allocs and (not active_ptrs or random.random() < 0.6):
            # allocate
            size = random.choice([4096, 65536, 1048576, 4194304]) * random.randint(1, max_size_mb)
            size = min(size, max_size_mb * 1048576)
            ptr = ptr_counter
            ptr_counter += 0x1000

            events.append({
                "cat": "hip",
                "name": "hipMalloc",
                "ph": "X",
                "ts": ts / 1000,  # rocprof uses microseconds sometimes
                "dur": random.randint(1, 50),
                "args": {
                    "ptr": f"0x{ptr:x}",
                    "size": size,
                    "device": 0
                }
            })
            active_ptrs[ptr] = size
        elif active_ptrs:
            # free
            ptr = random.choice(list(active_ptrs.keys()))
            del active_ptrs[ptr]

            events.append({
                "cat": "hip",
                "name": "hipFree",
                "ph": "X",
                "ts": ts / 1000,
                "dur": random.randint(1, 20),
                "args": {
                    "ptr": f"0x{ptr:x}",
                    "device": 0
                }
            })

    return events


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", "-o", default="test_trace.json")
    parser.add_argument("--events", "-n", type=int, default=500)
    args = parser.parse_args()

    events = generate_trace(args.events)
    with open(args.output, "w") as f:
        json.dump(events, f, indent=2)

    print(f"[+] Generated {len(events)} events -> {args.output}")


if __name__ == "__main__":
    main()
