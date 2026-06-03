# amd-gpu-memory-visualizer

Python tool for visualizing AMD GPU memory allocation patterns over time. Reads rocprof/HIP memory trace output and generates timeline plots.

Useful for finding memory leaks, understanding peak usage, and optimizing buffer management.

## What it does

- Parses HIP memory trace logs (from `rocprof --hip-trace`)
- Plots memory allocation timeline (alloc/free events)
- Shows peak memory usage, fragmentation, and leak detection
- Generates matplotlib plots as PNG

## Quick start

```bash
pip install matplotlib numpy

# generate trace first
rocprof --hip-trace -o trace.json ./my_app

# visualize
python visualizer.py --input trace.json --output memory_timeline.png
```

## Output

- Timeline plot showing allocations over time
- Summary stats: peak usage, num allocs, num frees
- Highlights potential leaks (allocs without matching frees)

## Notes

Works with ROCm 5.x trace format. ROCm 6.0 changed the JSON schema slightly
so you might need to adjust the parser (see TODO).

I wrote this because I couldn't find a good memory visualization tool for
AMD GPUs. NVIDIA has nice tools in Nsight, but on AMD we're stuck with raw
rocprof output. This at least makes it visual.

## TODO
- [ ] Support ROCm 6.0 trace format changes
- [ ] Add VRAM vs system memory distinction
- [ ] Interactive HTML output with plotly
- [ ] Compare two traces side-by-side
