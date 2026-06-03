#!/usr/bin/env python3
import json, subprocess, time, argparse
from datetime import datetime

def get_gpu_memory():
    try:
        result = subprocess.run(["rocm-smi", "--showmeminfo", "vram", "--json"], capture_output=True, text=True, timeout=5)
        return json.loads(result.stdout)
    except: return None

def profile_app(app_cmd, duration=60, interval=0.1):
    trace = []
    proc = subprocess.Popen(app_cmd, shell=True)
    start = time.time()
    while proc.poll() is None and (time.time() - start) < duration:
        trace.append({"timestamp": time.time() - start, "memory": get_gpu_memory()})
        time.sleep(interval)
    proc.wait()
    output = f"memory_trace_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(output, 'w') as f: json.dump(trace, f, indent=2)
    print(f"Trace saved: {output} ({len(trace)} samples)")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--app", required=True)
    p.add_argument("--duration", type=float, default=60)
    args = p.parse_args()
    profile_app(args.app, args.duration)
