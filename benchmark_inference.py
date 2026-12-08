"""
Inference latency benchmark for the 1D, 2D and 3D CNNs (one 40-sample window at a time).

Run from the project folder:
    python benchmark_inference.py

Prints the median and 95th percentile latency per window on CPU (single thread and all
threads) and on GPU if available, and saves the table to results/summary/inference_latency.csv.
Untrained weights are used: latency does not depend on the weight values.
"""
import os
import time

import numpy as np
import pandas as pd
import torch

from neural_drive_decoder import NeuralInterface_1D, NeuralInterface_2D, NeuralInterface_3D

N_WARMUP = 200
N_RUNS = 2000          # windows timed per model and device
NODES = [128, 128, 128, 64, 256]


def build(model_type):
    if model_type == "1D":
        return NeuralInterface_1D(numChannels=64, classes=4, winLen=40, numNodes=NODES), (1, 64, 40)
    if model_type == "2D":
        return NeuralInterface_2D(classes=4, frameSize=(40, 13, 5), numNodes=NODES), (1, 40, 13, 5)
    return NeuralInterface_3D(classes=4, frameSize=(1, 40, 13, 5), numNodes=NODES), (1, 1, 40, 13, 5)


@torch.no_grad()
def time_model(model, shape, device):
    model = model.to(device).eval()
    x = torch.randn(*shape, device=device)
    for _ in range(N_WARMUP):
        model(x)
    times = []
    for _ in range(N_RUNS):
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)
    t = np.array(times)
    return np.median(t), np.percentile(t, 95)


if __name__ == "__main__":
    rows = []
    settings = [("CPU, 1 thread", torch.device("cpu"), 1),
                ("CPU, all threads", torch.device("cpu"), os.cpu_count())]
    if torch.cuda.is_available():
        settings.append((f"GPU ({torch.cuda.get_device_name(0)})", torch.device("cuda"), None))
    for label, device, threads in settings:
        if threads:
            torch.set_num_threads(threads)
        for mt in ["1D", "2D", "3D"]:
            model, shape = build(mt)
            med, p95 = time_model(model, shape, device)
            rows.append({"model": mt, "device": label, "median_ms": round(med, 3), "p95_ms": round(p95, 3),
                         "meets_9.8ms_budget": p95 < 9.8})
            print(f"{mt}  {label:40s} median {med:7.3f} ms   p95 {p95:7.3f} ms")
    out = os.path.join("results", "summary", "inference_latency.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print("Saved", out)
