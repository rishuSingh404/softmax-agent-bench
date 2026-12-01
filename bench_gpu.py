"""Standalone GPU premeasurement for a row-wise fp32 Triton softmax (see SPEC.md, GPU script contract).

Usage: python bench_gpu.py [--output PATH]   (or call main() under IPython/remote execution)
Requires CUDA + torch + triton (preinstalled on Colab). No local imports.
"""
import argparse
import json
import os
import platform
import random
import statistics
import subprocess
import sys

import torch
import triton
import triton.language as tl

SHAPES = [(1025, 257), (2049, 513), (1024, 1000)]
ROWS_PER_PROGRAM = [1, 2, 4, 8]
NUM_WARPS = [1, 2, 4, 8]
RTOL, ATOL = 1e-4, 1e-6
WARMUP, REPS, LAUNCHES_PER_GRAPH = 10, 50, 20
TAIL_ROWS = 13  # not a multiple of any rows_per_program > 1
DEFAULT_OUT = "/content/softmax_measurements.json" if os.path.isdir("/content") else "softmax_measurements.json"


@triton.jit
def _row_kernel(x_ptr, y_ptr, sx, sy, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols
    x = tl.load(x_ptr + row * sx + cols, mask=mask, other=-float("inf"))
    x = x - tl.max(x, axis=0)
    num = tl.exp(x)
    tl.store(y_ptr + row * sy + cols, num / tl.sum(num, axis=0), mask=mask)


@triton.jit
def _batch_kernel(x_ptr, y_ptr, sx, sy, n_rows, n_cols, R: tl.constexpr, BLOCK: tl.constexpr):
    rows = tl.program_id(0) * R + tl.arange(0, R)
    cols = tl.arange(0, BLOCK)
    mask = (rows[:, None] < n_rows) & (cols[None, :] < n_cols)
    x = tl.load(x_ptr + rows[:, None] * sx + cols[None, :], mask=mask, other=-float("inf"))
    valid_rows = rows < n_rows
    row_max = tl.where(valid_rows, tl.max(x, axis=1), 0.0)
    num = tl.exp(x - row_max[:, None])
    denominator = tl.where(valid_rows, tl.sum(num, axis=1), 1.0)
    y = num / denominator[:, None]
    tl.store(y_ptr + rows[:, None] * sy + cols[None, :], y, mask=mask)


def launch(x, y, r, w):
    n_rows, n_cols = x.shape
    block = triton.next_power_of_2(n_cols)
    if r == 1:
        _row_kernel[(n_rows,)](x, y, x.stride(0), y.stride(0), n_cols, BLOCK=block, num_warps=w)
    else:
        _batch_kernel[(triton.cdiv(n_rows, r),)](x, y, x.stride(0), y.stride(0), n_rows, n_cols,
                                                 R=r, BLOCK=block, num_warps=w)


def make_cases(rows, cols):
    """Fixed-seed fp32 correctness inputs: random, large positive/negative offsets, row tail."""
    def rnd(n, seed):
        g = torch.Generator(device="cuda").manual_seed(seed)
        return torch.randn(n, cols, device="cuda", dtype=torch.float32, generator=g)
    return [("randn", rnd(rows, 0)),
            ("offset_pos_1e4", rnd(rows, 1) * 5 + 1e4),
            ("offset_neg_scaled", rnd(rows, 2) * 50 - 3e3),
            (f"row_tail_{TAIL_ROWS}", rnd(TAIL_ROWS, 3) * 10)]


def time_ms(fn):
    """Median per-kernel CUDA event time in a warmed 20-launch CUDA graph."""
    for _ in range(WARMUP):
        fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(LAUNCHES_PER_GRAPH):
            fn()
    graph.replay()
    events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
              for _ in range(REPS)]
    for start, end in events:
        start.record()
        graph.replay()
        end.record()
    torch.cuda.synchronize()
    return statistics.median(start.elapsed_time(end) / LAUNCHES_PER_GRAPH
                             for start, end in events)


def hardware_info():
    info = {"gpu_name": torch.cuda.get_device_name(0), "torch": torch.__version__,
            "triton": getattr(triton, "__version__", None), "cuda": torch.version.cuda,
            "hip": getattr(torch.version, "hip", None), "python": platform.python_version(), "driver": None,
            "protocol": {"dtype": "float32", "rtol": RTOL, "atol": ATOL, "warmup": WARMUP, "reps": REPS,
                         "stat": "median", "timer": "cuda_events_cuda_graph",
                         "launches_per_graph": LAUNCHES_PER_GRAPH,
                         "note": "preallocated outputs for both arms; warm cache; seeded candidate order"}}
    try:
        info["driver"] = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                        capture_output=True, text=True, timeout=10).stdout.strip() or None
    except Exception:
        pass
    return info


def bench_candidate(cases, x, r, w):
    cid = f"r{r}w{w}"
    c = {"id": cid, "rows_per_program": r, "num_warps": w, "correct": False, "latency_ms": None, "reason": ""}
    try:
        for name, xc, ref in cases:
            yc = torch.empty_like(xc)
            launch(xc, yc, r, w)
            torch.cuda.synchronize()
            if not torch.allclose(yc, ref, rtol=RTOL, atol=ATOL):
                err = (yc - ref).abs().nan_to_num(float("inf")).max().item()
                c["reason"] = f"mismatch on case {name}: max_abs_err={err:.3e}"
                return c
        y = torch.empty_like(x)
        c["latency_ms"] = time_ms(lambda: launch(x, y, r, w))
        c["correct"], c["reason"] = True, "ok"
    except Exception as e:  # keep backend/compile errors per candidate
        c["reason"] = f"{type(e).__name__}: {str(e).strip().splitlines()[0][:300] if str(e).strip() else ''}"
        c["latency_ms"] = None
    return c


def validate(res):
    assert set(res) == {"hardware", "shapes"}, "root keys must be exactly hardware, shapes"
    assert isinstance(res["hardware"], dict) and res["hardware"].get("gpu_name")
    ids = None
    for name, s in res["shapes"].items():
        assert name == f"{s['rows']}x{s['cols']}", name
        assert isinstance(s["torch_ms"], float) and s["torch_ms"] > 0
        cand_ids = [c["id"] for c in s["candidates"]]
        assert len(cand_ids) == len(set(cand_ids)), "duplicate candidate ids"
        assert ids is None or cand_ids == ids, "candidate space must match across shapes"
        ids = cand_ids
        for c in s["candidates"]:
            assert set(c) == {"id", "rows_per_program", "num_warps", "correct", "latency_ms", "reason"}
            assert c["id"] == f"r{c['rows_per_program']}w{c['num_warps']}"
            assert isinstance(c["correct"], bool) and isinstance(c["reason"], str)
            assert (c["latency_ms"] is None) != c["correct"]
            assert c["latency_ms"] is None or (isinstance(c["latency_ms"], float) and c["latency_ms"] > 0)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", default=DEFAULT_OUT)
    args, _ = ap.parse_known_args(sys.argv[1:] if argv is None else argv)  # tolerate IPython kernel args
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    if torch.cuda.get_device_capability(0) < (8, 0):
        raise RuntimeError("This benchmark requires NVIDIA compute capability 8.0 or newer")
    torch.manual_seed(0)
    res = {"hardware": hardware_info(), "shapes": {}}
    rng = random.Random(42)
    for rows, cols in SHAPES:
        name = f"{rows}x{cols}"
        cases = [(label, x, torch.softmax(x.double(), dim=-1).float())
                 for label, x in make_cases(rows, cols)]
        x = cases[0][1]
        output = torch.empty_like(x)
        torch_ms = time_ms(lambda: torch.ops.aten._softmax.out(x, -1, False, out=output))
        order = [(r, w) for r in ROWS_PER_PROGRAM for w in NUM_WARPS]
        rng.shuffle(order)
        cands = sorted((bench_candidate(cases, x, r, w) for r, w in order),
                       key=lambda item: (item["rows_per_program"], item["num_warps"]))
        res["shapes"][name] = {"rows": rows, "cols": cols,
                               "torch_ms": float(torch_ms), "candidates": cands}
        ok = [c for c in cands if c["correct"]]
        best = min(ok, key=lambda c: c["latency_ms"]) if ok else None
        print(f"{name}: torch={res['shapes'][name]['torch_ms']:.4f}ms valid={len(ok)}/{len(cands)} "
              + (f"best={best['id']} {best['latency_ms']:.4f}ms" if best else "best=NONE"), flush=True)
    validate(res)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(res, f, indent=2)
    print(f"wrote {args.output}", flush=True)
    print("MEASUREMENTS_JSON=" + json.dumps(res, allow_nan=False), flush=True)
    bad = [n for n, s in res["shapes"].items() if not any(c["correct"] for c in s["candidates"])]
    if bad:
        raise RuntimeError(f"no usable candidate on shape(s): {bad} (JSON still written for inspection)")
    return res


if __name__ == "__main__":
    main()
