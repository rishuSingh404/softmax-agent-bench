"""Execute real Triton kernel code in the CPU interpreter without timing it."""

import os
import sys
from pathlib import Path

os.environ["TRITON_INTERPRET"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from bench_gpu import ATOL, NUM_WARPS, ROWS_PER_PROGRAM, RTOL, launch


def main():
    generator = torch.Generator().manual_seed(42)
    count = 0
    for rows, cols in ((13, 257), (15, 513), (17, 1000)):
        values = torch.randn(rows, cols, generator=generator)
        for data in (values, 50 * values + 10000, 50 * values - 3000):
            reference = torch.softmax(data.double(), dim=-1).float()
            for r in ROWS_PER_PROGRAM:
                for w in NUM_WARPS:
                    output = torch.full_like(data, float("nan"))
                    launch(data, output, r, w)
                    torch.testing.assert_close(output, reference, rtol=RTOL, atol=ATOL)
                    count += 1
    print(f"{count} Triton CPU interpreter correctness cases passed. No latency was measured.")


if __name__ == "__main__":
    main()
