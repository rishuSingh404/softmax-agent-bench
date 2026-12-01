# Does timing feedback help an LLM tune Triton softmax?

A pilot on GPU kernel optimization for three FP32 matrix shapes. The project asks whether a tool-using LLM finds lower-latency, correct Triton configurations when it sees execution feedback. It compares that policy with the same LLM without feedback and seeded random search.

## Verification status

Both Colab L4 and A100 allocation requests returned HTTP 503 before a GPU was assigned. GPU latency, speedup and the feedback-policy comparison are pending. All 16 configurations passed 144 correctness checks in Triton’s CPU interpreter, covering three masked widths and three input distributions. The interpreter validates the arithmetic and masks and provides no GPU performance evidence. Eight harness tests pass, including feedback isolation and checks for invalid measurement files. The Claude adapter returned a structured response in a live smoke check.

**Résumé wording supported now**

> Implemented two Triton fused-softmax kernels and a correctness-gated evaluation harness for feedback-guided LLM search, no-feedback search, and random search. Verified 144 kernel cases against a PyTorch reference in Triton’s CPU interpreter.

## Design

- The GPU harness compiles two implementations of numerically stable fused softmax. One Triton program computes a single row or batches several rows, depending on the candidate. The launch grid spans 1, 2, 4 and 8 rows per program and 1, 2, 4 and 8 warps.
- Each candidate must match an FP64 PyTorch reference rounded to FP32 over four cases, including large offsets and partial row blocks. All three matrix widths require masked column tails. PyTorch and Triton use preallocated output buffers for latency comparisons.
- A Colab GPU run measures the complete grid once. Candidates are timed with CUDA events around warmed 20-launch CUDA graphs in a seeded order. A local evaluator replays the resulting table. The feedback policy sees correctness and timing only for attempts it made. The no-feedback policy can see its own previously attempted IDs. Random search samples the same grid without replacement. A malformed or duplicate choice consumes a trial.
- Each policy gets eight attempts per shape. Both model conditions use the same Claude selector with the same one-turn limit and identical output format. A model call proposes one choice for each shape, so choices may share feedback across shapes in the feedback arm. Actual token counts and model time are logged. GPU timing is independent of model waiting time.

## Reproduce

```sh
python3 -m unittest discover -s tests -v
mkdir -p results
colab run --gpu L4 -s amd-softmax-l4-pilot --timeout 180 bench_gpu.py > results/gpu-run.stdout.log
python3 measurements.py results/gpu-run.stdout.log
python3 search.py results/measurements.json --budget 8 --seed 42
```

Alternatively, [open the GPU notebook in Colab](https://colab.research.google.com/github/rishuSingh404/softmax-agent-bench/blob/main/notebooks/softmax_measurements.ipynb) on an L4 or A100 and run it. Save the downloaded file as `results/measurements.json` and invoke the same policy command.

To reproduce the local Triton interpreter checks, install CPU PyTorch, Triton, and NumPy, then run `OMP_NUM_THREADS=1 python tests/check_triton_cpu.py`. This check does not measure latency.

Authenticate the official Colab CLI and Claude CLI before their corresponding commands. The local test suite uses the Python standard library and simulated responses. It needs neither a model account nor a GPU. The Colab command uses an ephemeral session that releases the runtime on completion.

## What the experiment measures

The main endpoint is best correct kernel latency after a fixed number of proposals. PyTorch softmax and the fastest verified configuration in the full measured grid provide reference points. The report also gives the exact probability that uniform random search would match each observed latency for the same budget. Replay tests candidate selection on a fixed measurement table and cannot establish the end-to-end latency of a live optimizer. The timing protocol reuses buffers and measures warm-cache behavior. This is a small, single-operator CUDA pilot. Results apply to the measured GPU and do not establish ROCm performance.

Kernel-family reference: [Triton fused softmax](https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html). Evaluation context: [KernelBench](https://proceedings.mlr.press/v267/ouyang25a.html).
