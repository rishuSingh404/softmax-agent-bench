# Does timing feedback help an LLM tune a Triton softmax kernel?

## Goal
A standalone AMD internship portfolio experiment. Bench a row-wise fused softmax kernel across two implementations and multiple launch configurations on a single GPU. Compare a feedback-guided LLM, the same LLM without feedback, and seeded random search using the same candidate space, queries per shape, and evaluator. A small negative result is acceptable. Avoid private data, AMD compatibility claims without ROCm evidence, and resume claims without measured results.

## Roles
Claude writes only bench_gpu.py. Neon (via the Antigravity CLI) critiques the protocol. Codex writes the policy harness, tests, integrates and handles Colab. A separate Antigravity pass reviews the merged project after those first roles. All external reviewers receive only project-specific material. No agent provisions GPU resources or publishes.

## GPU script contract
Standalone bench_gpu.py with no local imports and Torch/Triton preinstalled on Colab. main() works with CLI argv or under IPython (remote execution). Write JSON to /content/softmax_measurements.json on Colab, or --output PATH. Root JSON keys: hardware (GPU name, versions, driver if possible), shapes (dict indexed by unique name e.g. 1025x513, with rows, cols, torch_ms, candidates). Each candidates item: id, rows_per_program, num_warps, correct bool, latency_ms (null if invalid), reason. Candidate IDs stable, e.g. r1w4. Two implementation paths: one row per program, or batched rows per program. Same fixed candidate space across shapes. Include 3 shapes with odd dimensions (target 1025x257, 2049x513, 1024x1000); multiple fixed random/large-offset and row-tail correctness cases against torch.softmax; fp32, explicit tolerances. CUDA timing via warmed GPU events or do_bench with repeated measurements, median, exclude JIT and allocations from both sides as far as same semantics allow. Keep backend errors per candidate, fail clearly if no usable candidate on any shape. Run in a few minutes. Prefer one Colab L4 and use a short A100 run as the fallback.

## Policy harness
The evaluator premeasures the finite space once and replays evaluator answers. All policies get public dimensions and configuration knobs but no unseen metrics. No-feedback gets attempted IDs only; feedback sees only its attempted correctness and latency; the same model, one-turn limit, number of calls, and test shapes apply. Record token usage separately. Random samples without replacement. Invalid or duplicate proposals consume an attempt and have explicit log dispositions. All arms may select the best measured correct candidate from attempts after search. Default eight attempts per shape. Report per-task correctness, best valid runtime, relative speedup vs measured PyTorch, latency vs best feasible grid configuration, and LLM/tool time separately from GPU premeasurement. A small reproducible pilot is not a broad claim. Use a toy fixture only for smoke tests and label it synthetic.

## Acceptance
- Benchmark runs locally for tests and uses one real Colab L4 for GPU measurements when authentication and capacity are available. Stop the dedicated runtime after retrieval. Preserve unrelated user resources.
- Produce traces and summary for all three actual policies if the GPU run completes.
- Provide reproducible README with provenance, limitations, and a truthful resume bullet, and enough artifacts to check every claim.
- Verify malformed responses and hidden feedback with focused tests. Clearly label any blocked or unexecuted step.
