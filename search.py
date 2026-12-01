"""Compare three search policies using a fixed bank of measured GPU candidates."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import random
import subprocess
import tempfile
import time
from pathlib import Path

from measurements import validate_bank

DEFAULT_MODEL = "claude-sonnet-5-5"

ARMS = ("feedback", "no_feedback", "random")


def visible_history(history, arm):
    if arm == "feedback":
        return [{key: row[key] for key in ("id", "status", "latency_ms")} for row in history]
    return [row["id"] for row in history]


def make_prompt(shapes, histories, arm):
    tasks = {}
    for name, shape in shapes.items():
        tasks[name] = {
            "matrix": [shape["rows"], shape["cols"]],
            "configurations": [
                {key: row[key] for key in ("id", "rows_per_program", "num_warps")}
                for row in shape["candidates"]
            ],
            "previous_attempts": visible_history(histories[name], arm),
        }
    return (
        "Choose one previously untried Triton fused-softmax configuration per matrix. "
        "r1 assigns one row per program and larger r values batch rows per program. "
        "Optimize correctness and GPU latency. Answer with only a JSON object "
        "mapping exactly each matrix key to its chosen configuration ID. No code or prose.\n"
        + json.dumps(tasks, separators=(",", ":"))
    )


def parse_choices(answer):
    answer = answer.strip()
    if answer.startswith("```") and answer.endswith("```"):
        _, _, body = answer.partition("\n")
        answer = body[:-3].strip()
    try:
        parsed = json.loads(answer)
    except (ValueError, TypeError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def propose(prompt, model, workdir):
    command = [
        "claude", "-p", "--model", model, "--tools", "",
        "--strict-mcp-config", "--no-session-persistence", "--max-turns", "1",
        "--output-format", "json",
    ]
    started = time.monotonic()
    response = subprocess.run(command, input=prompt, text=True, capture_output=True,
                              timeout=75, cwd=workdir, check=False)
    if response.returncode:
        raise RuntimeError(f"Claude CLI failed with status {response.returncode}.")
    envelope = json.loads(response.stdout)
    if envelope.get("is_error"):
        raise RuntimeError("Claude CLI returned a model error.")
    answer = envelope.get("result") or ""
    usage = envelope.get("usage") or {}
    models = list((envelope.get("modelUsage") or {}).keys())
    return parse_choices(answer), {
        "seconds": round(time.monotonic() - started, 3),
        "models": models, "usage": usage, "answer": answer,
    }


def evaluate(choice, candidates, attempted):
    candidate_id = choice if isinstance(choice, str) and len(choice) <= 60 else None
    if candidate_id not in candidates:
        return {"id": candidate_id, "status": "invalid_id", "latency_ms": None}
    if candidate_id in attempted:
        return {"id": candidate_id, "status": "duplicate", "latency_ms": None}
    row = candidates[candidate_id]
    return {
        "id": candidate_id,
        "status": "correct" if row["correct"] else "incorrect",
        "latency_ms": row["latency_ms"] if row["correct"] else None,
    }


def run_arm(shapes, arm, budget, seed, model, proposer=propose, on_round=None):
    histories = {name: [] for name in shapes}
    candidates = {name: {row["id"]: row for row in shape["candidates"]}
                  for name, shape in shapes.items()}
    rng = random.Random(seed)
    model_calls = []
    with tempfile.TemporaryDirectory(prefix="softmax-policy-") as workdir:
        for number in range(1, budget + 1):
            if arm == "random":
                choices = {name: rng.choice([cid for cid in candidates[name]
                                            if cid not in {r["id"] for r in histories[name]}])
                           for name in shapes}
            else:
                prompt = make_prompt(shapes, histories, arm)
                started = time.monotonic()
                try:
                    choices, metadata = proposer(prompt, model, workdir)
                except (RuntimeError, OSError, ValueError, subprocess.TimeoutExpired) as exc:
                    choices, metadata = {}, {"error": type(exc).__name__,
                                             "seconds": round(time.monotonic() - started, 3)}
                model_calls.append({"round": number, **metadata})
            for name in shapes:
                seen = {row["id"] for row in histories[name]}
                histories[name].append({"round": number,
                                        **evaluate(choices.get(name), candidates[name], seen)})
            if on_round is not None:
                on_round({"histories": histories, "model_calls": model_calls})
    return {"histories": histories, "model_calls": model_calls}



def random_match_probability(candidates, budget, latency):
    """Probability that uniform search without replacement matches this valid latency."""
    if latency is None:
        return None
    total = len(candidates)
    matching = sum(row["correct"] and row["latency_ms"] <= latency for row in candidates)
    return 1 - math.comb(total - matching, budget) / math.comb(total, budget)


def summary(shapes, runs):
    rows = []
    for arm, run in runs.items():
        for name, history in run["histories"].items():
            shape = shapes[name]
            valid = [row for row in history if row["status"] == "correct"]
            best = min(valid, key=lambda row: row["latency_ms"]) if valid else None
            optimum = min(row["latency_ms"] for row in shape["candidates"] if row["correct"])
            latency = best["latency_ms"] if best else None
            rows.append({
                "arm": arm, "shape": name, "attempts": len(history), "valid": len(valid),
                "best_id": best["id"] if best else None, "best_ms": latency,
                "pytorch_ms": shape["torch_ms"], "measured_grid_best_ms": optimum,
                "speedup_vs_pytorch": shape["torch_ms"] / latency if latency else None,
                "best_vs_grid_ratio": latency / optimum if latency else None,
                "random_probability_to_match": random_match_probability(
                    shape["candidates"], len(history), latency),
            })
    return rows


def write_json(path, result):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurements", type=Path)
    parser.add_argument("--out", type=Path, default=Path("results/search.json"))
    parser.add_argument("--budget", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    args = parser.parse_args()
    try:
        bank = validate_bank(json.loads(args.measurements.read_text(encoding="utf-8")))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    shapes = bank["shapes"]
    if not shapes or not 1 <= args.budget <= min(len(shape["candidates"]) for shape in shapes.values()):
        parser.error("budget must be positive and no larger than any candidate grid")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(ARMS)) as executor:
        futures = {}
        for arm in ARMS:
            checkpoint = args.out.with_name(f"{args.out.stem}-{arm}.json")

            def record(progress, path=checkpoint, name=arm):
                write_json(path, progress)
                done = len(next(iter(progress["histories"].values())))
                print(f"{name}: {done}/{args.budget}", flush=True)

            futures[arm] = executor.submit(run_arm, shapes, arm, args.budget, args.seed,
                                           args.model, on_round=record)
        runs = {arm: future.result() for arm, future in futures.items()}
    expected_calls = args.budget * 2
    model_calls = runs["feedback"]["model_calls"] + runs["no_feedback"]["model_calls"]
    failed_calls = sum("error" in call for call in model_calls)
    models = sorted({model for call in model_calls for model in call.get("models", [])})
    complete = len(model_calls) == expected_calls and failed_calls == 0 and len(models) == 1
    report = {"hardware": bank["hardware"], "model": args.model,
              "reported_models": models, "complete": complete, "failed_model_calls": failed_calls,
              "budget_per_shape": args.budget, "random_seed": args.seed,
              "summary": summary(shapes, runs), "runs": runs}
    write_json(args.out, report)
    print(f"Saved {args.out}")
    if not complete:
        parser.exit(1, "Policy run incomplete or reported model versions differ. See recorded traces.\n")


if __name__ == "__main__":
    main()
