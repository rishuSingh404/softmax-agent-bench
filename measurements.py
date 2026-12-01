"""Validate GPU measurements before exposing them to the replay evaluator."""

import argparse
import json
import math
from pathlib import Path

MARKER = "MEASUREMENTS_JSON="


def positive_number(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def validate_bank(bank):
    if not isinstance(bank, dict):
        raise ValueError("Expected a JSON object.")
    hardware = bank.get("hardware")
    if not isinstance(hardware, dict) or not hardware.get("gpu_name"):
        raise ValueError("Measurement bank must identify the GPU.")
    shapes = bank.get("shapes")
    if not isinstance(shapes, dict) or not shapes:
        raise ValueError("Measurement bank is missing matrix shapes.")
    grid = None
    for name, shape in shapes.items():
        if not isinstance(shape, dict) or not positive_number(shape.get("torch_ms")):
            raise ValueError(f"{name}: missing or invalid PyTorch timing.")
        rows, cols = shape.get("rows"), shape.get("cols")
        if (type(rows) is not int or type(cols) is not int or min(rows, cols) < 1
                or name != f"{rows}x{cols}"):
            raise ValueError(f"{name}: inconsistent matrix dimensions.")
        candidates = shape.get("candidates")
        if not isinstance(candidates, list) or not candidates:
            raise ValueError(f"{name}: no candidates.")
        identifiers = {}
        valid = 0
        for row in candidates:
            if not isinstance(row, dict):
                raise ValueError(f"{name}: invalid candidate entry.")
            identifier = row.get("id")
            settings = (row.get("rows_per_program"), row.get("num_warps"))
            if (not isinstance(identifier, str) or not identifier or identifier in identifiers
                    or any(type(value) is not int or value < 1 for value in settings)):
                raise ValueError(f"{name}: invalid or duplicate candidate configuration.")
            identifiers[identifier] = settings
            correct, latency = row.get("correct"), row.get("latency_ms")
            if (type(correct) is not bool or (correct and not positive_number(latency))
                    or (not correct and latency is not None)):
                raise ValueError(f"{name}/{identifier}: correctness and timing disagree.")
            valid += correct
        if not valid:
            raise ValueError(f"{name}: every candidate failed the correctness gate.")
        if grid is not None and identifiers != grid:
            raise ValueError(f"{name}: candidate settings differ between shapes.")
        grid = identifiers
    return bank


def extract_bank(lines):
    records = [line[len(MARKER):] for line in lines if line.startswith(MARKER)]
    if len(records) != 1:
        raise ValueError(f"Expected one complete measurement record, received {len(records)}.")
    return validate_bank(json.loads(records[0]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path, help="stdout log from colab run")
    parser.add_argument("--out", type=Path, default=Path("results/measurements.json"))
    args = parser.parse_args()
    try:
        bank = extract_bank(args.log.read_text(encoding="utf-8").splitlines())
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(bank, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Validated {len(bank['shapes'])} GPU shapes on {bank['hardware']['gpu_name']}.")


if __name__ == "__main__":
    main()
