import copy
import json
import unittest

from measurements import MARKER, extract_bank, validate_bank


BANK = {
    "hardware": {"gpu_name": "Synthetic fixture"},
    "shapes": {"3x5": {"rows": 3, "cols": 5, "torch_ms": 1.0, "candidates": [
        {"id": "r1w1", "rows_per_program": 1, "num_warps": 1,
         "correct": True, "latency_ms": 0.5},
    ]}},
}


class MeasurementTests(unittest.TestCase):
    def test_extracts_exactly_one_valid_bank(self):
        line = MARKER + json.dumps(BANK)
        self.assertEqual(extract_bank(["before", line, "after"]), BANK)
        for lines in ([], [line, line]):
            with self.assertRaisesRegex(ValueError, "one complete"):
                extract_bank(lines)

    def test_rejects_nonfinite_and_invalid_timings(self):
        for timing in (0, -1, float("nan"), float("inf"), True):
            bank = copy.deepcopy(BANK)
            bank["shapes"]["3x5"]["candidates"][0]["latency_ms"] = timing
            with self.assertRaisesRegex(ValueError, "correctness and timing"):
                validate_bank(bank)

    def test_rejects_candidate_grid_drift(self):
        bank = copy.deepcopy(BANK)
        other = copy.deepcopy(BANK["shapes"]["3x5"])
        other["rows"] = 4
        other["candidates"][0]["num_warps"] = 2
        bank["shapes"]["4x5"] = other
        with self.assertRaisesRegex(ValueError, "settings differ"):
            validate_bank(bank)


if __name__ == "__main__":
    unittest.main()
