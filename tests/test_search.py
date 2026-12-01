import json
import unittest

from search import evaluate, make_prompt, parse_choices, random_match_probability, run_arm, summary


def candidate(name, latency):
    return {"id": name, "rows_per_program": 1, "num_warps": 4,
            "correct": latency is not None, "latency_ms": latency}


SHAPES = {"3x5": {"rows": 3, "cols": 5, "torch_ms": 5.0,
                  "candidates": [candidate("a", 1.25), candidate("b", None), candidate("c", 9.75)]}}


class SearchTests(unittest.TestCase):
    def test_prompt_hides_unseen_results_and_feedback_from_control(self):
        history = {"3x5": [{"id": "a", "status": "correct", "latency_ms": 1.25}]}
        feedback = make_prompt(SHAPES, history, "feedback")
        control = make_prompt(SHAPES, history, "no_feedback")
        self.assertIn("1.25", feedback)
        self.assertNotIn("1.25", control)
        self.assertNotIn("9.75", feedback)
        self.assertNotIn("9.75", control)
        self.assertIn('"previous_attempts":["a"]', control)

    def test_invalid_and_duplicate_attempts_consume_budget(self):
        replies = iter(["a", "a", "invented"])

        def fake(prompt, model, workdir):
            return {"3x5": next(replies)}, {}

        run = run_arm(SHAPES, "feedback", 3, 42, "stub", proposer=fake)
        statuses = [row["status"] for row in run["histories"]["3x5"]]
        self.assertEqual(statuses, ["correct", "duplicate", "invalid_id"])
        row = summary(SHAPES, {"feedback": run})[0]
        self.assertEqual(row["best_vs_grid_ratio"], 1)
        self.assertEqual(row["speedup_vs_pytorch"], 4)

    def test_random_is_reproducible_unique_and_ignores_model(self):
        one = run_arm(SHAPES, "random", 3, 42, "stub")
        two = run_arm(SHAPES, "random", 3, 42, "stub")
        self.assertEqual(one, two)
        self.assertEqual(len({row["id"] for row in one["histories"]["3x5"]}), 3)
        self.assertEqual(one["model_calls"], [])

    def test_random_reference_uses_full_grid_and_valid_matches(self):
        grid = SHAPES["3x5"]["candidates"]
        self.assertAlmostEqual(random_match_probability(grid, 2, 1.25), 2 / 3)
        self.assertEqual(random_match_probability(grid, 2, 9.75), 1)
        self.assertIsNone(random_match_probability(grid, 2, None))

    def test_json_validation(self):
        self.assertEqual(parse_choices("bad"), {})
        self.assertEqual(parse_choices('[1, 2]'), {})
        self.assertEqual(parse_choices(json.dumps({"3x5": "a"})), {"3x5": "a"})
        self.assertEqual(evaluate({"id": "a"}, {}, set())["status"], "invalid_id")


if __name__ == "__main__":
    unittest.main()
