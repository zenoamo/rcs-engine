"""AG News experiment plumbing, tested on synthetic rows (no network)."""

import unittest

from experiments.ag_news_experiment import (
    ExperimentConfig,
    adapt,
    deduplicate,
    run_experiment,
)


def rows():
    train = [
        adapt(f"train:{i}", text, label)
        for i, (text, label) in enumerate(
            [
                ("football team wins match goal", 1),
                ("goal match team football wins", 1),
                ("stocks market shares rise bank", 2),
                ("bank shares market stocks fall", 2),
            ]
            * 5
        )
    ]
    validation = [adapt("validation:0", "football goal team", 1)]
    test = [
        adapt("test:0", "market bank shares", 2),
        adapt("test:1", "football team wins match goal", 1),  # overlap
    ]
    return train, validation, test, {"dataset_id": "synthetic"}


class TestAGNewsExperiment(unittest.TestCase):
    def test_adapter_preserves_raw_text(self):
        obs = adapt("x", "Hello, World!", None)
        self.assertEqual(obs.raw_text, "Hello, World!")
        self.assertEqual(obs.tokens, ("hello", "world"))
        self.assertIsNone(obs.label)

    def test_deduplicate_drops_test_overlap(self):
        train, validation, test, _ = rows()
        _, kept, report = deduplicate(train, validation, test)
        self.assertEqual(len(kept), 1)
        self.assertEqual(report["test_dropped_overlap"], 1)

    def test_run_experiment_on_synthetic_rows(self):
        results = run_experiment(ExperimentConfig(), rows=rows())
        self.assertEqual(results["sizes"]["test"], 1)
        self.assertIn("full_rcs", results["baselines_test_accuracy"])
        self.assertGreaterEqual(results["concept_discovery_count"], 0)


if __name__ == "__main__":
    unittest.main()
