import unittest

from rcs.invention_metrics import analyze_run


def synthetic_run():
    series = []
    archive = 0.0
    for generation in range(1, 101):
        archive += generation / 1000.0  # improvement itself accelerates
        series.append({
            "generation": generation,
            "need": "test",
            "best_need_score": 0.0,
            "archive_total": archive,
            "modules": generation,
            "new_modules": 1,
            "inventions": 0,
        })
    events = [
        {"generation": g, "capability": "x", "delta": 0.02,
         "need": "test", "modules": g}
        for g in (10, 35, 40, 60, 65, 70, 80, 85, 90, 95)
    ]
    return {
        "series": series,
        "invention_events": events,
        "child_outcomes": {
            "module": {"total": 100, "success": 30},
            "recombine": {"total": 100, "success": 20},
            "mutation": {"total": 100, "success": 10},
        },
    }


class TestInventionMetrics(unittest.TestCase):
    def test_three_claims_are_measured_separately(self):
        result = analyze_run(synthetic_run())
        self.assertTrue(result["speed_rising"])
        self.assertTrue(result["facilitation_positive"])
        self.assertTrue(result["accelerating"])


if __name__ == "__main__":
    unittest.main()
