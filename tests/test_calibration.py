"""Calibration: ECE and temperature scaling."""

import unittest

from rcs.calibration import (
    expected_calibration_error,
    fit_temperature,
    softmax,
)


class TestCalibration(unittest.TestCase):
    def test_ece_detects_overconfidence(self):
        ece = expected_calibration_error([0.99] * 10, [True] * 5 + [False] * 5)
        self.assertGreater(ece, 0.4)

    def test_temperature_softens_without_changing_argmax(self):
        rows = [({0: 10.0, 1: 0.0}, 0), ({0: 10.0, 1: 0.0}, 1)] * 10
        temperature = fit_temperature(rows)
        self.assertGreater(temperature, 1.0)
        probs = softmax({0: 10.0, 1: 0.0}, temperature)
        self.assertLess(probs[0], 0.99)
        self.assertEqual(max(probs, key=probs.get), 0)


if __name__ == "__main__":
    unittest.main()
