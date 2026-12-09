import unittest

from rcs.invention import Assembly, Part
from rcs.modular_invention import NEEDS, Module, simulate


class TestModularInvention(unittest.TestCase):
    def test_modules_are_extracted_and_reused_under_changing_needs(self):
        result = simulate(generations=75, population=140, seed=11)
        self.assertGreater(result["module_count"], 0)
        self.assertGreater(result["module_reuses"], 0)
        needs_seen = {row["need"] for row in result["history"]}
        self.assertGreaterEqual(len(needs_seen), 3)
        self.assertTrue(needs_seen.issubset({need.name for need in NEEDS}))


if __name__ == "__main__":
    unittest.main()


class TestModuleCredit(unittest.TestCase):
    def _module(self):
        assembly = Assembly(
            (Part("wood", "beam"), Part("stone", "block")),
            ((0, "supports", 1),),
        )
        return Module(assembly, utility=0.4, origin_need="construction")

    def test_credit_is_contextual_with_discounted_transfer(self):
        module = self._module()
        for _ in range(20):
            module.record_outcome("construction", 0.05)
        # Proven in its own context, only weakly transferred elsewhere.
        self.assertGreater(module.credit("construction"),
                           module.credit("drought"))
        self.assertGreater(module.credit("drought"),
                           self._module().credit("drought"))
        self.assertEqual(module.trials, 20)
        self.assertEqual(module.successes, 20)

    def test_failed_module_loses_credit(self):
        module = self._module()
        before = module.credit("drought")
        for _ in range(30):
            module.record_outcome("drought", -0.10)
        self.assertLess(module.credit("drought"), before)

    def test_credit_policy_records_trials_and_legacy_does_not(self):
        credit = simulate(generations=30, population=80, seed=3,
                          module_policy="credit")
        legacy = simulate(generations=30, population=80, seed=3,
                          module_policy="legacy")
        self.assertGreater(credit["module_credit"]["trials"], 0)
        self.assertEqual(legacy["module_credit"]["trials"], 0)

    def test_unknown_policy_is_rejected(self):
        with self.assertRaises(ValueError):
            simulate(generations=1, population=10, module_policy="magic")
