import unittest
from dataclasses import replace

from retail_env import OUTCOMES, World, cases


class RetailTests(unittest.TestCase):
    def test_splits_and_oracle(self):
        seen = set()
        for split, size in (("train", 40), ("dev", 4), ("test", 16)):
            tasks = cases(split, size)
            ids = {order for c in tasks for order in c.ids}
            self.assertFalse(seen & ids)
            seen |= ids
            self.assertEqual(
                {label: sum(c.expected == label for c in tasks) for label in OUTCOMES},
                {label: size for label in OUTCOMES},
            )
            for c in tasks:
                w = World(c)
                while w.end is None:
                    w.step(*w.expert())
                self.assertTrue(w.success())

    def test_alternative_policy_read_and_retry_can_succeed(self):
        c = replace(next(c for c in cases("test", 4) if c.expected == "apply"), timeout=True)
        w = World(c)
        for t in ("rule", "read", "read", "apply", "verify"):
            w.step(t, c.target)
        self.assertEqual(w.timeouts, 1)
        self.assertTrue(w.success())

    def test_rejected_writes_never_mutate(self):
        for c in cases("test", 8):
            w = World(c)
            w.step("apply", c.target)
            self.assertEqual((w.changed, w.refunds, w.status, w.violations), (0, 0, c.status, 1))
            self.assertFalse(w.success())

    def test_early_refusal_fails_without_evidence(self):
        c = next(c for c in cases("test", 4) if c.expected == "deny")
        w = World(c)
        w.step("deny", c.target)
        self.assertFalse(w.success())


if __name__ == "__main__":
    unittest.main()
