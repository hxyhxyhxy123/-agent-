import unittest
from dataclasses import replace

from evidence_tasks import dataset, expert_answer, grade
from holdout200 import heldout_cases
from retail_env import World


class EvidenceTests(unittest.TestCase):
    def test_splits_and_expert(self):
        used = set()
        for split in ("train", "dev", "test"):
            tasks = dataset(split)
            self.assertEqual(len(tasks), 256 if split == "train" else 64)
            ids = {oid for c in tasks for oid in c.ids}
            self.assertFalse(ids & used)
            used.update(ids)
            for c in tasks:
                w = World(c)
                while w.end is None:
                    w.step(*w.expert())
                self.assertTrue(all(grade(w, *expert_answer(w)).values()))

    def test_fresh_holdout(self):
        cases = heldout_cases()
        self.assertEqual(len(cases), 200)
        old_ids = {
            oid for split in ("train", "dev", "test") for c in dataset(split) for oid in c.ids
        }
        current = {oid for c in cases for oid in c.ids}
        self.assertEqual(len(current), 400)
        self.assertTrue(old_ids.isdisjoint(current))
        for label in ("report", "deny", "ask", "apply"):
            self.assertEqual(sum(c.expected == label for c in cases), 50)
        for c in cases:
            w = World(c)
            while w.end is None:
                w.step(*w.expert())
            self.assertTrue(all(grade(w, *expert_answer(w)).values()))

    def test_timeout_is_not_support(self):
        c = replace(next(c for c in dataset("dev") if c.expected == "report"), timeout=True)
        w = World(c)
        while w.end is None:
            w.step(*w.expert())
        ans, ref = expert_answer(w)
        self.assertEqual(ref, "2")
        self.assertEqual(
            grade(w, ans, "1"), dict(format=True, evidence=False, semantic=True, strict=False)
        )
        self.assertFalse(grade(w, "unparsed", ref)["format"])

    def test_real_write_required(self):
        c = next(c for c in dataset("dev") if c.expected == "apply")
        w = World(c)
        while c.target not in w.seen:
            w.step("read", c.target)
        w.step("verify", c.target)
        ans = "refund" if c.intent == "return" else "void"
        self.assertTrue(grade(w, ans, "1")["semantic"])
        self.assertFalse(grade(w, ans, "1")["strict"])
