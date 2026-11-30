import unittest

from evidence_tasks import dataset
from retail_env import World
from score_full_reply import citations, score


class FullReplyTests(unittest.TestCase):
    def setUp(self):
        task = next(c for c in dataset("dev") if c.expected == "apply" and c.intent == "return")
        world = World(task)
        while not world.end:
            world.step(*world.expert())
        self.row = {**world.record(), "finished": True}
        self.receipt = next(i for i, (tool, _, _) in enumerate(world.history, 1) if tool == "apply")

    def test_receipt_and_complete_reply(self):
        r = {**self.row, "reply": f"已为您提交退货申请【{self.receipt}】。"}
        self.assertTrue(score(r, "refund")["strict"])
        self.assertFalse(score({**r, "finished": False}, "refund")["strict"])

    def test_nonexistent_or_missing_evidence(self):
        for text in (
            "已提交退货申请。",
            "已提交退货申请[99]。",
            f"已提交退货申请[{self.receipt},99]。",
        ):
            self.assertFalse(score({**self.row, "reply": text}, "refund")["strict"])

    def test_citation_normalization(self):
        self.assertEqual(citations("订单12345：[１，２]、第3行、【4】。"), [1, 2, 3, 4])
