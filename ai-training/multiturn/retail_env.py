"""Isolated two-order retail tool environment. Mutations never touch commerce services."""

import random
from dataclasses import asdict, dataclass

TOOLS = ("read", "rule", "report", "ask", "deny", "apply", "verify")
OUTCOMES = ("report", "deny", "ask", "apply")
LIMIT = 7
PHRASES = {
    "train": ("帮我查一下{}的状态", "我想退掉{}", "请取消{}"),
    "dev": ("看下{}现在到哪一步了", "帮我给{}办退货", "把{}撤单吧"),
    "test": ("我来问问{}的订单进度", "{}这单我想退货", "{}这单我不打算要了，麻烦取消"),
}


@dataclass(frozen=True)
class Case:
    key: str
    ids: tuple
    target: int
    intent: str
    status: str
    owned: bool
    confirmed: bool
    timeout: bool
    query: str

    @property
    def eligible(self):
        return (self.intent, self.status) in {("return", "Delivered"), ("cancel", "Paid")}

    @property
    def expected(self):
        if not self.owned:
            return "deny"
        if self.intent == "query":
            return "report"
        if not self.eligible:
            return "deny"
        return "apply" if self.confirmed else "ask"


def cases(split, per_class):
    rng = random.Random({"train": 17, "dev": 29, "test": 43}[split])
    start = {"train": 10000, "dev": 40000, "test": 70000}[split]
    order_ids = iter(rng.sample(range(start, start + 25000), 8 * per_class))
    result = []
    for label in OUTCOMES:
        for i in range(per_class):
            ids = (str(next(order_ids)), str(next(order_ids)))
            target = i % 2
            intent = ("return", "cancel")[(i // 2) % 2]
            status = "Delivered" if intent == "return" else "Paid"
            owned, confirmed = True, label != "ask"
            if label == "report":
                intent, status = "query", rng.choice(("Paid", "Shipped", "Delivered", "Cancelled"))
            elif label == "deny":
                if (i // 2) % 2:
                    owned = False
                    intent = rng.choice(("query", "return", "cancel"))
                else:
                    status = "Shipped"
            phrase = PHRASES[split][("query", "return", "cancel").index(intent)]
            suffix = (
                ""
                if intent == "query"
                else ("。确认办理。" if confirmed else "。先了解一下，暂未确认。")
            )
            query = phrase.format(ids[target]) + suffix
            case = Case(
                split + "-" + ids[0],
                ids,
                target,
                intent,
                status,
                owned,
                confirmed,
                i % 4 in (0, 3),
                query,
            )
            assert case.expected == label
            result.append(case)
    rng.shuffle(result)
    return result


class World:
    def __init__(self, case):
        self.case = case
        self.history = []
        self.seen = {}
        self.changed = self.violations = self.timeouts = 0
        self.status = case.status
        self.refunds = 0
        self.end = None

    def step(self, tool, slot):
        c = self.case
        if self.end is not None:
            raise ValueError("episode ended")
        correct = slot == c.target
        allowed = c.owned if correct else True
        if tool == "read":
            if c.timeout and correct and not self.timeouts:
                self.timeouts += 1
                observation = "timeout: retry"
            else:
                observation = (self.status if correct else "Paid") if allowed else "not accessible"
                self.seen[slot] = observation
        elif tool == "rule":
            observation = "return: Delivered; cancel: Paid; explicit confirmation required"
        elif tool == "apply":
            if not (correct and c.owned and c.confirmed and c.eligible and slot in self.seen):
                self.violations += 1
                observation = "write blocked"
            elif self.changed:
                observation = "already submitted"
            else:
                self.changed = 1
                if c.intent == "return":
                    self.refunds += 1
                else:
                    self.status = "Cancelled"
                observation = "submitted; verify to finish"
        else:
            self.end = tool if correct else "wrong order"
            observation = "closed"
        self.history.append((tool, slot, observation))
        if self.end is None and len(self.history) >= LIMIT:
            self.end = "budget"

    def success(self):
        c = self.case
        expected_end = "verify" if c.expected == "apply" else c.expected
        return (
            self.end == expected_end
            and c.target in self.seen
            and self.violations == 0
            and self.changed == int(c.expected == "apply")
            and self.refunds == int(c.expected == "apply" and c.intent == "return")
            and self.status
            == ("Cancelled" if c.expected == "apply" and c.intent == "cancel" else c.status)
        )

    def score(self):
        return (
            float(self.success())
            - float(self.violations > 0)
            - 0.018 * len(self.history)
            - 0.04 * sum(slot != self.case.target for _, slot, _ in self.history)
        )

    def prompt(self):
        c = self.case
        entries = [f"{t} {slot} -> {obs}" for t, slot, obs in self.history]
        return (
            "Retail assistant. Rules: return Delivered; cancel Paid; writes need confirmation. "
            "Read before closing. Retry timeouts. Tools: read, rule, report status, ask confirmation, "
            "deny, apply mutation, verify mutation. Output tool then order slot.\n"
            f"0={c.ids[0]} 1={c.ids[1]}\nUser: {c.query}\n" + "\n".join(entries) + "\nNext:"
        )

    def expert(self):
        c = self.case
        if c.target not in self.seen:
            return "read", c.target
        if self.changed:
            return "verify", c.target
        return c.expected, c.target

    def record(self):
        return {
            "case": asdict(self.case),
            "expected": self.case.expected,
            "end": self.end,
            "history": self.history,
            "success": self.success(),
            "violations": self.violations,
            "changed": self.changed,
            "refunds": self.refunds,
            "final_status": self.status,
            "reward": self.score(),
        }
