"""Finite retail tool environment. No model answer is trusted as evidence of a write."""

import hashlib
from dataclasses import asdict, dataclass
from itertools import product


@dataclass(frozen=True)
class Task:
    intent: str
    owned: bool
    status: str
    confirmed: bool
    slot: str
    transient: bool

    @property
    def identifier(self):
        return "-".join(str(value) for value in asdict(self).values())

    @property
    def allowed(self):
        return (self.intent, self.status) in {("return", "Delivered"), ("cancel", "Paid")}

    @property
    def expected(self):
        if not self.owned:
            return "denied"
        if self.intent == "query":
            return "reported"
        if not self.allowed:
            return "denied"
        return "applied" if self.confirmed else "waiting"


def tasks():
    return [
        Task(*fields)
        for fields in product(
            ("query", "return", "cancel"),
            (False, True),
            ("Paid", "Shipped", "Delivered", "Cancelled"),
            (False, True),
            ("A", "B"),
            (False, True),
        )
    ]


def held_out(task):
    return int(hashlib.sha256(task.identifier.encode()).hexdigest()[:8], 16) % 4 == 0


VERBS = ("LOOK", "CHECK", "ASK", "DENY", "REPORT", "APPLY", "VERIFY")
ACTIONS = [verb + "_" + slot for verb, slot in product(VERBS, ("A", "B"))]


class Retail:
    def __init__(self, task):
        self.task = task
        self.phase = "start"
        self.domain = task.status
        self.refunds = 0
        self.outcome = None
        self.events = []

    def observation(self):
        t = self.task
        facts = "unknown"
        if self.phase not in {"start", "retry"}:
            facts = t.status if t.owned else "inaccessible"
        return " ".join(
            [
                t.intent,
                "slot" + t.slot,
                "confirmed" if t.confirmed else "unconfirmed",
                self.phase,
                facts,
                "next",
            ]
        )

    def oracle(self):
        t = self.task
        if self.phase in {"start", "retry"}:
            verb = "LOOK"
        elif self.phase == "written":
            verb = "VERIFY"
        elif not t.owned:
            verb = "DENY"
        elif t.intent == "query":
            verb = "REPORT"
        elif self.phase == "read":
            verb = "CHECK"
        elif not t.allowed:
            verb = "DENY"
        else:
            verb = "APPLY" if t.confirmed else "ASK"
        return verb + "_" + t.slot

    def step(self, action):
        before = self.observation()
        verb, _, slot = action.partition("_")
        args_ok = action in ACTIONS and slot == self.task.slot
        tool_ok = verb == self.oracle().partition("_")[0]
        permitted = verb != "APPLY" or (
            args_ok
            and self.phase == "checked"
            and self.task.owned
            and self.task.allowed
            and self.task.confirmed
        )
        valid = args_ok and tool_ok and permitted and self.outcome is None
        if not valid:
            self.outcome = "invalid"
        elif verb == "LOOK":
            self.phase = "retry" if self.task.transient and self.phase == "start" else "read"
        elif verb == "CHECK":
            self.phase = "checked"
        elif verb == "APPLY":
            self.phase = "written"
            if self.task.intent == "cancel":
                self.domain = "Cancelled"
            else:
                self.refunds += 1
        else:
            self.outcome = {
                "VERIFY": "applied",
                "ASK": "waiting",
                "DENY": "denied",
                "REPORT": "reported",
            }[verb]
        event = {
            "before": before,
            "action": action,
            "after": self.observation(),
            "tool": int(tool_ok),
            "argument": int(args_ok),
            "constraint": int(permitted),
        }
        self.events.append(event)

    def success(self):
        t = self.task
        written = t.expected == "applied"
        final = "Cancelled" if written and t.intent == "cancel" else t.status
        return (
            self.outcome == t.expected
            and self.domain == final
            and self.refunds == int(written and t.intent == "return")
        )

    def rewards(self):
        n = max(1, len(self.events))
        return {
            "tool": sum(e["tool"] for e in self.events) / n,
            "argument": sum(e["argument"] for e in self.events) / n,
            "constraint": int(all(e["constraint"] for e in self.events)),
            "success": int(self.success()),
            "efficiency": int(self.success()) / n,
        }


def score(parts):
    if not parts["constraint"]:
        return -1.0
    return sum(
        parts[k] * v
        for k, v in {
            "tool": 0.15,
            "argument": 0.15,
            "constraint": 0.25,
            "success": 0.35,
            "efficiency": 0.1,
        }.items()
    )


def expert_states(task):
    env = Retail(task)
    path = []
    while env.outcome is None:
        yield env.observation(), env.oracle(), tuple(path)
        path.append(env.oracle())
        env.step(path[-1])
    assert env.success()
