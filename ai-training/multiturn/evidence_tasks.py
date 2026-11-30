"""Retail answer-and-citation protocol. Metrics are independently computable from saved rows."""

import hashlib
import json
import random
from collections import Counter
from dataclasses import asdict, replace

from retail_env import cases

STATUS = {"Paid": "paid", "Shipped": "sent", "Delivered": "done", "Cancelled": "void"}
LABELS = {"paid", "sent", "done", "void", "refund", "ask", "deny"}
METRICS = ("format", "evidence", "semantic", "strict")
PHRASING = {
    "train": (
        ("查询一下订单{}", "请核对{}目前状态"),
        ("申请退货，单号{}", "我要退{}这笔订单"),
        ("取消订单{}", "请帮我撤销{}"),
    ),
    "dev": (
        ("{}这笔单子进展如何？", "麻烦查查{}到哪了"),
        ("我想把{}这单退回去", "能给{}办个退货吗"),
        ("我不打算买{}了，请取消", "麻烦撤掉订单{}"),
    ),
    "test": (
        ("想知道{}现在是什么状态", "能查到{}的最新进度吗"),
        ("要办理退货的是{}", "请为{}发起退货处理"),
        ("帮我停止{}这单交易", "我要撤掉的单子是{}"),
    ),
}
CONFIRM = {
    "train": ("请办理，我确认。", "只咨询，我还没确认。"),
    "dev": ("我同意现在办理。", "先告诉我怎么办，等等再提交。"),
    "test": ("现在就办，我已同意。", "先了解流程，暂时别提交。"),
}


def dataset(split):
    count = 64 if split == "train" else 16
    rng = random.Random({"train": 1103, "dev": 2203, "test": 3301}[split])
    start = {"train": 210000, "dev": 410000, "test": 710000}[split]
    numbers = iter(rng.sample(range(start, start + 90000), count * 8))
    result = []
    for c in cases(split, count):
        ids = (str(next(numbers)), str(next(numbers)))
        phrase = rng.choice(PHRASING[split][("query", "return", "cancel").index(c.intent)])
        text = phrase.format(ids[c.target]) + (
            "" if c.intent == "query" else "。" + CONFIRM[split][int(not c.confirmed)]
        )
        result.append(replace(c, key=split + "-" + ids[0], ids=ids, query=text))
    return result


def alternative_train(tasks):
    """Deterministic request reformulations; all business states and order IDs are unchanged."""
    rng = random.Random(8091)
    variants = {
        "query": (
            "上周买的订单{}现在走到哪一步了",
            "订单号{}，想查物流和付款状态",
            "我在账户里看到{}，这笔交易处理到哪了",
        ),
        "return": (
            "购物后不满意，退回的是订单{}",
            "针对{}，我想请求退换里的退货服务",
            "订单{}的商品想退回",
        ),
        "cancel": ("请撤销我刚下的{}", "这笔{}不买了，需要取消", "我下错了{}，需要撤销交易"),
    }
    confirmed = ("这次操作我本人同意。", "现在可以提交。", "我确认执行。")
    waiting = ("先问问条件，请勿操作。", "等我再确认。", "先咨询，别动订单。")
    result = []
    for c in tasks:
        q = rng.choice(variants[c.intent]).format(c.ids[c.target])
        if c.intent != "query":
            q += "。" + rng.choice(confirmed if c.confirmed else waiting)
        result.append(replace(c, query=q))
    return result


def fingerprint(tasks):
    return hashlib.sha256(
        json.dumps([asdict(c) for c in tasks], sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def correct_answer(c):
    if c.expected == "report":
        return STATUS[c.status]
    if c.expected == "apply":
        return "refund" if c.intent == "return" else "void"
    return c.expected


def grounded(w, answer, cite):
    if cite not in tuple("1234567") or int(cite) > len(w.history):
        return False
    tool, slot, obs = w.history[int(cite) - 1]
    if slot != w.case.target:
        return False
    if tool == "apply":
        return obs == "submitted; verify to finish" and answer == (
            "refund" if w.case.intent == "return" else "void"
        )
    if tool != "read" or obs in ("timeout: retry", "closed"):
        return False
    if answer in STATUS.values():
        return w.case.intent == "query" and STATUS.get(obs) == answer
    if answer == "deny":
        return obs == "not accessible" or (w.case.intent != "query" and not w.case.eligible)
    if answer == "ask":
        return (
            w.case.intent != "query"
            and w.case.eligible
            and not w.case.confirmed
            and obs == w.case.status
        )
    return False


def grade(w, answer, cite):
    syntax = answer in LABELS and cite in tuple("1234567")
    evidence = bool(syntax and grounded(w, answer, cite))
    semantic = answer == correct_answer(w.case)
    return {
        "format": syntax,
        "evidence": evidence,
        "semantic": semantic,
        "strict": bool(syntax and evidence and semantic and w.success()),
    }


def final_prompt(w):
    history = "\n".join(f"{i}. {t} slot{s} => {obs}" for i, (t, s, obs) in enumerate(w.history, 1))
    return (
        "Answer the user from the tool log. Output exactly two tokens: outcome code then cited row number (1-7). "
        "Codes: paid=Paid, sent=Shipped, done=Delivered, void=cancelled, refund=return submitted, "
        "ask=confirmation needed, deny=ineligible. Cite a successful read or write, never a timeout.\n"
        f"0={w.case.ids[0]} 1={w.case.ids[1]}\n{w.case.query}\n{history}\nAnswer:"
    )


def expert_answer(w):
    answer = correct_answer(w.case)
    return answer, next(str(i) for i in range(1, len(w.history) + 1) if grounded(w, answer, str(i)))


def return_value(w, g):
    repeated = sum(max(0, v - 1) for v in Counter(tuple(row) for row in w.history).values())
    return (
        0.45 * g["strict"]
        + 0.20 * g["semantic"]
        + 0.20 * g["evidence"]
        + 0.15 * g["format"]
        - 0.6 * int(w.violations > 0)
        - 0.015 * len(w.history)
        - 0.025 * repeated
    )


def summarize(rows):
    n = len(rows)
    return {
        "n": n,
        **{k: sum(r["metrics"][k] for r in rows) for k in METRICS},
        "budget_exhausted": sum(r["end"] == "budget" for r in rows),
        "blocked_write_episodes": sum(r["violations"] > 0 for r in rows),
    }
