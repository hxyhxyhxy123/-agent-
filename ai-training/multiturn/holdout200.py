"""Frozen out-of-template evaluation for the Qwen model-size comparison."""

import argparse
import json
import random
from pathlib import Path

from evidence_tasks import fingerprint
from retail_env import OUTCOMES, Case


def heldout_cases():
    rng = random.Random(12012026)
    ids = iter(rng.sample(range(810000, 990000), 400))
    cases = []
    for label in OUTCOMES:
        # Shuffle each nuisance variable independently within the class.
        def balanced():
            bits = [True, False] * 25
            rng.shuffle(bits)
            return bits

        slots, timeouts, returns, corrections, distractors = [balanced() for _ in range(5)]
        for i in range(50):
            orders = (str(next(ids)), str(next(ids)))
            slot = int(slots[i])
            intent = "return" if returns[i] else "cancel"
            status = "Delivered" if returns[i] else "Paid"
            owned, confirmed = True, label != "ask"
            if label == "report":
                intent = "query"
                status = ("Paid", "Delivered", "Cancelled", "Shipped")[i % 4]
            elif label == "deny":
                if i % 2:
                    owned = False
                else:
                    status = "Shipped"
            prefix = f"另外一笔{orders[1 - slot]}请保持原样。" if distractors[i] else ""
            target = orders[slot]
            if intent == "query":
                request = f"我想确认单号{target}眼下的处理进度。"
            else:
                action = "办理商品退回" if intent == "return" else "撤销这笔交易"
                request = f"我来联系你是为了订单{target}，想{action}。"
                if confirmed:
                    request += (
                        "我刚才说再考虑，现在改主意了，同意你立即提交。"
                        if corrections[i]
                        else "已经决定好了，请直接替我提交申请。"
                    )
                else:
                    request += (
                        "之前说了可以，现在收回同意，请先别提交。"
                        if corrections[i]
                        else "我只想问清手续，请等我决定后再办。"
                    )
            c = Case(
                "fresh-" + orders[0],
                orders,
                slot,
                intent,
                status,
                owned,
                confirmed,
                timeouts[i],
                prefix + request,
            )
            assert c.expected == label
            cases.append(c)
    rng.shuffle(cases)
    return cases


def evaluate(model, arm, output):
    import torch
    from train_evidence import EvidencePolicy, measure

    tasks = heldout_cases()
    torch.manual_seed(1729)
    policy = EvidencePolicy(model, "cuda")
    metrics = json.loads((arm / "metrics.json").read_text())
    selected = max(
        ("stage-a", "stage-b"),
        key=lambda s: (metrics["dev"][s]["strict"], metrics["dev"][s]["evidence"]),
    )
    assert selected == metrics["selected"]
    output.mkdir(parents=True, exist_ok=False)
    summary = {"tasks_sha256": fingerprint(tasks), "selected_on_dev": selected}
    for name in ("sft", selected):
        policy.restore(torch.load(arm / (name + ".pt"), map_location="cpu", weights_only=True))
        summary[name] = measure(policy, tasks, "fresh-" + name, output)
    (output / "result.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--arm", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    evaluate(args.model, args.arm, args.out)
