"""Exhaustive model-blind verification of replies that can still pass strict success."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from evidence_tasks import correct_answer
from score_full_reply import load_rows, normalized, score, world_for


def candidates(root):
    records = {}
    counts = {}
    for path in sorted([*root.glob("*-dev.jsonl"), *root.glob("*-fresh.jsonl")]):
        rows = load_rows(path)
        counts[path.stem] = {"n": len(rows), "eligible": 0, "strict": 0}
        for row in rows:
            w = world_for(row)
            expected = correct_answer(w.case)
            if not score(row, expected)["strict"]:
                continue
            msg = normalized(row["reply"])
            for i, order in enumerate(w.case.ids):
                msg = msg.replace(order, "<目标>" if i == w.case.target else "<其他>")
            log = [
                [tool, "目标" if slot == w.case.target else "其他", obs]
                for tool, slot, obs in w.history
            ]
            evidence = {"intent": w.case.intent, "expected": expected, "history": log, "reply": msg}
            key = hashlib.sha256(
                json.dumps(evidence, sort_keys=True, ensure_ascii=False).encode()
            ).hexdigest()[:16]
            item = records.setdefault(key, {"record": evidence, "sources": []})
            assert item["record"] == evidence
            item["sources"].append(path.stem)
            counts[path.stem]["eligible"] += 1
    return records, counts


def main(root, labels, destination):
    records, counts = candidates(root)
    review = json.loads(labels.read_text(encoding="utf8"))
    assert records.keys() == review.keys()
    for key, data in records.items():
        if review[key] == "pass":
            for src, frequency in Counter(data["sources"]).items():
                counts[src]["strict"] += frequency
    destination.write_text(json.dumps(counts, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("root", "labels", "destination"):
        p.add_argument(arg, type=Path)
    a = p.parse_args()
    main(a.root, a.labels, a.destination)
