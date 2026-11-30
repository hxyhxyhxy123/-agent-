"""Replay train/dev/test traces, audit evaluation pairing and compute percentage-point differences."""

import argparse
import json
import random
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from evidence_tasks import (
    METRICS,
    alternative_train,
    dataset,
    fingerprint,
    grade,
    return_value,
    summarize,
)
from retail_env import World


def read(path):
    with path.open(encoding="utf8") as f:
        return [json.loads(line) for line in f]


def validate(rows, by_key):
    for row in rows:
        c = by_key[row["case"]["key"]]
        assert json.dumps(asdict(c), sort_keys=True) == json.dumps(row["case"], sort_keys=True)
        w = World(c)
        for t, s, obs in row["history"]:
            w.step(t, s)
            assert w.history[-1][-1] == obs
        assert w.end is not None and w.end == row["end"]
        assert w.success() == row["success"] and w.status == row["final_status"]
        marks = grade(w, row["answer"], row["citation"])
        assert marks == row["metrics"] and abs(return_value(w, marks) - row["rl_return"]) < 1e-9


def paired(before, after):
    def keyed(rows):
        return {(r["case"]["key"], r["repeat"]): r["metrics"] for r in rows}

    left, right = keyed(before), keyed(after)
    if left.keys() != right.keys():
        raise ValueError("unmatched evaluations")
    keys = sorted({k for k, _ in left})
    output = {}
    for metric in METRICS:
        changes = [
            sum(int(right[k, r][metric]) - int(left[k, r][metric]) for r in (0, 1)) / 2
            for k in keys
        ]
        rng = random.Random(446)
        sampled = sorted(
            100 * sum(rng.choices(changes, k=len(keys))) / len(keys) for _ in range(2000)
        )
        output[metric] = {
            "delta_pp": round(100 * sum(changes) / len(keys), 3),
            "task_bootstrap_95_pp": [round(sampled[49], 3), round(sampled[1949], 3)],
        }
    return output


def audit(directory):
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf8"))
    log = json.loads((directory / "metrics.json").read_text(encoding="utf8"))
    all_tasks = {s: {c.key: c for c in dataset(s)} for s in ("train", "dev", "test")}
    if manifest.get("variant") == "explore":
        all_tasks["train"] = {
            c.key: c for c in alternative_train(list(all_tasks["train"].values()))
        }
    assert manifest["splits"] == {s: fingerprint(list(cs.values())) for s, cs in all_tasks.items()}
    train_counts = Counter()
    informative = 0
    attempted_batches = 0
    for i in range(1, 33):
        batch = read(directory / f"batch-{i:02}.jsonl")
        validate(batch, all_tasks["train"])
        counts = Counter(r["case"]["key"] for r in batch)
        assert len(counts) == 8 and set(counts.values()) == {4}
        rewards = {}
        for r in batch:
            rewards.setdefault(r["case"]["key"], set()).add(r["rl_return"])
        varied = sum(len(values) > 1 for values in rewards.values())
        informative += varied
        attempted_batches += int(varied > 0)
        train_counts.update(counts)
    assert train_counts.keys() == all_tasks["train"].keys() and set(train_counts.values()) == {4}
    chosen = max(
        ("stage-a", "stage-b"), key=lambda s: (log["dev"][s]["strict"], log["dev"][s]["evidence"])
    )
    assert chosen == log["selected"]
    summaries = {}
    for split, stages in (
        ("dev", ["base", "sft", "stage-a", "stage-b"]),
        ("test", ["base", "sft", chosen]),
    ):
        data = {}
        for stage in stages:
            rs = read(directory / f"{split}-{stage}.jsonl")
            validate(rs, all_tasks[split])
            assert len(rs) == 128 and {r["repeat"] for r in rs} == {0, 1}
            assert len({(r["case"]["key"], r["repeat"]) for r in rs}) == 128
            assert summarize(rs) == log[split][stage]
            data[stage] = rs
        summaries[split] = {
            "counts": log[split],
            "base_to_selected": paired(data["base"], data[chosen]),
            "sft_to_selected": paired(data["sft"], data[chosen]),
            "strict_by_business_outcome": {
                stage: {
                    name: sum(r["metrics"]["strict"] for r in rs if r["expected"] == name)
                    for name in ("report", "deny", "ask", "apply")
                }
                for stage, rs in data.items()
            },
        }
    return {
        "selection": chosen,
        "training_unique_tasks": len(train_counts),
        "training_rollouts": sum(train_counts.values()),
        "completed_grpo_updates": 64,
        "nonconstant_reward_groups": informative,
        "batches_with_reward_contrast": attempted_batches,
        "splits": summaries,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    result = json.dumps(audit(args.directory), indent=2)
    if args.save:
        args.save.write_text(result + "\n", encoding="utf8")
    else:
        print(result)
