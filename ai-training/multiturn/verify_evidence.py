"""Recompute offline outcomes from recorded tool calls. Standard library only."""

from collections import Counter, defaultdict
from pathlib import Path
import json

from audit_runs import replay, rows
from retail_env import cases


def verify(directory):
    report = json.loads((directory / "summary.json").read_text())
    expected = {c.key: c for c in cases("test", 16)}
    successes = defaultdict(dict)
    for row in rows(directory / "test-trajectories.jsonl"):
        replay(row)
        key = row["case"]["key"]
        assert row["case"]["query"] == expected[key].query
        pair = (row["seed"], row["stage"])
        assert key not in successes[pair]
        successes[pair][key] = row["success"]
    for run in report["runs"]:
        for stage in ("base", "sft", "grpo"):
            result = successes[run["seed"], stage]
            assert result.keys() == expected.keys()
            for label, bucket in run["test"][stage]["classes"].items():
                keys = [k for k, c in expected.items() if c.expected == label]
                assert (sum(result[k] for k in keys), len(keys)) == (
                    bucket["pass"],
                    bucket["total"],
                )
            assert sum(result.values()) == run["test"][stage]["successes"]
    counts = Counter()
    for row in rows(directory / "train-trajectories.jsonl"):
        replay(row)
        counts[row["seed"], row["batch"]] += 1
    logs = list(rows(directory / "training-log.jsonl"))
    assert len(logs) == len(counts) and all(
        counts[r["seed"], r["batch"]] == r["episodes"] for r in logs
    )
    assert sum(counts.values()) == report["sampled_training_episodes"]
    print(
        "Replayed",
        sum(counts.values()),
        "training and",
        sum(map(len, successes.values())),
        "evaluation episodes.",
    )


if __name__ == "__main__":
    verify(Path(__file__).resolve().parents[2] / "docs/evidence/multiturn")
