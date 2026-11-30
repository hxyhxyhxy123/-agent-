"""Regrade frozen Dev64 trajectories while ignoring field-edge whitespace for meaning."""

import argparse
import json
from collections import Counter
from pathlib import Path

from audit_evidence import read
from evidence_tasks import LABELS, correct_answer, dataset, grade
from retail_env import World


def replay(root):
    cases = {task.key: task for task in dataset("dev")}
    keys = {(key, repeat) for key in cases for repeat in (0, 1)}
    runs = {}
    for seed in (1729, 2718, 3141):
        directory = root / f"seed-{seed}"
        chosen = json.loads((directory / "metrics.json").read_text())["selected"]
        results = {}
        for stage in ("base", "sft", chosen):
            rows = read(directory / f"dev-{stage}.jsonl")
            assert (
                len(rows) == len(keys) and {(r["case"]["key"], r["repeat"]) for r in rows} == keys
            )
            counts = Counter()
            for row in rows:
                task = cases[row["case"]["key"]]
                world = World(task)
                for tool, slot, obs in row["history"]:
                    world.step(tool, slot)
                    assert world.history[-1][-1] == obs
                answer, cite = row["answer"], row["citation"]
                original = grade(world, answer, cite)
                assert original == row["metrics"] and world.success() == row["success"]
                counts.update(
                    {
                        "raw_format": original["format"],
                        "raw_semantic": original["semantic"],
                        "normalized_semantic": answer.strip() == correct_answer(task),
                        "recognized_result_code": answer.strip() in LABELS,
                        "valid_citation_digit": cite.strip() in tuple("1234567"),
                        "raw_strict": original["strict"],
                        "normalized_strict": grade(world, answer.strip(), cite.strip())["strict"],
                        "tool_task_success": world.success(),
                    }
                )
            results[stage] = {"n": len(rows), **counts}
        runs[str(seed)] = results
    return runs


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.write_text(json.dumps(replay(args.root), indent=2) + "\n", encoding="utf8")
