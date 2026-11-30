"""Replay exported actions, check the splits and regenerate the public metrics from saved runs."""

import argparse
import json
from pathlib import Path
from statistics import mean

from retail_env import Case, OUTCOMES, World, cases


def rows(path):
    with path.open(encoding="utf8") as f:
        for line in f:
            yield json.loads(line)


def dump_lines(path, data):
    with path.open("w", encoding="utf8") as fp:
        for row in data:
            fp.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def replay(row):
    case = Case(**row["case"])
    world = World(case)
    for tool, slot, obs in row["history"]:
        world.step(tool, slot)
        if world.history[-1][-1] != obs:
            raise ValueError((case.key, "observation mismatch"))
    actual = world.record()
    for key in (
        "expected",
        "end",
        "success",
        "violations",
        "changed",
        "refunds",
        "final_status",
        "reward",
    ):
        if actual[key] != row[key]:
            raise ValueError((case.key, key))
    return row


def audit(paths, destination):
    destination.mkdir(parents=True, exist_ok=True)
    test = {c.key: c for c in cases("test", 16)}
    train = {c.key: c for c in cases("train", 40)}
    meta = []
    evals = []
    trajectories = []
    training = []
    for path in paths:
        report = json.loads((path / "comparison.json").read_text(encoding="utf8"))
        seed = report["seed"]
        decisions = {}
        for stage in ("base", "sft", "grpo"):
            records = [replay(r) for r in rows(path / (stage + "-test.jsonl"))]
            ok = {r["case"]["key"]: r["success"] for r in records}
            assert set(ok) == set(test) and len(records) == len(test)
            for r in records:
                c = test[r["case"]["key"]]
                assert r["case"]["query"] == c.query and r["expected"] == c.expected
                evals.append({"seed": seed, "stage": stage, **r})
            spec = report["test"][stage]
            assert sum(ok.values()) == spec["successes"]
            for label in OUTCOMES:
                subset = [r for r in records if r["expected"] == label]
                assert spec["classes"][label] == {
                    "pass": sum(r["success"] for r in subset),
                    "total": len(subset),
                }
            decisions[stage] = ok
        pairs = [(decisions["sft"][k], decisions["grpo"][k]) for k in test]
        report["paired_cases"] = {
            "gained": pairs.count((False, True)),
            "lost": pairs.count((True, False)),
        }
        logs = list(rows(path / "training-log.jsonl"))
        assert [r["batch"] for r in logs] == list(range(1, report["rl_batches"] + 1))
        for entry in logs:
            records = [replay(r) for r in rows(path / f"rollouts-{entry['batch']:03}.jsonl")]
            assert (
                len(records) == entry["episodes"]
                and sum(r["success"] for r in records) == entry["success"]
            )
            assert all(r["case"]["key"] in train for r in records)
            training.append({"seed": seed, **entry})
            trajectories.extend({"seed": seed, "batch": entry["batch"], **r} for r in records)
        meta.append(report)
    assert len({r["seed"] for r in meta}) == len(meta)
    summary = {
        "seeds": [r["seed"] for r in meta],
        "heldout_unique_tasks": len(test),
        "train_unique_tasks": len(train),
        "sampled_training_episodes": len(trajectories),
        "evaluated_episodes": len(evals),
        "successful_tasks_mean_pct": {
            stage: round(100 * mean(r["test"][stage]["successes"] / len(test) for r in meta), 2)
            for stage in ("base", "sft", "grpo")
        },
        "runs": meta,
    }
    for name, data in (
        ("test-trajectories", evals),
        ("train-trajectories", trajectories),
        ("training-log", training),
    ):
        dump_lines(destination / (name + ".jsonl"), data)
    (destination / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("destination", type=Path)
    parser.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args()
    summary = audit(args.runs, args.destination)
    print(json.dumps(summary["successful_tasks_mean_pct"]))
