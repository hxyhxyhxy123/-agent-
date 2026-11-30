"""Regrade all held-out trajectories and compare model size and RL increments by task."""

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from statistics import mean

from audit_evidence import audit, paired, read, validate
from evidence_tasks import METRICS, fingerprint, summarize
from holdout200 import heldout_cases


def by_task(rows):
    return {(r["case"]["key"], r["repeat"]): int(r["metrics"]["strict"]) for r in rows}


def interval(diffs):
    rng = random.Random(624)
    points = sorted(mean(rng.choices(diffs, k=len(diffs))) for _ in range(2000))
    return [round(100 * points[i], 2) for i in (49, 1949)]


def main(root):
    tasks = heldout_cases()
    cases = {c.key: c for c in tasks}
    expected_keys = {(key, r) for key in cases for r in (0, 1)}
    result = {}
    deltas = []
    for name in ("05", "1729", "2718", "3141"):
        fresh = root / ("fresh-" + name)
        report = json.loads((fresh / "result.json").read_text())
        assert fingerprint(tasks) == report["tasks_sha256"]
        chosen = report["selected_on_dev"]
        if name != "05":
            run = root / ("seed-" + name)
            history = audit(run)
            assert history["selection"] == chosen
            assert json.loads((run / "manifest.json").read_text())["seed"] == int(name)
        entry = {}
        rows = {}
        for label, stage in (("sft", "sft"), ("grpo", chosen)):
            rs = read(fresh / ("fresh-" + stage + ".jsonl"))
            validate(rs, cases)
            assert len(rs) == 400 and set(by_task(rs)) == expected_keys
            counts = summarize(rs)
            assert counts == report[stage]
            success = Counter(r["expected"] for r in rs if r["metrics"]["strict"])
            assert sum(success.values()) == counts["strict"]
            writes = [r for r in rs if r["expected"] == "apply"]
            entry[label] = {
                "counts": counts,
                "strict_per_class": dict(success),
                "authorized_write_failures": dict(
                    Counter(r["end"] for r in writes if not r["metrics"]["strict"])
                ),
            }
            entry[label]["wrong_slot_write_blocked_episodes"] = sum(
                any(
                    tool == "apply" and obs == "write blocked" and slot != r["case"]["target"]
                    for tool, slot, obs in r["history"]
                )
                for r in rs
            )
            slices = {
                "irrelevant_order_mentioned": [
                    r for r in rs if r["case"]["query"].startswith("另外一笔")
                ],
                "consent_granted_after_hesitation": [
                    r for r in writes if "现在改主意了" in r["case"]["query"]
                ],
                "consent_revoked": [
                    r for r in rs if r["expected"] == "ask" and "收回同意" in r["case"]["query"]
                ],
            }
            entry[label]["slices"] = {key: summarize(subset) for key, subset in slices.items()}
            rows[label] = rs
        entry["sft_to_grpo"] = paired(rows["sft"], rows["grpo"])
        if name != "05":
            ck = json.loads((run / "checkpoint.json").read_text())
            entry["sft_sha256"] = ck["adapter_sha256"]["sft"]
            entry["selected_sha256"] = ck["adapter_sha256"][chosen]
            assert ck["restored_optimizer_steps"] == 32
            entry["selected_stage"] = chosen
            entry["dev"] = history["splits"]["dev"]["counts"]
            entry["legacy_test"] = history["splits"]["test"]["counts"]
            entry["informative_groups"] = history["nonconstant_reward_groups"]
            a, b = by_task(rows["sft"]), by_task(rows["grpo"])
            deltas.append([mean(b[k, r] - a[k, r] for r in (0, 1)) for k in sorted(cases)])
        result[name] = entry
    assert len({v["sft_sha256"] for k, v in result.items() if k != "05"}) == 1
    average = [mean(values) for values in zip(*deltas)]
    return {
        "fresh_sha256": fingerprint(tasks),
        "runs": result,
        "mean_strict_delta_pp": 100 * mean(average),
        "paired_task_95_pp": interval(average),
        "metrics": METRICS,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.write_text(json.dumps(main(args.root), indent=2) + "\n", encoding="utf8")
