"""Audit adapter handoff and optimizer state using locally produced trusted checkpoints."""

import argparse
import hashlib
import json
from pathlib import Path

import torch


def checksum(weights):
    digest = hashlib.sha256()
    for key, t in sorted(weights.items()):
        digest.update(key.encode())
        digest.update(t.cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def check(root):
    stages = {
        s: torch.load(root / (s + ".pt"), map_location="cpu", weights_only=True)
        for s in ("sft", "stage-a", "stage-b")
    }
    state = torch.load(root / "stage-a-resume.pt", map_location="cpu", weights_only=False)
    assert state["completed"] == 16 and state["scheduler"]["last_epoch"] == 32
    assert checksum(state["adapter"]) == checksum(stages["stage-a"])
    assert all(int(v["step"]) == 32 for v in state["optimizer"]["state"].values())

    def distance(a, b):
        return sum((a[k] - b[k]).square().sum().item() for k in a) ** 0.5

    return {
        "adapter_sha256": {s: checksum(w) for s, w in stages.items()},
        "checkpoint_completed_batches": 16,
        "restored_optimizer_steps": 32,
        "l2_sft_stage_a": distance(stages["sft"], stages["stage-a"]),
        "l2_stage_a_stage_b": distance(stages["stage-a"], stages["stage-b"]),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    args = p.parse_args()
    print(json.dumps(check(args.directory), indent=2))
