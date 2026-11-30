"""Export the simulator oracle and verify task outcomes without a model dependency."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from simulator import Retail, held_out, tasks


def golden_cases():
    for task in tasks():
        env = Retail(task)
        while env.outcome is None:
            if len(env.events) >= 8:
                raise ValueError(f"Oracle did not terminate on {task.identifier}")
            env.step(env.oracle())
        if not env.success():
            raise ValueError(f"Incorrect oracle result for {task.identifier}")
        yield {
            "id": task.identifier,
            "scenario": asdict(task),
            "split": "holdout" if held_out(task) else "train",
            "expected_outcome": task.expected,
            "expected_status": env.domain,
            "expected_refund_count": env.refunds,
            "actions": [ev["action"] for ev in env.events],
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    path = parser.parse_args().output
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(golden_cases())
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf8")
    print(f"{len(rows)} scenarios, {sum(row['split'] == 'holdout' for row in rows)} held out")
