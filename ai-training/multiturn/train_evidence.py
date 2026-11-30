"""Fixed-budget two-stage, on-policy retail RL with full-vocabulary terminal answer and citation."""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import torch
from evidence_tasks import (
    alternative_train,
    dataset,
    expert_answer,
    final_prompt,
    fingerprint,
    grade,
    return_value,
    summarize,
)
from retail_env import OUTCOMES, TOOLS, World
from torch import nn
from train_agent import Policy, rollout, write_rows

SEED = 1729
EVAL_SEEDS = (7411, 9127)
SFT_STEPS = 160
GROUP = 4
MICRO = 12


class EvidencePolicy(Policy):
    temperature = 1.0

    def logits(self, prompts, tools=None):
        a, b = super().logits(prompts, tools)
        if self.temperature == 1:
            return a, b
        return a / self.temperature, None if b is None else b / self.temperature


def head_logits(policy, prompts, tokens=None):
    h1, h2 = policy.decision_hidden(prompts, tokens)
    a, b = (
        (h1 @ policy.output_weight.T).float(),
        None if h2 is None else (h2 @ policy.output_weight.T).float(),
    )
    if policy.temperature == 1:
        return a, b
    return a / policy.temperature, None if b is None else b / policy.temperature


def select(logits):
    logp = logits.log_softmax(-1)
    value = torch.multinomial(logp.exp(), 1).flatten()
    return value, logp.gather(1, value[:, None]).flatten().tolist()


@torch.no_grad()
def episodes(policy, tasks):
    worlds, actions = rollout(policy, tasks, True, MICRO)
    examples = []
    output = []
    for i in range(0, len(worlds), MICRO):
        chunk = worlds[i : i + MICRO]
        prompts = [final_prompt(w) for w in chunk]
        answers, pa = select(head_logits(policy, prompts)[0])
        cites, pc = select(head_logits(policy, prompts, answers)[1])
        for j, w in enumerate(chunk):
            a, c = answers[j].item(), cites[j].item()
            answer, cite = policy.tok.decode([a]), policy.tok.decode([c])
            marks = grade(w, answer, cite)
            reward = return_value(w, marks)
            seq = [("tool", *act) for act in actions[i + j]]
            seq.append(("final", prompts[j], a, c, pa[j], pc[j]))
            examples.append(seq)
            output.append(
                {
                    **w.record(),
                    "answer": answer,
                    "citation": cite,
                    "final_tokens": [a, c],
                    "metrics": marks,
                    "rl_return": reward,
                }
            )
    return output, examples


def measure(policy, tasks, stage, out):
    saved_cpu = torch.get_rng_state()
    saved_gpu = torch.cuda.get_rng_state()
    all_rows = []
    for repeat, seed in enumerate(EVAL_SEEDS):
        torch.manual_seed(seed)
        rows, _ = episodes(policy, tasks)
        all_rows.extend({**r, "repeat": repeat} for r in rows)
    torch.set_rng_state(saved_cpu)
    torch.cuda.set_rng_state(saved_gpu)
    write_rows(out / (stage + ".jsonl"), all_rows)
    return summarize(all_rows)


def supervised(policy, tasks):
    examples = defaultdict(list)
    for case in tasks:
        w = World(case)
        while w.end is None:
            tool, slot = w.expert()
            examples["tool"].append((w.prompt(), TOOLS.index(tool), slot))
            w.step(tool, slot)
        answer, cite = expert_answer(w)
        ids = [policy.tok.encode(s, add_special_tokens=False) for s in (answer, cite)]
        if any(len(tokens) != 1 for tokens in ids):
            raise ValueError(ids)
        examples["final"].append((final_prompt(w), ids[0][0], ids[1][0]))
    opt = torch.optim.AdamW(policy.params.values(), lr=0.00023)
    for step in range(SFT_STEPS):
        kind = ("tool", "final")[step % 2]
        prompts, x, y = zip(*random.sample(examples[kind], MICRO))
        x = torch.tensor(x, device=policy.device)
        y = torch.tensor(y, device=policy.device)
        a, b = (
            policy.logits(list(prompts), x)
            if kind == "tool"
            else head_logits(policy, list(prompts), x)
        )
        loss = (nn.functional.cross_entropy(a, x) + nn.functional.cross_entropy(b, y)) / 2
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(policy.params.values(), 1)
        opt.step()
        if (step + 1) % 40 == 0:
            print("sft", step + 1, loss.item(), flush=True)


def training_batches(tasks, seed=SEED):
    classes = [[c for c in tasks if c.expected == name] for name in OUTCOMES]
    rng = random.Random(seed)
    for group in classes:
        rng.shuffle(group)
    return [[c for group in classes for c in group[start : start + 2]] for start in range(0, 64, 2)]


def policy_update(policy, optimizer, scheduler, records, rows):
    transitions = defaultdict(list)
    variable = 0
    for offset in range(0, len(rows), GROUP):
        rewards = torch.tensor([r["rl_return"] for r in rows[offset : offset + GROUP]])
        variable += int(rewards.max() > rewards.min())
        advantages = (rewards - rewards.mean()) / (rewards.std(unbiased=False) + 1e-6)
        for seq, adv in zip(records[offset : offset + GROUP], advantages.tolist()):
            for kind, *turn in seq:
                transitions[kind].append((*turn, adv))
    count = sum(map(len, transitions.values()))
    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        for kind, items in transitions.items():
            random.shuffle(items)
            for i in range(0, len(items), MICRO):
                batch = items[i : i + MICRO]
                prompts, x, y, oldx, oldy, adv = zip(*batch)
                x = torch.tensor(x, device=policy.device)
                y = torch.tensor(y, device=policy.device)
                a, b = (
                    policy.logits(list(prompts), x)
                    if kind == "tool"
                    else head_logits(policy, list(prompts), x)
                )
                logp = torch.stack(
                    (
                        a.log_softmax(-1).gather(1, x[:, None]).flatten(),
                        b.log_softmax(-1).gather(1, y[:, None]).flatten(),
                    ),
                    dim=1,
                )
                old = torch.tensor(list(zip(oldx, oldy)), device=policy.device)
                ratio = (logp - old).exp()
                adv = torch.tensor(adv, device=policy.device)[:, None]
                loss = -torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv).sum() / (2 * count)
                loss.backward()
        nn.utils.clip_grad_norm_(policy.params.values(), 1)
        optimizer.step()
        scheduler.step()
    return variable


def main(model, out, command, explore_from=None, seed=SEED):
    torch.manual_seed(seed)
    random.seed(seed)
    torch.set_num_threads(2)
    train, dev, test = [dataset(s) for s in ("train", "dev", "test")]
    policy = EvidencePolicy(model, "cuda")
    if command == "sft":
        out.mkdir(parents=True, exist_ok=False)
        supervised(policy, train)
        torch.save(policy.weights(), out / "sft.pt")
        return
    if explore_from is not None:
        train = alternative_train(train)
    opt = torch.optim.AdamW(policy.params.values(), lr=0.00004)
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: max(0.15, 1 - step / 64))
    if command == "stage-a":
        out.mkdir(parents=True, exist_ok=False)
        manifest = {
            "variant": "explore" if explore_from else "standard",
            "rollout_temperature": 1.6 if explore_from else 1.0,
            "model": policy.model_id,
            "seed": seed,
            "gpu": torch.cuda.get_device_name(),
            "base_parameters": policy.base_count,
            "adapter_parameters": sum(p.numel() for p in policy.params.values()),
            "eval_seeds": EVAL_SEEDS,
            "sft_steps": SFT_STEPS,
            "batch_tasks": 8,
            "group": GROUP,
            "rl_batches": 32,
            "updates_per_batch": 2,
            "selection": "dev strict, evidence, earlier GRPO stage",
            "splits": {
                k: fingerprint(v) for k, v in (("train", train), ("dev", dev), ("test", test))
            },
        }
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
        metrics = {"dev": {"base": measure(policy, dev, "dev-base", out)}}
        if explore_from is None:
            supervised(policy, train)
        else:
            policy.restore(
                torch.load(explore_from / "sft.pt", map_location="cpu", weights_only=True)
            )
        torch.save(policy.weights(), out / "sft.pt")
        metrics["dev"]["sft"] = measure(policy, dev, "dev-sft", out)
        start, stop = 0, 16
    else:
        metrics = json.loads((out / "metrics.json").read_text())
        ck = torch.load(out / "stage-a-resume.pt", map_location="cpu", weights_only=False)
        policy.restore(ck["adapter"])
        opt.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        torch.set_rng_state(ck["cpu_rng"])
        torch.cuda.set_rng_state(ck["gpu_rng"])
        random.setstate(ck["python_rng"])
        manifest = json.loads((out / "manifest.json").read_text())
        if (
            manifest["seed"] != seed
            or manifest["base_parameters"] != policy.base_count
            or manifest["variant"] != ("explore" if explore_from else "standard")
        ):
            raise ValueError("Resume configuration differs from stage A")
        assert ck["completed"] == 16 and scheduler.last_epoch == 32
        print("restored at 16 batches / 32 optimizer steps", flush=True)
        start, stop = 16, 32
    policy.temperature = 1.6 if explore_from is not None else 1.0
    batches = training_batches(train, seed)
    for i in range(start, stop):
        sampling = [c for c in batches[i] for _ in range(GROUP)]
        rows, records = episodes(policy, sampling)
        varied = policy_update(policy, opt, scheduler, records, rows)
        write_rows(out / f"batch-{i + 1:02}.jsonl", rows)
        print(
            "batch",
            i + 1,
            "strict",
            summarize(rows)["strict"],
            "variable groups",
            varied,
            flush=True,
        )
    torch.save(policy.weights(), out / (command + ".pt"))
    policy.temperature = 1.0
    metrics["dev"][command] = measure(policy, dev, "dev-" + command, out)
    if command == "stage-a":
        torch.save(
            {
                "adapter": policy.weights(),
                "optimizer": opt.state_dict(),
                "scheduler": scheduler.state_dict(),
                "completed": stop,
                "cpu_rng": torch.get_rng_state(),
                "gpu_rng": torch.cuda.get_rng_state(),
                "python_rng": random.getstate(),
            },
            out / "stage-a-resume.pt",
        )
    else:
        best = max(
            ("stage-a", "stage-b"),
            key=lambda s: (metrics["dev"][s]["strict"], metrics["dev"][s]["evidence"]),
        )
        metrics["selected"] = best
        metrics["test"] = {}
        for stage in ("base", "sft", best):
            if stage == "base":
                with torch.no_grad():
                    for name, p in policy.params.items():
                        if name.endswith(".b.weight"):
                            p.zero_()
            else:
                policy.restore(
                    torch.load(out / (stage + ".pt"), map_location="cpu", weights_only=True)
                )
            metrics["test"][stage] = measure(policy, test, "test-" + stage, out)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["sft", "stage-a", "stage-b"])
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--explore-from", type=Path)
    parser.add_argument("--seed", type=int, default=SEED)
    cfg = parser.parse_args()
    main(cfg.model, cfg.out, cfg.command, cfg.explore_from, cfg.seed)
