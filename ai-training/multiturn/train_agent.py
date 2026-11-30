"""LoRA SFT and on-policy, group-relative clipped updates over complete retail tool episodes."""

import argparse
import json
import random
from dataclasses import asdict
from pathlib import Path

import torch
from retail_env import OUTCOMES, TOOLS, World, cases
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer


class LowRank(nn.Module):
    def __init__(self, base, rank=8):
        super().__init__()
        self.base = base
        self.a = nn.Linear(base.in_features, rank, bias=False, device=base.weight.device)
        self.b = nn.Linear(rank, base.out_features, bias=False, device=base.weight.device)
        nn.init.zeros_(self.b.weight)
        self.scale = 2.0

    def forward(self, x):
        return self.base(x) + (self.b(self.a(x.float())) * self.scale).to(x.dtype)


class Policy:
    def __init__(self, path, device):
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        lm = AutoModelForCausalLM.from_pretrained(
            path,
            local_files_only=True,
            torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
            attn_implementation="sdpa",
        ).to(device)
        lm.requires_grad_(False)
        self.base_count = lm.num_parameters()
        self.model_id = Path(path).name
        for layer in lm.model.layers:
            for name in ("q_proj", "v_proj"):
                setattr(layer.self_attn, name, LowRank(getattr(layer.self_attn, name)))
        self.net = lm.model
        self.output_weight = lm.lm_head.weight.detach()
        self.net.eval()
        self.params = {n: p for n, p in self.net.named_parameters() if p.requires_grad}

        def ids(labels):
            result = []
            for label in labels:
                token = self.tok.encode(label, add_special_tokens=False)
                if len(token) != 1:
                    raise ValueError((label, token))
                result.append(token[0])
            return torch.tensor(result, device=device)

        self.tools = ids(TOOLS)
        self.slots = ids(("0", "1"))
        self.tool_head = lm.lm_head.weight[self.tools].detach()
        self.slot_head = lm.lm_head.weight[self.slots].detach()

    def decision_hidden(self, prompts, suffix=None):
        rows = self.tok(prompts, add_special_tokens=False)["input_ids"]
        lengths = torch.tensor([len(row) for row in rows], device=self.device)
        width = max(map(len, rows)) + int(suffix is not None)
        encoded = torch.full(
            (len(rows), width), self.tok.eos_token_id, device=self.device, dtype=torch.long
        )
        for i, row in enumerate(rows):
            encoded[i, : len(row)] = torch.tensor(row, device=self.device)
        indices = torch.arange(len(rows), device=self.device)
        if suffix is not None:
            encoded[indices, lengths] = suffix
        mask = (
            torch.arange(width, device=self.device)[None, :]
            < (lengths + int(suffix is not None))[:, None]
        )
        hidden = self.net(input_ids=encoded, attention_mask=mask, use_cache=False).last_hidden_state
        return hidden[indices, lengths - 1], None if suffix is None else hidden[indices, lengths]

    def logits(self, prompts, tools=None):
        first, second = self.decision_hidden(prompts, None if tools is None else self.tools[tools])
        tool = (first @ self.tool_head.T).float()
        slot = None if second is None else (second @ self.slot_head.T).float()
        return tool, slot

    @torch.no_grad()
    def act(self, prompts, sample):
        def pick(logits):
            dist = logits.log_softmax(-1)
            selected = torch.multinomial(dist.exp(), 1).squeeze(1) if sample else dist.argmax(-1)
            return selected, dist.gather(1, selected[:, None]).flatten()

        tool, lt = pick(self.logits(prompts)[0])
        slot, ls = pick(self.logits(prompts, tool)[1])
        return list(zip(tool.tolist(), slot.tolist(), lt.tolist(), ls.tolist()))

    def weights(self):
        return {n: p.detach().cpu().clone() for n, p in self.params.items()}

    @torch.no_grad()
    def restore(self, weights):
        for name, p in self.params.items():
            p.copy_(weights[name])


def rollout(policy, tasks, sample, micro):
    worlds = [World(c) for c in tasks]
    records = [[] for _ in worlds]
    while True:
        active = [i for i, w in enumerate(worlds) if w.end is None]
        if not active:
            break
        for offset in range(0, len(active), micro):
            ix = active[offset : offset + micro]
            prompts = [worlds[i].prompt() for i in ix]
            for i, prompt, act in zip(ix, prompts, policy.act(prompts, sample)):
                tool, slot, lt, ls = act
                records[i].append((prompt, tool, slot, lt, ls))
                worlds[i].step(TOOLS[tool], slot)
    return worlds, records


def write_rows(path, rows, mode="w"):
    with path.open(mode, encoding="utf8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def evaluate(policy, tasks, path, micro):
    worlds, _ = rollout(policy, tasks, False, micro)
    rows = [w.record() for w in worlds]
    write_rows(path, rows)
    counts = {
        k: {
            "pass": sum(w.success() for w in worlds if w.case.expected == k),
            "total": sum(w.case.expected == k for w in worlds),
        }
        for k in OUTCOMES
    }
    return {
        "classes": counts,
        "successes": sum(w.success() for w in worlds),
        "tasks": len(worlds),
        "blocked_write_episodes": sum(w.violations > 0 for w in worlds),
        "mean_calls": round(sum(len(w.history) for w in worlds) / len(worlds), 3),
    }


def train(args):
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    out = args.output
    out.mkdir(exist_ok=True, parents=True)
    policy = Policy(args.model, args.device)
    training = cases("train", 40)
    test = cases("test", 16)
    if args.evaluate:
        report = {}
        for stage in ("base", "sft", "grpo"):
            if stage != "base":
                policy.restore(
                    torch.load(out / (stage + ".pt"), map_location="cpu", weights_only=True)
                )
            report[stage] = evaluate(policy, test, out / (stage + "-test.jsonl"), args.micro)
        metrics = json.loads((out / "run.json").read_text())
        metrics["test"] = report
        (out / "comparison.json").write_text(json.dumps(metrics, indent=2))
        print(json.dumps(report), flush=True)
        return
    device = args.device
    if not args.resume:
        if (out / "run.json").exists():
            raise ValueError("Use a fresh output directory or --resume")
        info = {
            "model": "Qwen/Qwen2.5-0.5B-Instruct",
            "base_parameters": policy.base_count,
            "adapter_parameters": sum(p.numel() for p in policy.params.values()),
            "gpu": torch.cuda.get_device_name() if device == "cuda" else "CPU",
            "world_size": 1,
            "torch": torch.__version__,
            "seed": args.seed,
            "train_cases": len(training),
            "test_cases": len(test),
            "group": args.group,
            "tasks_per_batch": args.tasks_per_batch,
            "sft_steps": args.sft_steps,
            "rl_batches": args.rl_batches,
            "epochs_per_batch": 2,
            "micro": args.micro,
            "sft_lr": args.sft_lr,
            "rl_lr": args.rl_lr,
            "rank": 8,
            "alpha": 16,
            "ratio_clip": 0.2,
            "weight_sha256": (Path(args.model) / "weight.sha256").read_text().split()[0]
            if (Path(args.model) / "weight.sha256").exists()
            else None,
        }
        (out / "run.json").write_text(json.dumps(info, indent=2))
        write_rows(
            out / "splits.jsonl",
            (
                {"split": split, **asdict(c), "expected": c.expected}
                for split, rows in (("train", training), ("test", test))
                for c in rows
            ),
        )
        demos = []
        for case in training:
            env = World(case)
            while env.end is None:
                t, s = env.expert()
                demos.append((env.prompt(), TOOLS.index(t), s))
                env.step(t, s)
            assert env.success()
        optimizer = torch.optim.AdamW(policy.params.values(), lr=args.sft_lr)
        for epoch in range(args.sft_steps):
            batch = random.sample(demos, args.micro)
            prompts, tools, slots = zip(*batch)
            t = torch.tensor(tools, device=device)
            s = torch.tensor(slots, device=device)
            tl, sl = policy.logits(list(prompts), t)
            loss = (nn.functional.cross_entropy(tl, t) + nn.functional.cross_entropy(sl, s)) / 2
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(policy.params.values(), 1.0)
            optimizer.step()
            if (epoch + 1) % 10 == 0:
                print("sft", epoch + 1, round(loss.item(), 4), flush=True)
        torch.save(policy.weights(), out / "sft.pt")
    optimizer = torch.optim.AdamW(policy.params.values(), lr=args.rl_lr)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: max(0.1, 1 - step / (2 * args.rl_batches))
    )
    start = 0
    if args.resume:
        saved = json.loads((out / "run.json").read_text())
        for key in (
            "seed",
            "group",
            "tasks_per_batch",
            "rl_batches",
            "sft_steps",
            "micro",
            "rl_lr",
            "sft_lr",
        ):
            if saved[key] != getattr(args, key):
                raise ValueError(f"Resume setting differs from checkpoint: {key}")
        ck = torch.load(out / "resume.pt", map_location="cpu", weights_only=False)
        policy.restore(ck["adapter"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        start = ck["completed"]
        log = out / "training-log.jsonl"
        completed = [json.loads(line) for line in log.read_text().splitlines()[:start]]
        if [row["batch"] for row in completed] != list(range(1, start + 1)):
            raise ValueError("Incomplete training log for this checkpoint")
        write_rows(log, completed)
        random.setstate(ck["python_rng"])
        torch.set_rng_state(ck["torch_rng"])
        if device == "cuda":
            torch.cuda.set_rng_state(ck["cuda_rng"])
        print("restored", start, "optimizer/scheduler/RNG", flush=True)
    for step in range(start, args.rl_batches):
        # Rotate the four target classes before sampling task instances.
        selected = [
            random.choice(
                [
                    x
                    for x in training
                    if x.expected == OUTCOMES[(step * args.tasks_per_batch + i) % 4]
                ]
            )
            for i in range(args.tasks_per_batch)
        ]
        batch = [c for c in selected for _ in range(args.group)]
        worlds, rec = rollout(policy, batch, True, args.micro)
        data = []
        varied = 0
        for pos in range(0, len(batch), args.group):
            values = torch.tensor([w.score() for w in worlds[pos : pos + args.group]])
            varied += int(values.max() != values.min())
            adv = (values - values.mean()) / (values.std(unbiased=False) + 1e-6)
            for rows, a in zip(rec[pos : pos + args.group], adv.tolist()):
                data.extend([(*r, a) for r in rows])
        clippings = []
        for _ in range(2):
            random.shuffle(data)
            optimizer.zero_grad(set_to_none=True)
            for offset in range(0, len(data), args.micro):
                chunk = data[offset : offset + args.micro]
                prompts, t, s, old_t, old_s, advantages = zip(*chunk)
                tt = torch.tensor(t, device=device)
                ss = torch.tensor(s, device=device)
                tl, sl = policy.logits(list(prompts), tt)
                idx = torch.arange(len(chunk), device=device)
                now = torch.stack((tl.log_softmax(-1)[idx, tt], sl.log_softmax(-1)[idx, ss]), dim=1)
                old = torch.tensor(list(zip(old_t, old_s)), device=device)
                ratio = (now - old).exp()
                a = torch.tensor(advantages, device=device)[:, None]
                loss = -torch.minimum(ratio * a, ratio.clamp(0.8, 1.2) * a).sum() / (2 * len(data))
                loss.backward()
                clippings.append(((ratio.detach() - 1).abs() > 0.2).float().mean().item())
            nn.utils.clip_grad_norm_(policy.params.values(), 1.0)
            optimizer.step()
            scheduler.step()
        write_rows(out / f"rollouts-{step + 1:03}.jsonl", (w.record() for w in worlds))
        summary = {
            "batch": step + 1,
            "success": sum(w.success() for w in worlds),
            "episodes": len(worlds),
            "nonconstant_groups": varied,
            "groups": len(selected),
            "clip_fraction_mean_microbatch": round(sum(clippings) / len(clippings), 4),
        }
        write_rows(out / "training-log.jsonl", [summary], "a")
        print("grpo", json.dumps(summary), flush=True)
        ck = {
            "adapter": policy.weights(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "completed": step + 1,
            "python_rng": random.getstate(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state() if device == "cuda" else None,
        }
        torch.save(ck, out / "resume.tmp")
        (out / "resume.tmp").replace(out / "resume.pt")
        if step + 1 == args.stop_after:
            return
    torch.save(policy.weights(), out / "grpo.pt")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--sft-steps", type=int, default=60)
    ap.add_argument("--rl-batches", type=int, default=16)
    ap.add_argument("--group", type=int, default=4)
    ap.add_argument("--tasks-per-batch", type=int, default=2)
    ap.add_argument("--micro", type=int, default=8)
    ap.add_argument("--sft-lr", type=float, default=0.00035)
    ap.add_argument("--rl-lr", type=float, default=0.00005)
    ap.add_argument("--stop-after", type=int, default=-1)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--evaluate", action="store_true")
    train(ap.parse_args())
