"""CPU-reproducible action-policy experiment using real TRL trainers and an isolated world."""

import argparse
import json
import os
import random
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import torch
from datasets import Dataset, disable_progress_bars
from simulator import ACTIONS, Retail, Task, expert_states, held_out, score, tasks
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast, set_seed
from trl import DPOConfig, DPOTrainer, GRPOConfig, GRPOTrainer, SFTConfig, SFTTrainer


def write_jsonl(path, rows):
    with path.open("w", encoding="utf8") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")


def examples(train):
    sft, preference, rollout = [], [], []
    randomizer = random.Random(42)
    for task in train:
        for obs, action, prefix in expert_states(task):
            # With a word-level vocabulary whitespace is a token boundary, never the label.
            prompt = obs + " "
            wrong = randomizer.choice([a for a in ACTIONS if a != action])
            sft.append({"prompt": prompt, "completion": action})
            preference.append({"prompt": prompt, "chosen": action, "rejected": wrong})
            rollout.append({"prompt": prompt, "scenario": asdict(task), "prefix": list(prefix)})
    return sft, preference, rollout


def make_tokenizer(rows):
    vocab = ["<pad>", "<eos>", "<unk>"] + sorted(
        set(ACTIONS) | {w for r in rows for w in r["prompt"].split()}
    )
    raw = Tokenizer(models.WordLevel(dict(zip(vocab, range(len(vocab)))), unk_token="<unk>"))
    raw.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    return PreTrainedTokenizerFast(
        tokenizer_object=raw, pad_token="<pad>", eos_token="<eos>", unk_token="<unk>"
    )


@torch.inference_mode()
def evaluate(model, tokenizer, test):
    model.eval()
    traces = []
    correct = total = 0
    cache = {}
    for task in test:
        env = Retail(task)
        while env.outcome is None and len(env.events) < 8:
            prompt = env.observation()
            if prompt not in cache:
                ids = tokenizer(prompt, return_tensors="pt").input_ids.to(model.device)
                predicted = model(ids).logits[0, -1].argmax().item()
                cache[prompt] = tokenizer.decode([predicted])
            action = cache[prompt]
            correct += action == env.oracle()
            total += 1
            env.step(action)
        traces.append(
            {
                "case": task.identifier,
                "outcome": env.outcome,
                "events": env.events,
                "reward": env.rewards(),
            }
        )
    return {
        "tasks": len(test),
        "successes": sum(t["reward"]["success"] for t in traces),
        "step_accuracy": round(correct / total, 4),
        "actions": total,
    }, traces


def reward_function(terminal_only):
    def retail_reward(completions, scenario, prefix, **kwargs):
        scores = []
        for completion, data, path in zip(completions, scenario, prefix, strict=True):
            env = Retail(Task(**data))
            for a in path:
                env.step(a)
            env.step(completion.strip())
            parts = env.rewards()
            # Per-decision, verifiable transition reward. Actual completions are sampled by GRPO.
            scores.append(float(parts["success"]) if terminal_only else score(parts))
        return scores

    return retail_reward


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "outputs")
    parser.add_argument("--sft-steps", type=int, default=180)
    parser.add_argument("--policy-steps", type=int, default=24)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    set_seed(42)
    disable_progress_bars()
    train = [t for t in tasks() if not held_out(t)]
    test = [t for t in tasks() if held_out(t)]
    rows, pairs, rollouts = examples(train)
    for name, data in [("sft", rows), ("preference", pairs), ("rollout", rollouts)]:
        write_jsonl(out / (name + ".jsonl"), data)
    tok = make_tokenizer(rows)
    cfg = GPT2Config(
        vocab_size=len(tok),
        n_positions=32,
        n_embd=64,
        n_head=4,
        n_layer=2,
        bos_token_id=tok.eos_token_id,
        eos_token_id=tok.eos_token_id,
        pad_token_id=tok.pad_token_id,
    )
    model = GPT2LMHeadModel(cfg)
    common = dict(
        use_cpu=True,
        bf16=False,
        fp16=False,
        report_to="none",
        save_strategy="no",
        gradient_checkpointing=False,
        dataloader_pin_memory=False,
        disable_tqdm=True,
        seed=42,
        logging_strategy="no",
        optim="adamw_torch",
    )
    report = {
        "seed": 42,
        "train_scenarios": len(train),
        "test_scenarios": len(test),
        "sft_steps": args.sft_steps,
        "policy_steps_per_branch": args.policy_steps,
        "parameters": model.num_parameters(),
        "stages": {},
    }

    def measure(label, model):
        metrics, traces = evaluate(model, tok, test)
        report["stages"][label] = metrics
        write_jsonl(out / (label + "-traces.jsonl"), traces)
        (out / "comparison.json").write_text(json.dumps(report, indent=2), encoding="utf8")
        print(label, metrics, flush=True)

    measure("base", model)
    sft = SFTTrainer(
        model=model,
        processing_class=tok,
        train_dataset=Dataset.from_list(rows),
        args=SFTConfig(
            output_dir=str(out / "sft"),
            max_steps=args.sft_steps,
            per_device_train_batch_size=24,
            learning_rate=0.003,
            completion_only_loss=True,
            max_length=24,
            **common,
        ),
    )
    sft.train()
    sft.save_model(str(out / "sft"))
    measure("sft", sft.model)
    for label in ["dpo", "grpo", "grpo_terminal_only"]:
        model = GPT2LMHeadModel.from_pretrained(out / "sft")
        if label == "dpo":
            trainer = DPOTrainer(
                model=model,
                processing_class=tok,
                train_dataset=Dataset.from_list(pairs),
                args=DPOConfig(
                    output_dir=str(out / label),
                    per_device_train_batch_size=12,
                    max_steps=args.policy_steps,
                    max_length=24,
                    learning_rate=0.0002,
                    **common,
                ),
            )
        else:
            trainer = GRPOTrainer(
                model=model,
                processing_class=tok,
                train_dataset=Dataset.from_list(rollouts),
                reward_funcs=reward_function(label.endswith("only")),
                args=GRPOConfig(
                    output_dir=str(out / label),
                    per_device_train_batch_size=8,
                    max_steps=args.policy_steps,
                    max_completion_length=1,
                    num_generations=4,
                    temperature=1.3,
                    beta=0.01,
                    remove_unused_columns=False,
                    learning_rate=0.00015,
                    **common,
                ),
            )
        trainer.train()
        trainer.save_model(str(out / label))
        measure(label, trainer.model)


if __name__ == "__main__":
    main()
