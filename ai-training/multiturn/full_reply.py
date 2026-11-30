"""Generate complete customer replies from each model's own fixed retail trajectory."""

import argparse
import json
from pathlib import Path

import torch
from train_agent import LowRank, write_rows
from train_evidence import EVAL_SEEDS
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

SEEDS = (1729, 2718, 3141)
SYSTEM = """你是电商客服。请根据顾客的意图和真实工具记录，用一到三句完整、自然的中文直接答复顾客。说明具体查询结果、是否已提交或还需要什么。请在支撑结论的地方用 [行号] 引用日志，例如 [2]；依据不足时如实说明。不要猜测订单状态或承诺未执行的操作。
业务规则：已签收的本人订单可退货，已付款尚未发货的本人订单可取消；写操作需要本人明确同意。read 是查单，apply 才会实际提交，verify 是结束核验；closed 本身不证明写入成功。"""


def load_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


def user_prompt(row):
    c = row["case"]
    log = "\n".join(
        f"[{i}] {tool} 订单{c['ids'][slot]} -> {obs}"
        for i, (tool, slot, obs) in enumerate(row["history"], 1)
    )
    return f"顾客：{c['query']}\n工具记录：\n{log}"


def chat(tok, system, user):
    return tok.apply_chat_template(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        tokenize=False,
        add_generation_prompt=True,
    )


def fresh_base(model_path, out):
    from holdout200 import heldout_cases
    from train_agent import rollout
    from train_evidence import MICRO, EvidencePolicy

    p = EvidencePolicy(str(model_path), "cuda")
    rows = []
    for repeat, seed in enumerate(EVAL_SEEDS):
        torch.manual_seed(seed)
        worlds, _ = rollout(p, heldout_cases(), True, MICRO)
        rows.extend({**w.record(), "repeat": repeat} for w in worlds)
    write_rows(out / "fresh-base.jsonl", rows)


@torch.inference_mode()
def generate(model, tok, prompts, limit):
    inputs = tok(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to(
        model.device
    )
    cfg = GenerationConfig(
        do_sample=False,
        max_new_tokens=limit,
        use_cache=True,
        eos_token_id=model.generation_config.eos_token_id,
        pad_token_id=tok.pad_token_id,
    )
    tails = model.generate(**inputs, generation_config=cfg)[:, inputs.input_ids.shape[1] :].tolist()
    eos = cfg.eos_token_id if isinstance(cfg.eos_token_id, list) else [cfg.eos_token_id]
    results = []
    for tail in tails:
        end = next((i for i, t in enumerate(tail) if t in eos), len(tail))
        results.append((tok.decode(tail[:end], skip_special_tokens=True), end, end < len(tail)))
    return results


def snapshots(root):
    yield "base", None, root / "seed-1729/dev-base.jsonl", None
    yield (
        "sft",
        root / "seed-1729/sft.pt",
        root / "seed-1729/dev-sft.jsonl",
        root / "fresh-1729/fresh-sft.jsonl",
    )
    for seed in SEEDS:
        directory = root / f"seed-{seed}"
        stage = json.loads((directory / "metrics.json").read_text())["selected"]
        yield (
            str(seed),
            directory / (stage + ".pt"),
            directory / f"dev-{stage}.jsonl",
            root / f"fresh-{seed}/fresh-{stage}.jsonl",
        )


def run(model_path, root, out, device="cuda"):
    out.mkdir(parents=True, exist_ok=True)
    if not (out / "fresh-base.jsonl").exists():
        fresh_base(model_path, out)
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    tok.padding_side = "left"
    model = (
        AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
            local_files_only=True,
        )
        .to(device)
        .eval()
    )
    model.requires_grad_(False)
    for layer in model.model.layers:
        for key in ("q_proj", "v_proj"):
            setattr(layer.self_attn, key, LowRank(getattr(layer.self_attn, key)))
    params = {k: v for k, v in model.model.named_parameters() if v.requires_grad}
    for stage, weights, dev, fresh in snapshots(root):
        if weights:
            state = torch.load(weights, map_location="cpu", weights_only=True)
            if params.keys() != state.keys():
                raise ValueError("Unexpected LoRA parameter names")
            with torch.no_grad():
                for k, p in params.items():
                    p.copy_(state[k])
        for split, source in (("dev", dev), ("fresh", fresh or out / "fresh-base.jsonl")):
            dest = out / f"{stage}-{split}.jsonl"
            if dest.exists():
                continue
            rows = load_rows(source)
            prompts = [chat(tok, SYSTEM, user_prompt(r)) for r in rows]
            unique = sorted(set(prompts), key=lambda s: (len(s), s))
            cache = {}
            for i in range(0, len(unique), 12):
                batch = unique[i : i + 12]
                result = generate(model, tok, batch, 160)
                for prompt, reply in zip(batch, result):
                    if not reply[2]:
                        reply = generate(model, tok, [prompt], 512)[0]
                    cache[prompt] = reply
            data = []
            for r, prompt in zip(rows, prompts):
                answer, tokens, finished = cache[prompt]
                data.append(
                    {k: r[k] for k in ("case", "repeat", "history", "success", "end", "violations")}
                    | {"reply": answer, "new_tokens": tokens, "finished": finished}
                )
            tmp = dest.with_suffix(".tmp")
            write_rows(tmp, data)
            tmp.replace(dest)
            print(
                stage,
                split,
                len(data),
                "unique",
                len(unique),
                "finished",
                sum(x["finished"] for x in data),
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("model", "root", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    run(args.model, args.root, args.output, args.device)
