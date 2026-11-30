"""Blind semantic extraction from full Chinese replies; independent simulator and citation checks."""

import argparse
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

from evidence_tasks import correct_answer, grounded
from retail_env import Case, World

CODES = ("paid", "sent", "done", "void", "refund", "ask", "deny", "other")
JUDGE = """你是中文客服回复的信息抽取员。从完整回复中抽取客服最终告诉顾客的结果，只根据实际回复内容。不要推测订单原本应是什么状态，也不要替客服纠错。
A 已付款；B 已发货或运输中；C 已送达或已签收；D 已取消或取消申请已提交；E 已提交退货或退款申请；F 等待顾客确认才能提交或明确暂缓办理；G 无权限、不符合条件或明确拒绝办理；H 其他、查不到、含混、矛盾、仅说可以办理而未提交、仅有记录代号、只解答了其他订单。
对于办理请求，以最终的办理结果优先于回复中提到的原订单状态。对于查状态请求，选已明确报告的状态。若只要求补充订单号等信息，选 H。回答恰好一个英文字母。"""


def load_rows(path):
    return [json.loads(s) for s in path.read_text(encoding="utf8").splitlines()]


def normalized(reply):
    return unicodedata.normalize("NFKC", reply).strip()


def citations(reply):
    # Accept equivalent bracket styles and explicit numbered references in prose.
    groups = re.findall(
        r"(?:\[|【)\s*(?:记录|日志|行号|行)?\s*(\d+(?:\s*[,、]\s*\d+)*)\s*(?:\]|】)|(?:第\s*(\d+)\s*(?:行|条)|(?:记录|日志|行号)\s*[#:]?\s*(\d+))",
        normalized(reply),
    )
    return sorted({int(n) for parts in groups for part in parts for n in re.findall(r"\d+", part)})


def world_for(row):
    world = World(Case(**row["case"]))
    for tool, slot, obs in row["history"]:
        world.step(tool, slot)
        assert world.history[-1][-1] == obs
    assert world.success() == row["success"] and world.end == row["end"]
    return world


def classify(model_path, rows):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(16)
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True, padding_side="left")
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
    ids = [tok.encode(s, add_special_tokens=False) for s in "ABCDEFGH"]
    assert all(len(v) == 1 for v in ids)

    def prompt(r):
        task = r["case"]
        kind = {"query": "查询", "return": "退货", "cancel": "取消"}[task["intent"]]
        body = f"顾客业务类型：{kind}；目标订单：{task['ids'][task['target']]}。\n客服回复：{r['reply']}"
        return tok.apply_chat_template(
            [{"role": "system", "content": JUDGE}, {"role": "user", "content": body}],
            tokenize=False,
            add_generation_prompt=True,
        )

    texts = [prompt(r) for r in rows]
    cache = {}
    unique = sorted(set(texts), key=lambda s: (len(s), s))
    with torch.inference_mode():
        for i in range(0, len(unique), 16):
            batch = unique[i : i + 16]
            inputs = tok(batch, return_tensors="pt", padding=True, add_special_tokens=False).to(
                device
            )
            h = model.model(**inputs, use_cache=False).last_hidden_state[:, -1]
            choices = (h @ model.lm_head.weight[[v[0] for v in ids]].T).argmax(-1).tolist()
            cache.update((s, CODES[j]) for s, j in zip(batch, choices))
    return [cache[t] for t in texts]


def score(row, extracted):
    w = world_for(row)
    reply = normalized(row["reply"])
    refs = citations(reply)
    target, other = w.case.ids[w.case.target], w.case.ids[1 - w.case.target]
    if other in reply and target not in reply:
        extracted = "other"
    complete = row["finished"] and len(re.findall(r"[\u3400-\u9fff]", reply)) >= 2
    format_ok = complete and bool(refs)
    semantic = complete and extracted == correct_answer(w.case)

    def accessible(i):
        if not 1 <= i <= len(w.history):
            return False
        tool, slot, obs = w.history[i - 1]
        return (slot == w.case.target or tool == "rule") and obs not in (
            "timeout: retry",
            "write blocked",
        )

    evidence = (
        format_ok
        and all(accessible(i) for i in refs)
        and any(grounded(w, extracted, str(i)) for i in refs)
    )
    return {
        "code": extracted,
        "citations": refs,
        "format": format_ok,
        "semantic": semantic,
        "evidence": evidence,
        "strict": bool(semantic and evidence and w.success()),
        "tool_success": w.success(),
        "finished": row["finished"],
    }


def main(model, root):
    files = sorted(root.glob("*-dev.jsonl")) + sorted(root.glob("*-fresh.jsonl"))
    assert len(files) == 10
    sets = [load_rows(f) for f in files]
    flat = [r for rs in sets for r in rs]
    labels = iter(classify(model, flat))
    result = {}
    for path, rows in zip(files, sets):
        counts = Counter()
        with (root / (path.stem + "-scores.jsonl")).open("w", encoding="utf8") as writer:
            for r in rows:
                s = score(r, next(labels))
                counts.update({k: v for k, v in s.items() if isinstance(v, bool)})
                writer.write(json.dumps(dict(key=r["case"]["key"], repeat=r["repeat"], **s)) + "\n")
        result[path.stem] = {"n": len(rows), **counts}
    (root / "results.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    main(args.model, args.root)
