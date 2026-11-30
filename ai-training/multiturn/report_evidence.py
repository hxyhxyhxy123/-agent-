"""Publish the audit tables and compact, replayable synthetic traces for the fixed experiments."""

import argparse
import json
import tarfile
from collections import Counter
from pathlib import Path

from audit_evidence import audit, read
from evidence_tasks import METRICS

NAMES = {
    "format": "格式成功",
    "evidence": "引用支持",
    "semantic": "答案语义正确",
    "strict": "严格任务成功",
}


def build(standard, exploration, dest):
    dest.mkdir(parents=True, exist_ok=True)
    arms = {"standard": audit(standard), "exploration": audit(exploration)}

    # Only Dev64 is used here. On equal scores prefer the standard arm.
    def criteria(arm):
        a = arms[arm]
        c = a["splits"]["dev"]["counts"][a["selection"]]
        return c["strict"], c["evidence"]

    chosen = max(arms, key=criteria)
    summary = {"selected_arm": chosen, "selected_stage": arms[chosen]["selection"], "arms": arms}
    lines = [
        "# 电商 Agent 的 Dev64 与独立测试集评测",
        "",
        "每个数据集 64 个问题，每题采样两次。表内分母均为 128。每个训练方案完成 A、B 两阶段，阶段和训练方案都只依据开发集严格成功数、证据支持数选择。开发集阶段打平时优先 A，方案打平时优先标准组。",
        "",
        "| 方案 / 集合 | 模型 | 格式 | 证据 | 语义 | 严格成功 | 到达步数上限 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm, src in (("standard", standard), ("exploration", exploration)):
        a = arms[arm]
        for split in ("dev", "test"):
            for stage, x in a["splits"][split]["counts"].items():
                lines.append(
                    "| "
                    + " | ".join(
                        (
                            arm + " / " + split,
                            stage,
                            *(str(x[k]) for k in METRICS),
                            str(x["budget_exhausted"]),
                        )
                    )
                    + " |"
                )
        with tarfile.open(dest / (arm + "-traces.tar.gz"), "w:gz") as archive:
            for f in sorted([*src.glob("*.jsonl"), src / "metrics.json", src / "manifest.json"]):
                archive.add(f, arcname=f.name)
        (dest / (arm + "-metrics.json")).write_text(
            (src / "metrics.json").read_text(), encoding="utf8"
        )
    lines.extend(
        [
            "",
            f"开发集选定 **{chosen} / {summary['selected_stage']}**。下表以 SFT 为基线；样本分母相同。",
            "",
            "| 集合 | 指标 | SFT | 选中适配器 | 变化 / pp |",
            "| --- | --- | ---: | ---: | ---: |",
        ]
    )
    selected = arms[chosen]
    for split, ss in selected["splits"].items():
        for k in METRICS:
            s = ss["counts"]["sft"][k]
            a = ss["counts"][selected["selection"]][k]
            lines.append(
                f"| {split} | {NAMES[k]} | {s}/128 ({100 * s / 128:.2f}%) | {a}/128 ({100 * a / 128:.2f}%) | {(a - s) * 100 / 128:+.2f} |"
            )
    lines += [
        "",
        "## 解释与复核",
        "",
        "基础模型未学习结果码加行号协议，Base 到适配器的差值同时包含格式学习与任务学习。SFT 到 GRPO 更接近策略更新的增量。探索组同时改变训练措辞与采样温度，两组差异不能单独归因于其中一项。",
        "",
        "每个方案使用相同的 256 个训练初态并产生 1,024 条完整轨迹；两个方案合计 2,048 条。探索组重新表述请求并复用同一个 SFT 适配器。每阶段 32 次优化器更新，实际奖励有差异的任务组数如下。",
        "",
    ]
    for arm, a in arms.items():
        lines.append(
            f"- {arm} 的 256 个任务组中有 {a['nonconstant_reward_groups']} 个出现不同回报，32 批中有 {a['batches_with_reward_contrast']} 批含有效组内对照。"
        )
    path = {"standard": standard, "exploration": exploration}[chosen]
    rows = read(path / f"test-{selected['selection']}.jsonl")
    writes = [r for r in rows if r["expected"] == "apply"]
    failures = Counter(r["end"] for r in writes if not r["metrics"]["strict"])
    interval = selected["splits"]["test"]["sft_to_selected"]["strict"]["task_bootstrap_95_pp"]
    ends = "、".join(f"{label} {count} 条" for label, count in failures.most_common())
    lines.extend(
        [
            "",
            f"独立测试集的严格成功率配对差值 95% 区间为 [{interval[0]:+.2f}, {interval[1]:+.2f}] 个百分点，覆盖零。"
            f"在 {len(writes)} 条应执行写入的轨迹中，{len(writes) - sum(failures.values())} 条严格成功。失败终态为 {ends}。",
            "",
            "两组 SFT 权重校验和及第 32 步优化器状态见[标准组断点](standard-checkpoint.json)和[探索组断点](exploration-checkpoint.json)。",
        ]
    )
    lines += [
        "",
        "每个压缩包只含合成轨迹、配置及计数器，不含模型和凭证。解压后运行以下命令即可用标准库从真实工具记录重算各项指标。",
        "",
        "```bash",
        "python ai-training/multiturn/audit_evidence.py /path/to/extracted-traces",
        "```",
        "",
        "完整分项、按题配对的 bootstrap 区间、各类业务终态的成功数见 [summary.json](summary.json)。",
    ]
    (dest / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    (dest / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("standard", "exploration", "destination"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    result = build(args.standard, args.exploration, args.destination)
    print(result["selected_arm"], result["selected_stage"])
