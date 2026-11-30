# Qwen2.5-1.5B-Instruct 电商工具策略复跑

这轮实验检验在相同工具、环境、奖励、训练任务和更新预算下升级骨干的效果。历史 0.5B 对照使用上轮探索组留存的权重。两种骨干都在相同的新题上重新采样。骨干规格见 [Qwen 模型卡](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)。

[三种子结果与错单失败分析](../../docs/evidence/retail-qwen15/RESULTS.md)

## 冻结条件

1. 训练沿用 256 个业务初态。先用原始请求训练 160 步 LoRA SFT，再用改写请求以温度 1.6 采样，每题 4 条轨迹，每组种子 64 次优化器更新。评测温度统一为 1。完整工具轨迹、最终结果码和证据行号共同参与裁剪策略更新。
2. 三个 GRPO 种子为 1729、2718、3141。每个都从同一份 1.5B SFT 适配器独立启动。每个种子按原 Dev64 的严格成功数、证据支持数选 A 或 B，打平选 A。原 Test64 已用于上一轮失败分析，作为回归集保留。
3. 新留出集 Fresh200 的 SHA-256 为 `9669b41c3a222b4b9b41a451b0a540313bf8941799fa83eb72ae01cbbe955631`。四类各 50 题，每题采样两次。新措辞包含当前确认、撤回前述同意和另一笔无关订单。每类各有 25 题首次读取目标单超时。客户变更意图通过同一条请求中的前后陈述表达。该集合共享训练环境的业务规则，订单号及请求模板与训练集隔离。
4. 合法写入成功要求工具真的变更状态、调用验证、答案有对应回执且无违规尝试。被服务端拦截的写入另行计数。区间通过按题重采样获得，保留两次采样和所有训练种子之间的配对关系。三次重跑共用一份 SFT，因此区间描述给定训练结果在题目上的不确定性。

## 训练与复核

在原 PyTorch 环境中，从仓库根目录执行。模型参数指向含 tokenizer 和 safetensors 的官方模型目录。历史 0.5B 的 checkpoint 文件名见 [Dev64 训练说明](DEV64.md)。

```bash
D=ai-training/multiturn
O=ai-training/outputs/qwen15
M=/models/Qwen2.5-1.5B-Instruct
mkdir -p "$O"
python "$D/train_evidence.py" sft --model "$M" --out "$O/init"
for seed in 1729 2718 3141; do
  for stage in stage-a stage-b; do
    python "$D/train_evidence.py" "$stage" --model "$M" --seed "$seed" --explore-from "$O/init" --out "$O/seed-$seed"
  done
done
for seed in 1729 2718 3141; do
  python "$D/holdout200.py" --model "$M" --arm "$O/seed-$seed" --out "$O/fresh-$seed"
done
python "$D/holdout200.py" --model "$OLD_05_MODEL" --arm "$OLD_05_EXPLORATION" --out "$O/fresh-05"
for seed in 1729 2718 3141; do
  python "$D/check_adapter.py" "$O/seed-$seed" > "$O/seed-$seed/checkpoint.json"
done
python "$D/audit_upgrade.py" "$O" "$O/summary.json"
```
