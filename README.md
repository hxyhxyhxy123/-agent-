# SuperBiz Multi-Agent 电商运营与客服系统

> C 端顾客 + B 端商家双视角的多 Agent 体系。公开仓库提供源码、项目文档和合成演示数据。

## V3 混合架构与验收

V3 工作台由 FastAPI / LangGraph 编排，Java 21 / Spring Boot 提供带身份校验的订单、库存和售后工具。MySQL 保存工单和审计记录，Redis Streams 投递通知。新版训练用 Qwen2.5-0.5B-Instruct 在模拟器内连续选工具、执行并接收反馈。单卡 RTX 5090 完成三组 LoRA SFT 与多轮 GRPO 对照，适配器另有断点续训验证。


[1.5B 完整中文答复与证据复核](docs/evidence/retail-full-reply/RESULTS.md)

[1.5B 三种子复跑与 Fresh200 失败归因](docs/evidence/retail-qwen15/RESULTS.md)

[两阶段 Agent RL 实测与 Dev64 / Test64 分项结果](docs/evidence/retail-dev64/RESULTS.md)

- [源码借鉴、运行步骤、评测结果与投递方向](docs/V3-源码融合与验收.md)
- [五服务 Docker Compose](compose.v3.yml) · [原生集成验证](scripts/verify_native_stack.py) · [多轮训练与复现](ai-training/multiturn/README.md) · [三种子评测报告](docs/evidence/multiturn/summary.json)

下面的命令运行原有 SQLite 单机演示。V3 混合架构请使用上方运行步骤。

## 售后申请与本地复现

顾客端和商家端均可进入 `/returns`。聊天 Agent 提供订单与政策咨询，实际工单由顾客确认后进入审核队列。运行时把专家节点的工具进度直接送到 SSE；每次聊天请求附带运行编号、顺序号与累计耗时。售后工单另有持久化编号，供重新登录后查询状态转移。

在仓库根目录运行以下 PowerShell 命令。首次运行时将公开样例作为数据源。

```powershell
uv sync --frozen --extra dev
if (!(Test-Path data/order.csv)) { Copy-Item data/order.example.csv data/order.csv }
uv run python -m scripts.issue_return_token customer 103018
uv run python -m scripts.issue_return_token reviewer support-1
uv run uvicorn app.main:app --host 127.0.0.1 --port 9900
```

用各自凭证在两个窗口打开 http://127.0.0.1:9900/returns 。顾客用订单 `3000001` 核对并确认申请。审核员在队列中处理后，顾客刷新可见同一工单的最终状态。凭证摘要、订单归属、确认与审核在服务端校验；数据库事务同时提交状态和事件。当前受理规则为“已签收订单可提交人工审核”，每订单一笔申请，审核通过后由人工继续履约。原有订单浏览、聊天和商家分析沿用本地演示身份；整套服务适用于受控演示环境。

### 实验与验收

```powershell
uv run python -m pytest tests -q
uv run python -m scripts.test_memory_service
uv run python -m scripts.check_mcp_server
uv run python -m scripts.evaluate_metrics --compare-sqlite --output reports/returns-release.json
uv run python -m scripts.benchmark_orders --count 380000
uv run python -m scripts.compare_after_sales
```

- **检索实验**使用公开样例及内置知识库，13 条固定正例加 1 条动态商品用例。相同证据判分下，LIKE 和 FTS5/BM25 的 Top-4 命中率均为 12/14，MRR 分别为 0.7857 和 0.8214；另有 2 条负例。报告含逐题首次命中排名。数据、模型和评测集变化后请重新测量。
- **容量实验**在临时数据库中从 6 条公开模板确定性扩展出 380,000 个唯一合成订单，分 1,000 条批写入，按周汇总并核对行数和金额。此次生成 53 份周报。报表耗时覆盖初始化、导入和汇总；原始私有数据及真实用户流量另计。
- **编排实验**支持 `AFTER_SALES_STRATEGY=delegate|direct|react`。默认保留订单 Agent 委托，另外两组分别由售后节点预取订单工具、由单 Agent 自主选工具。`scripts.compare_after_sales` 默认只列任务；配置 DashScope 凭证后加 `--live --repeats 3` 才执行计费实验。它使用临时数据库、相同的四条合成只读咨询任务与答案关键词代理判分，输出每次调用耗时、外层工具调用、委托次数和模型返回的 token 统计。这个小样本只用于机制回归。
- **部署检查**用 `/ready` 验证业务表可读，返回 Milvus 连接状态对应的检索后端。Compose 默认仅监听本机端口；已有库会在启动时补齐新表并回填全文索引。

## 一、设计参考

借鉴以下成熟项目的架构模式：

| 项目 | 借鉴点 |
|------|--------|
| **NVIDIA Retail Agentic Commerce** | Supervisor + Specialist 模式，每个 Agent 是独立可审计单元；流式 reasoning trace |
| **京东商家智能助手** | 意图路由优先、共享 Memory、B 端商家视角，工具调用强制归因 |
| **DualAgent-Rec** | 推荐场景的「理解 Agent + 生成 Agent」双智能体，避免单 LLM 推荐质量飘忽 |
| **Spring AI Alibaba Multi-Agent** | Plan-Execute-Reflect 三段式，每步可审计、可回放 |

## 二、架构

```
用户输入 (C 端顾客 / B 端商家)
   │
   ▼
[RouterAgent] ──意图分类──▶ [Supervisor (LangGraph)]
                                    │
        ┌───────────────────────────┼─────────────────────────┐
        ▼ (C 端)                    ▼ (双端)                  ▼ (B 端)
   AfterSalesAgent           OrderServiceAgent          DataAnalysisAgent
   RecommendAgent                                       OpsInsightAgent
     ├ Understand                                       AnomalyDetectionAgent
     └ Generate
        │                            │                          │
        └────────────┬───────────────┴────────────┬─────────────┘
                     ▼                            ▼
              [Tools 共享层]                [Services 共享层]
              SQL Tools (orders)           RAG (Milvus + SQLite)
              RAG Tools (Milvus)           Session Service
              MCP Server (stdio)           Product Indexer
```

### 7 个 Agent 职责

| Agent | 角色 | 工具 | 用途 |
|-------|------|------|------|
| RouterAgent | 双端 | （无）纯 LLM 分类 | 意图判定、路由分发 |
| OrderServiceAgent | 双端 | get_order/search_orders/user_orders | 订单查询与物流状态 |
| AfterSalesAgent | C 端 | 订单工具 + 客服手册 RAG | 退换货、退款、投诉处理 |
| RecommendAgent | C 端 | 用户画像 + 商品描述 RAG | DualAgent-Rec 双智能体推荐 |
| DataAnalysisAgent | B 端 | stats/trend/category/payment/promotion | 数据分析与业务结论 |
| OpsInsightAgent | B 端 | 周报工具 + 趋势工具 | 自动撰写周报、给运营建议 |
| AnomalyDetectionAgent | B 端 | 规则 + LLM 混合 | 退单异常、品类风险、集中度告警 |

## 三、数据层

启动时默认从 `data/order.csv` 导入最多 5000 笔订单，`ORDER_IMPORT_LIMIT=0` 可全量导入空库。公开仓库不分发原始订单、周报表格、运行数据库或上传文件；可以使用 `data/order.example.csv`，也可以提供同格式且有权使用的本地数据。合成样例不用于复现原数据上的历史评估结果。

| 表 | 来源 | 用途 |
|----|------|------|
| `orders` | order.csv 直接导入 | 所有 SQL 工具的数据源 |
| `weekly_report` | 从 orders 自动聚合 | OpsInsightAgent 周报 |
| `chat_sessions` | 系统运行时生成 | 会话状态持久化 |
| `knowledge_chunks` | RAG 索引（兜底） | Milvus 不可用时的词法检索 |

### 向量库（Milvus）

- `product_descriptions` — 从 order.csv 自动抽取唯一商品描述
- `customer_service_manual` — 客服指导手册（内建预设 + 可上传）
- `marketing_copy` — 营销文案
- `chat_history` — 历史对话

**降级策略**：Milvus 不可用时自动回退到 SQLite FTS5/BM25 词法检索；SQLite 编译时缺少 FTS5 则使用 LIKE。

## 三点五、分层记忆（Layered Memory）

多轮对话的上下文/记忆由 `app/services/memory_service.py` 统一治理，分三层：

| 层 | 名称 | 存储 | 作用 |
|----|------|------|------|
| **L1** | 工作记忆 | `chat_messages`（追加式行表） | 最近原文对话，进 LLM 前按 **token 预算 + 轮数** 双重裁剪 |
| **L2** | 会话摘要 | `chat_summaries` | 超出 L1 预算的旧对话，**滚动压缩**成摘要（LLM，失败降级为抽取式） |
| **L3** | 长期记忆 | `user_memory` | 按 `user_id` 持久化的画像/事实，**跨会话**注入 |

设计要点：

- **token 预算而非条数**：`app/core/token_counter.py` 基于 tiktoken 统计（缺失时字符级降级），按 `memory_l1_token_budget` 动态裁剪，避免长消息撑爆窗口、短消息浪费额度。
- **滚动压缩不丢主干**：超阈值时把较旧对话压成摘要并标记 `summarized=1`，保留订单号/诉求/结论；至少保留最近 `memory_recent_raw_keep` 条原文。
- **全链路可降级**：无 API Key / 离线时摘要自动退回抽取式压缩，`record_turn` 内所有失败均被捕获，绝不影响主对话。
- **追加式存储**：取代原先重写整段 `context_json` 的 O(n) 写放大，行表按 `session_id` 建索引、`LIMIT n` 取最近。
- **向后兼容**：启动时 `_migrate_chat_history` 自动把旧 `context_json.history` 回填进行表，幂等可回滚。

相关配置见 `app/config.py` 的「分层记忆」段；单测 `python scripts/test_memory_service.py`。

## 四、项目结构

```
superbiz-agent/
├── app/
│   ├── main.py                    # FastAPI 入口
│   ├── config.py                  # 配置（pydantic-settings）
│   ├── core/
│   │   ├── llm_factory.py         # ChatOpenAI（DashScope 兼容）
│   │   └── milvus_client.py       # Milvus 连接（可选）
│   ├── db/
│   │   ├── connection.py / schema.py / seed.py
│   │   └── repositories.py        # OrderRepository + WeeklyReportRepository
│   ├── services/
│   │   ├── rag_service.py         # 统一 RAG（Milvus + SQLite 双模）
│   │   ├── session_service.py     # 会话状态
│   │   └── product_indexer.py     # 商品描述自动索引
│   ├── tools/
│   │   ├── sql_tools.py           # 9 个 SQL 工具
│   │   └── rag_tools.py           # 4 个 RAG 工具
│   ├── mcp/
│   │   └── server.py              # 标准 MCP stdio Server（订单/经营分析/RAG 工具）
│   ├── agents/
│   │   ├── base.py                # BaseAgent + 流式 trace
│   │   ├── router.py              # RouterAgent
│   │   ├── order_service.py       # OrderServiceAgent
│   │   ├── after_sales.py         # AfterSalesAgent
│   │   ├── recommend.py           # DualAgent-Rec (Understand + Generate)
│   │   ├── data_analysis.py
│   │   ├── ops_insight.py
│   │   ├── anomaly.py
│   │   ├── chitchat.py
│   │   ├── supervisor.py          # 原手写版多 Agent 编排（保留用于对照）
│   │   └── supervisor_langgraph.py # 当前启用的 LangGraph StateGraph 编排
│   ├── api/
│   │   ├── chat.py                # /api/chat/stream 统一入口
│   │   ├── customer.py            # C 端 API
│   │   ├── merchant.py            # B 端 API
│   │   ├── knowledge.py           # 知识库上传/检索
│   │   └── health.py
│   └── models/chat.py
├── static/
│   ├── index.html / customer.js / customer.css   # C 端
│   ├── admin.html / admin.js / admin.css         # B 端
│   └── styles.css
├── data/
│   ├── order.example.csv          # 版本库内的合成样例
│   ├── order.csv                  # 本地导入文件（不提交）
│   └── db/ecommerce.db            # 自动生成
├── uploads/                       # 知识库上传目录
├── pyproject.toml
├── Dockerfile
├── docker-compose.yml
├── Makefile
└── README.md
```

## 五、快速启动

### 方式 1：本地开发

```bash
# 1. 安装依赖（推荐 uv）
pip install -e .

# 2. 仅在首次克隆、目标文件不存在时，创建本地配置和演示数据
cp .env.example .env
cp data/order.example.csv data/order.csv

# 3. 启动
make dev
# 或
python -m uvicorn app.main:app --reload --port 9900
```

Windows PowerShell 使用 `Copy-Item .env.example .env` 和 `Copy-Item data/order.example.csv data/order.csv`。编辑 `.env` 填入自己的 `DASHSCOPE_API_KEY` 以启用模型相关功能；SQLite 检索和离线检查不需要该密钥。已有数据库包含订单时，应用不会重复导入 CSV。

启动后：
- 顾客端：http://localhost:9900/
- 商家后台：http://localhost:9900/admin
- API 文档：http://localhost:9900/docs

### 方式 2：Docker（含 Milvus）

```bash
docker compose up -d --build
```

同样先准备 `.env` 和 `data/order.csv`。本项目是演示应用，未接入生产级身份鉴权；请只在受控环境使用，不要将服务直接暴露到公网或导入敏感数据。

## 六、特色功能

### 1. Agent 思考链可视化
顾客端聊天时，每条 AI 回复上方会展示完整的 Agent 推理过程：
```
🧭 路由判定: intent=order_query · 信心 92%
▶ 订单查询 Agent 启动
→ 调用 get_order args={"order_id":"3000001"}
✓ get_order 返回: {"order_id":"3000001",...}
```
让用户看到「AI 是怎么推理的」，这就是真正的 Agent 体验。

### 2. DualAgent-Rec 推荐
C 端首页进入时自动触发：
- **Understand Agent**：分析用户历史订单 → 偏好向量（品类/品牌/价格带/促销敏感度）
- **Generate Agent**：结合偏好 + 商品描述 RAG + 热门商品 → 生成 5 条推荐 + 个性化理由

### 3. AI 写周报
B 端「周报中心」点「让 AI 写周报」按钮，OpsInsightAgent 自动：
1. 拉最近 8 周数据
2. 对比环比变化
3. 识别亮点与待改进
4. 给出可执行的下周行动建议

### 4. 自然语言问业务数据
B 端 AI 运营助手：
- 「Apple 在哪些城市卖得最好？」
- 「上周服装品类卖多少？」
- 「为什么最近退单变多了？」

## 七、技术栈

- **后端**：FastAPI + LangChain + LangGraph + sse-starlette
- **工具协议**：MCP stdio Server + LangChain Tools
- **LLM**：阿里 DashScope（OpenAI 兼容模式，模型 qwen-max）
- **向量库**：Milvus 2.4 + langchain-milvus（可选，降级到 SQLite）
- **数据库**：SQLite（WAL 模式，分批写入，支持全量导入）
- **前端**：原生 JS + Chart.js + marked.js（无构建步骤，所见即所得）

## 八、后续可扩展

- [ ] 接入真实用户系统（替换 demo_users）
- [ ] 新增 InventoryAgent（库存管理）
- [ ] 新增 MarketingCopyAgent（营销文案生成）
- [ ] 订单异常 Plan-Execute-Reflect 三段式处置（接 Spring AI Alibaba 模式）
- [x] 将 Supervisor 编排迁移为 LangGraph StateGraph（保留原 `supervisor.py` 作为手写版对照）
- [x] 新增 MCP stdio Server，对外暴露订单、经营分析、周报依据和 RAG 检索工具
- [ ] 为 LangGraph 编排接入 checkpoint，实现长任务中断恢复和人工审核节点

## 九、MCP 工具服务

项目已提供标准 MCP stdio Server，用于把 SuperBiz 的业务工具暴露给 MCP Client / Agent Runtime。

```bash
make mcp
# 或
python -m app.mcp.server
```

当前 MCP Server 暴露 14 个工具：
- 订单与用户：`get_order`、`search_orders`、`get_user_orders`、`get_user_profile`
- 经营分析：`stats_overview`、`sales_trend`、`category_analysis`、`payment_analysis`、`promotion_analysis`
- 周报依据：`latest_weekly_report`、`list_weekly_reports`、`weekly_report_supporting_orders`
- RAG 检索：`rag_search`、`list_rag_collections`

MCP 自检：

```bash
make mcp-check
# 或
python scripts/check_mcp_server.py
```

注意：MCP stdio 的 stdout 必须只输出 JSON-RPC 消息，因此 `app.mcp.server` 会在启动时移除 Web 服务使用的 stdout 日志 sink，避免日志污染 MCP 协议流。

## 十、质量评估与性能指标

项目内置评估脚本，用于量化 Router、RAG、工具调用、A2A 协作和端到端回答质量。

### 离线评估（不依赖 LLM）

```bash
make eval
# 或
python scripts/evaluate_metrics.py
```

默认输出：
- Router smoke accuracy：小样本路由回归集准确率，不代表线上泛化准确率
- RAG strict Recall@K / Precision@K / MRR：知识库检索质量；命中必须满足用例定义的完整证据组，而不是任意关键词命中
- RAG noise rejection rate：无关问题是否泄漏业务知识片段
- Tool success rate：订单、经营分析、周报、异常检测等工具可用性
- Tool latency：工具调用平均耗时、P50、P95、最大耗时
- A2A peer valid rate：Agent 间协作注册表和委托标签解析检查
- MCP smoke test：通过 MCP Client 启动 stdio Server，验证工具列表和工具调用

### 联网评估（调用 DashScope/Qwen）

```bash
make eval-llm
# 或
python scripts/evaluate_metrics.py --router-mode llm --with-agent-e2e
```

联网模式会真实执行 Supervisor 多 Agent 链路，额外输出：
- Router LLM accuracy：LLM 意图分类准确率
- Agent E2E runtime success rate：端到端请求成功率
- Agent E2E tool call success rate：真实 Agent 流程中的工具调用命中率
- Agent E2E A2A delegate success rate：需要 A2A 的用例是否产生 `agent_call / agent_response`
- Grounded answer proxy：成功完成的回答是否满足意图、工具、A2A 和事实关键词约束
- Hallucination proxy rate：`1 - grounded answer proxy`，只在成功完成的回答中统计，不把网络错误误算为幻觉

指标口径说明：
- `Grounded answer proxy` / `Hallucination proxy rate` 是基于测试用例断言的代理指标，只能用于回归对比，不等同于真实线上幻觉率。
- `Router smoke accuracy` 是固定测试集结果，简历里应写成“小样本回归评估”，不要写成整体准确率。
- 当前 SQLite fallback 检索是关键词/短语召回，不是语义向量召回；Milvus 启用后可进一步扩展更完整的离线评测集。

每次评估会生成 JSON 报告到 `reports/eval_metrics_*.json`，可用于简历指标、面试演示和回归对比。测试用例集中维护在 `scripts/eval_cases.json`。

## 十一、项目文档

- [面试重点精讲](SuperBizAgent_面试重点精讲版.md)
- [完整知识库与面试深挖](SuperBizAgent_完整知识库与面试深挖文档.md)
- [RAG 与 Rerank 设计说明](interview_project_guide_rag_rerank.md)

文档中的 Rerank 是扩展方案，当前代码未接入独立精排模型；已有的检索评测不是 Rerank 上线效果。
