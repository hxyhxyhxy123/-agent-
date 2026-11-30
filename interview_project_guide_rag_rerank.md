# 电商 Multi-Agent 项目面试说明文档（RAG + Rerank 版本）

> 说明：本文按“面试表达 + 生产化优化方案”的口径整理。当前代码支持 Milvus 召回、SQLite 降级检索和离线评测；文中的 Query Rewrite 与独立 Rerank 精排属于扩展设计，未接入当前检索链路，历史评测也未使用 Rerank。

## 1. 项目一句话介绍

这个项目是一个面向电商客服和商家运营的 Multi-Agent 系统，支持 C 端顾客助手和 B 端商家后台两个场景。

C 端主要处理订单查询、售后咨询、商品推荐、客服规则问答；B 端主要处理销售趋势、品类分析、支付分析、用户画像、运营周报和异常检测。系统后端基于 Python 和 FastAPI，Agent 编排使用 LangGraph，结构化业务数据存储在 SQLite，非结构化知识通过 Milvus 向量库做 RAG 检索，并在向量召回后增加 Rerank 精排，最后通过 SSE 流式返回执行过程和回答。

## 2. 技术栈

核心技术栈：

- 后端：Python、FastAPI、Pydantic、asyncio、sse-starlette
- Agent：LangGraph、LangChain Tools、Function Calling、ReAct、A2A 协作
- RAG：Milvus、Embedding、Query Rewrite、Rerank、Top-K 证据注入、SQLite fallback
- 数据库：SQLite，WAL 模式
- 模型服务：DashScope / Qwen，OpenAI 兼容接口
- 评测：Router accuracy、RAG Recall@K、Precision@K、MRR、Tool success rate、A2A peer valid rate、E2E grounded proxy
- 前端：原生 HTML/CSS/JS，SSE 展示 Agent trace

当前项目没有实际使用 Redis 和 MySQL。SQLite 主要用于本地可运行、轻量化部署和演示验证。如果生产化，可以将业务数据和会话数据迁移到 MySQL，将热点状态、会话缓存、工具结果缓存、限流和任务状态放到 Redis。

## 3. 整体架构

系统可以分为 6 层：

1. 用户交互层  
   C 端顾客页面和 B 端商家后台页面，支持聊天、经营分析、知识库上传和 Agent 执行过程展示。

2. FastAPI 服务层  
   提供聊天接口、知识库接口、顾客接口、商家接口、健康检查接口。聊天接口支持普通 JSON 返回，也支持 SSE 流式输出。

3. Agent 编排层  
   使用 LangGraph 构建 StateGraph，主要节点包括 `load_history -> route -> selected_agent -> persist -> END`。

4. 业务工具层  
   封装订单查询、用户画像、销售趋势、品类分析、支付分析、周报、异常检测、RAG 搜索等工具。

5. RAG 检索层  
   采用“文档切片 -> embedding -> Milvus 粗召回 -> Rerank 精排 -> Top-K 证据注入”的流程。Milvus 不可用时降级到 SQLite LIKE/短语检索。

6. 数据存储层  
   SQLite 保存订单数据、周报数据、会话消息、会话摘要、长期记忆和 RAG fallback 文档块。

## 4. 一次用户请求的完整流程

用户发起问题后，系统流程如下：

1. 前端把 `query、session_id、role、user_id` 发给 FastAPI。
2. FastAPI 进入 Supervisor 的 LangGraph workflow。
3. `load_history` 节点从 SQLite 加载 L1/L2/L3 分层上下文。
4. RouterAgent 根据用户角色和问题识别意图，输出 `intent、confidence、reasoning`。
5. Supervisor 根据 intent 路由到对应 Agent。
6. 具体 Agent 进入 ReAct 工具调用循环。
7. 如果需要结构化数据，则调用 SQL 工具。
8. 如果需要非结构化知识，则调用 RAG 检索工具，经过向量粗召回和 Rerank 精排。
9. Agent 基于工具结果和检索证据生成最终回答。
10. SSE 向前端持续推送 router、agent_start、tool_call、tool_result、answer、complete 等事件。
11. `persist` 节点把本轮问答写入 SQLite，并按需触发摘要压缩和长期记忆更新。

## 5. Agent 设计范式

项目主要使用三种 Agent 范式：

### 5.1 Supervisor + Router + Specialist Agent

Router 负责“问题该交给谁”，Supervisor 负责“任务怎么执行”。

Router 输出示例：

```json
{
  "intent": "order_query",
  "confidence": 0.92,
  "reasoning": "用户提到 7 位订单号并询问物流状态"
}
```

支持的 intent：

- `order_query`：订单查询、物流、订单状态
- `after_sales`：退换货、退款、投诉、质量问题
- `recommend`：商品推荐、选购建议
- `data_analysis`：商家侧具体数据查询
- `ops_insight`：运营洞察、周报、建议
- `anomaly`：异常检测、风险预警
- `chitchat`：闲聊或无关问题

Specialist Agent 按业务边界拆分：

- RouterAgent：意图识别
- OrderServiceAgent：订单查询
- AfterSalesAgent：售后处理
- RecommendAgent：商品推荐
- DataAnalysisAgent：经营数据分析
- OpsInsightAgent：运营洞察和周报
- AnomalyDetectionAgent：异常检测
- ChitchatAgent：兜底闲聊

### 5.2 ReAct 工具调用循环

每个专业 Agent 内部使用类似 ReAct 的循环：

1. LLM 根据问题和上下文判断是否需要工具。
2. 如果需要，生成 tool call。
3. 后端执行工具，返回 observation。
4. LLM 基于 observation 决定继续调用工具还是生成最终回答。

项目中单个 Agent 默认最大迭代次数为 5，避免反复调用工具导致死循环。

### 5.3 Function Calling / Tool Calling

工具调用是结构化的，工具有固定 name、description、参数 schema 和返回结构。Agent 不直接拼 SQL，而是调用封装好的 Python 工具函数。

工具返回建议结构：

```json
{
  "status": "ok",
  "data": {},
  "summary": "查询到订单已签收",
  "source": "orders",
  "error": null
}
```

### 5.4 A2A 多 Agent 协作

部分复杂任务需要 Agent 间协作。例如用户问“订单 3000001 收到后想退货，能不能处理”，售后 Agent 需要先委托订单 Agent 查询订单状态，再结合客服手册判断售后策略。

项目中 A2A 使用轻量委托标签：

```text
<delegate agent="order_service">查询订单 3000001 的状态和签收时间</delegate>
```

防循环机制：

- 每次请求重置 delegation stack
- 最大委托深度为 2
- 检测到 A -> B -> A 循环时终止委托

## 6. 工具系统

项目中的工具可以分为 SQL 工具、RAG 工具、周报工具和异常检测工具。

常见工具：

- `get_order`：根据订单号查询订单
- `search_orders`：按状态、用户、品类等条件查询订单
- `get_user_orders`：查询用户历史订单
- `get_user_profile`：生成用户画像
- `stats_overview`：整体订单数、营收、客单价
- `sales_trend`：按天、周、月统计销售趋势
- `category_analysis`：品类销售分析
- `payment_analysis`：支付方式分析
- `promotion_analysis`：促销效果分析
- `latest_weekly_report`：获取最新周报
- `weekly_report_supporting_orders`：获取周报依据订单
- `rag_search`：RAG 知识检索
- `list_rag_collections`：列出知识库集合
- `anomaly.detect_rule_based`：规则异常检测

工具异常处理：

- 参数校验失败：返回结构化错误
- 工具执行超时：返回超时提示
- SQL 查询为空：提示用户补充条件或说明未查到
- RAG 无召回：提示知识库暂无明确依据
- 模型服务失败：返回兜底话术或稍后重试

## 7. RAG 检索设计（采用 Rerank）

### 7.1 RAG 解决的问题

RAG 主要解决大模型无法可靠记住业务知识的问题。项目里电商客服规则、商品描述、营销话术和历史客服案例都不是模型参数内的稳定知识，需要通过外部知识库检索后再生成回答。

### 7.2 RAG 索引了哪些知识

项目里有 4 类知识库：

1. `product_descriptions` 商品描述  
   从订单表抽取唯一商品，拼成文本。内容包括商品名、品牌、品类、价格、是否热门、商品描述。用于商品推荐和商品知识问答。

2. `customer_service_manual` 客服手册  
   内容包括退货流程、退款时效、7 天无理由、生鲜售后、美妆售后、服装鞋帽退换货、物流异常、支付退款、高价值订单人工升级、投诉升级、3C 保修等。

3. `marketing_copy` 营销文案  
   内容包括 618 大促、新人首单、会员日、Apple 产品话术、美妆话术、生鲜爆款、服装鞋帽、复购召回、弃单挽回、直播话术、社群运营等。

4. `chat_history` 历史客服对话  
   内容包括退货、退款进度、生鲜变质、物流异常、美妆过敏、3C 维修、投诉升级、发票、优惠券退款、尺码换货等典型案例。

### 7.3 文档上传和切片流程

如果上传一份新的大文件，流程如下：

1. FastAPI 接收 `UploadFile`。
2. 文件保存到 `uploads` 目录。
3. 读取文本内容。
4. 调用 chunk 函数切分。
5. 每个 chunk 写入 SQLite `knowledge_chunks` 表。
6. 如果 Milvus 可用，对 chunk 生成 embedding。
7. 写入 Milvus collection。
8. 后续检索时先向量粗召回，再 rerank 精排。

项目中的切片参数：

- `max_size = 600` 字符
- `overlap = 80` 字符
- 步长为 `600 - 80 = 520`

切片策略：

1. 先按空行拆段落，尽量保留自然语义边界。
2. 多个段落合并后不超过 600 字符，则合并成一个 chunk。
3. 如果单段超过 600 字符，则按窗口硬切。
4. 硬切时保留 80 字符 overlap，避免关键信息落在边界被截断。

为什么这样设置：

- 600 字符通常能容纳一条完整客服规则或营销话术。
- 太短会导致条件和结论分离。
- 太长会引入噪声并增加 prompt token 成本。
- 80 overlap 可以保留边界上下文。

### 7.4 Embedding 和向量库设置

项目使用：

- Embedding 模型：`text-embedding-v4`
- 向量维度：`1024`
- 向量库：Milvus 2.4
- 相似度：COSINE
- 默认最终注入：Top-4

如果更换 embedding 模型，需要注意：

- 新模型维度可能变化
- Milvus collection 的 dimension 需要重建
- 历史文档需要重新 embedding
- 评测集需要重新跑，避免指标不可比

### 7.5 Rerank 完整流程

采用 Rerank 后，RAG 不再是“Milvus 直接 Top-4 返回”，而是两阶段检索：

第一阶段：粗召回

1. 用户 query 经过必要的 Query Rewrite。
2. 对 query 生成 embedding。
3. 在 Milvus 里召回 Top-20 或 Top-50 候选 chunk。
4. 这一阶段目标是高召回，宁可多召回一些候选。

第二阶段：Rerank 精排

1. 把 query 和每个候选 chunk 组成 pair。
2. 输入 reranker 模型。
3. reranker 输出相关性分数。
4. 按分数重新排序。
5. 取精排后的 Top-4 作为最终上下文。

伪代码：

```python
candidates = milvus.search(query_embedding, top_k=20)

pairs = [(query, item["content"]) for item in candidates]
scores = reranker.predict(pairs)

ranked = sorted(
    zip(candidates, scores),
    key=lambda x: x[1],
    reverse=True
)

final_chunks = ranked[:4]
```

可以选择的 reranker：

- `bge-reranker-base`
- `bge-reranker-large`
- `bge-reranker-v2-m3`
- `jina-reranker`
- Cohere Rerank API
- 自建 cross-encoder reranker

Rerank 的作用：

- 提高 MRR
- 提高 Precision@K
- 把证据更完整的 chunk 排到前面
- 减少不相关 chunk 干扰生成

Rerank 的局限：

- 如果粗召回 Top-20 里没有正确证据，rerank 也无法补救。
- Rerank 会增加推理延迟。
- 需要批量推理、缓存高频 query、控制候选数量来优化性能。

### 7.6 Query Rewrite

Query Rewrite 主要处理口语化、指代、省略问题。例如：

- “钱一直没到账”改写为“退款多久到账，微信支付宝和银行卡退款时效”
- “水果坏了怎么办”改写为“生鲜商品变质售后退款规则”
- “这个还能退吗”结合 L1 上下文补全为“订单 3000001 是否满足退货条件”

需要注意：

- Query Rewrite 不能随意改变用户意图。
- 对订单号、商品 ID、金额等精确字段不能改写。
- 如果改写置信度低，可以保留原 query 和 rewrite query 同时检索。

### 7.7 SQLite fallback

Milvus 不可用时，系统降级到 SQLite `knowledge_chunks` 表。

SQLite fallback 不是严格语义检索，而是关键词/短语检索：

- 按 query 分词或短语拆分
- 中文短 query 做 bigram
- 使用 `LIKE` 查询候选 chunk
- 根据关键词命中数排序

fallback 的目标不是效果最优，而是保证系统离线可用。

## 8. RAG 评测方式

项目里评测的是检索质量，主要指标为 strict Recall@K、Precision@K、MRR 和 noise rejection rate。

### 8.1 Recall@K

Recall@K 表示正确证据是否出现在 Top-K 结果中。

公式：

```text
Recall@K = 命中问题数 / 总问题数
```

项目口径：

如果 Top-4 中至少有一个 chunk 包含完整证据组，就算命中。

### 8.2 Precision@K

Precision@K 表示 Top-K 里有多少结果是相关的。

公式：

```text
Precision@K = Top-K 中相关 chunk 数 / Top-K 返回 chunk 数
```

### 8.3 MRR

MRR 表示第一个正确结果排得多靠前。

公式：

```text
MRR = mean(1 / rank)
```

如果正确 chunk 排第 1，得 1；排第 2，得 1/2；没命中得 0。

### 8.4 Noise Rejection Rate

用于评估无关问题是否会泄漏业务知识。例如用户问天气、Python 编程，如果系统召回了退款、物流、营销话术，就说明知识库误召回。

### 8.5 项目评测结果

项目固定评测集结果：

- RAG strict Recall@4：85.71%
- Precision@4：46.43%
- MRR：0.7738
- Noise rejection rate：100%

这些指标说明：

- Top-4 能召回大多数正确证据。
- Precision 还有提升空间，说明 Top-4 中存在冗余或弱相关片段。
- 引入 Rerank 后，预期最明显提升的是 MRR 和 Precision@4。

### 8.6 Top-K 如何调参

项目默认最终注入 Top-4。

选择 Top-4 的原因：

- Top-1/Top-2 容易漏证据。
- Top-8/Top-10 容易带入噪声，增加 token 成本。
- Top-4 在召回效果和上下文噪声之间比较平衡。

采用 Rerank 后推荐策略：

- Milvus 粗召回 Top-20 或 Top-50
- Rerank 精排
- 最终取 Top-4 注入 prompt

调参方式：

```text
粗召回 K = 10 / 20 / 50
最终 K = 2 / 4 / 6 / 8
对比 Recall、Precision、MRR、延迟、token 成本
```

## 9. 上下文工程和记忆处理

项目不是简单取最近 N 轮，而是使用 L1/L2/L3 分层记忆。

### 9.1 为什么要做分层记忆

多轮 Agent 对话会遇到几个问题：

- 历史消息过长，超过模型上下文窗口
- 旧消息全部保留会干扰当前问题
- 订单号、用户诉求、已确认结论容易丢失
- 服务重启后会话需要恢复
- 多 Agent 需要共享同一套上下文

### 9.2 L1 工作记忆

L1 是最近原文对话。

配置：

- 存储表：`chat_messages`
- token 预算：1500 tokens
- 最大消息数：8 条

作用：

- 保留当前问题细节
- 解决“这个”“刚才那个订单”等指代问题
- 保留最近工具结果相关上下文

### 9.3 L2 会话摘要

L2 是当前 session 的滚动摘要。

配置：

- 存储表：`chat_summaries`
- 摘要触发阈值：1500 tokens
- 摘要上限：400 tokens
- 至少保留最近 4 条原文

摘要内容：

- 用户身份和角色
- 关键订单号
- 已查询订单状态
- 用户诉求
- 已给出结论
- 未解决事项
- 是否需要人工介入

摘要优先使用 LLM，失败时降级为抽取式摘要。

### 9.4 L3 长期记忆

L3 是跨会话用户画像。

配置：

- 存储表：`user_memory`
- 按 `user_id` 存储
- 注入预算：300 tokens

内容：

- 用户历史关注意图
- 最近一次诉求
- 累计交互次数
- 稳定偏好或画像信息

### 9.5 上下文组装流程

每轮请求开始：

1. 根据 `session_id` 和 `user_id` 加载上下文。
2. 读取 L1 未摘要原文。
3. 读取 L2 会话摘要。
4. 读取 L3 用户画像。
5. 按 token 预算裁剪。
6. 注入 Agent prompt。

每轮请求结束：

1. 写入用户问题。
2. 写入助手回答。
3. 更新 session 活跃时间。
4. 如果超过阈值，压缩旧消息到 L2。
5. 如果有 user_id，更新 L3。

### 9.6 摘要失真怎么处理

策略：

- 最近 4 条原文不压缩
- 订单号、金额、状态等关键字段尽量原样保留
- 摘要只记录稳定事实
- 摘要失败不影响主流程
- 如果摘要和实时工具结果冲突，以工具查询结果为准

## 10. 数据库和 SQL

项目实际使用 SQLite，没有使用 MySQL。

### 10.1 SQLite 的作用

SQLite 保存：

- `orders`：订单数据
- `weekly_report`：周报聚合数据
- `chat_sessions`：会话基础信息
- `chat_messages`：原始对话消息
- `chat_summaries`：会话摘要
- `user_memory`：长期记忆
- `knowledge_chunks`：RAG fallback 文档块

SQLite 开启 WAL 模式，提高读写并发能力。

### 10.2 orders 表主要字段

订单表包括：

- `order_id`
- `user_id`
- `product_id`
- `order_time`
- `quantity`
- `amount`
- `payment_method`
- `promotion_type`
- `order_status`
- `shipping_city`
- `fulfillment_time`
- `gender`
- `age`
- `user_province`
- `product_name`
- `brand`
- `category`
- `price`
- `is_hot`
- `description`

### 10.3 索引设计

常用索引：

- `idx_orders_user`
- `idx_orders_status`
- `idx_orders_time`
- `idx_orders_category`
- `idx_orders_brand`
- `idx_orders_city`
- `idx_chatmsg_session`
- `idx_chunks_coll`

### 10.4 常见 SQL

订单查询：

```sql
SELECT *
FROM orders
WHERE order_id = ?;
```

用户最近订单：

```sql
SELECT *
FROM orders
WHERE user_id = ?
ORDER BY order_time DESC
LIMIT 10;
```

品类销售分析：

```sql
SELECT category,
       COUNT(*) AS order_count,
       SUM(amount) AS total_amount
FROM orders
GROUP BY category
ORDER BY total_amount DESC;
```

支付方式分析：

```sql
SELECT payment_method,
       COUNT(*) AS order_count,
       SUM(amount) AS total_amount
FROM orders
GROUP BY payment_method;
```

销售趋势：

```sql
SELECT substr(order_time, 1, 7) AS month,
       COUNT(*) AS order_count,
       SUM(amount) AS total_amount
FROM orders
GROUP BY month
ORDER BY month;
```

### 10.5 SQL 注入防护

项目中 Agent 不直接拼 SQL，而是调用封装好的 repository 或 tool。用户输入作为参数传入 SQL：

```sql
WHERE order_id = ?
```

这样避免模型把用户输入拼接成任意 SQL。

### 10.6 如果生产化为什么换 MySQL

SQLite 适合本地演示、读多写少、中小规模数据。生产环境中，如果并发写入、权限管理、备份恢复、事务一致性要求提高，应该迁移到 MySQL 或 PostgreSQL。

MySQL 可以承载：

- 订单业务数据
- 用户信息
- 会话记录
- 工具调用日志
- 权限和审计数据

## 11. Redis 和 MySQL 使用情况

当前项目没有实际使用 Redis 和 MySQL。

面试口径：

> 当前项目为了保证本地可运行和部署简单，使用 SQLite 保存业务数据、会话记忆和 RAG 降级索引，使用 Milvus 做向量检索，没有实际接入 Redis 和 MySQL。如果生产化，我会用 MySQL 替换 SQLite 存储核心业务数据，用 Redis 做会话缓存、热点数据缓存、工具调用结果缓存、任务状态管理和限流。

Redis 可用于：

- 缓存最近对话
- 缓存 Router 结果
- 缓存用户画像
- 缓存高频经营指标
- 缓存工具查询结果
- SSE 长任务状态
- 限流和防刷

## 12. FastAPI 和 SSE

FastAPI 负责：

- 聊天接口
- SSE 流式聊天接口
- 知识库上传接口
- 知识库检索接口
- 顾客端接口
- 商家端接口
- 健康检查接口

为什么用 SSE：

- 大模型输出适合服务端向客户端单向推送
- 协议简单
- 浏览器原生支持
- 比 WebSocket 更轻量

SSE 推送事件：

- router
- agent_start
- tool_call
- tool_result
- agent_call
- agent_response
- answer
- complete
- error

如果工具是同步查询，项目里会用 `asyncio.to_thread` 放到线程池执行，避免阻塞 FastAPI 的异步事件循环。

## 13. 监控和评测

项目内置评测脚本，评估 Router、RAG、工具、A2A 和端到端回答。

### 13.1 Router 评测

Router 使用固定小样本回归集。

指标：

- accuracy
- latency avg / p50 / p95 / max

当前 fallback smoke test 为 10/10，但不能说成线上泛化准确率。

### 13.2 RAG 评测

指标：

- strict Recall@K
- Precision@K
- MRR
- noise rejection rate

### 13.3 工具评测

指标：

- tool success rate
- tool latency
- p50
- p95
- max latency

当前工具评测覆盖：

- 订单查询
- 状态搜索
- 用户画像
- 销售概览
- 月度趋势
- 品类分析
- 支付分析
- 促销分析
- 周报
- 异常检测

### 13.4 A2A 评测

检查：

- Agent peer 是否注册
- 是否不会委托给自己
- delegate 标签是否能解析

### 13.5 E2E grounded proxy

端到端评测会检查：

- intent 是否正确
- 是否调用预期工具
- 是否产生预期 A2A
- 回答是否包含关键事实
- 是否出现无依据回答

## 14. Linux 常用命令

### 14.1 top 命令

`top` 用于实时查看系统负载、CPU、内存和进程状态。

常用：

```bash
top
top -p 12345
top -H -p 12345
```

关注字段：

- load average
- CPU user/system/idle/iowait
- Mem
- Swap
- PID
- %CPU
- %MEM
- RES
- TIME+
- COMMAND

快捷键：

- `P` 按 CPU 排序
- `M` 按内存排序
- `c` 显示完整命令
- `1` 展示每个 CPU 核心
- `k` kill 进程
- `q` 退出

### 14.2 常用排查命令

查看进程：

```bash
ps -ef | grep python
```

查看端口：

```bash
lsof -i:9900
ss -lntp
```

查看日志：

```bash
tail -f app.log
tail -n 200 app.log
grep "ERROR" app.log
```

查看磁盘：

```bash
df -h
du -sh *
```

查看内存：

```bash
free -h
vmstat 1
```

接口检查：

```bash
curl http://127.0.0.1:9900/api/health
```

后台运行：

```bash
nohup python app.py > app.log 2>&1 &
```

## 15. 进程和线程

进程是资源分配的基本单位，线程是 CPU 调度的基本单位。

进程特点：

- 独立地址空间
- 创建和切换成本较高
- 进程间通信需要 IPC、管道、socket、共享内存等
- 一个进程崩溃通常不影响其他进程

线程特点：

- 同一进程内线程共享内存
- 创建和切换成本较低
- 线程间通信方便
- 一个线程异常可能影响整个进程

Python 中：

- I/O 密集型任务适合多线程或 asyncio
- CPU 密集型任务适合多进程或底层 C/CUDA 加速
- 由于 GIL，多线程不适合纯 Python CPU 密集并行计算

结合项目：

> 项目里 FastAPI 是异步服务，但部分工具是同步 SQLite/RAG 查询，所以使用 `asyncio.to_thread` 将同步工具调用放进线程池，避免阻塞 SSE 事件循环。

## 16. 面试高频问题和推荐回答

### 16.1 你这个项目整体架构是什么？

推荐回答：

> 系统分为 FastAPI 服务层、LangGraph Agent 编排层、工具层、RAG 检索层和 SQLite/Milvus 数据层。用户问题进入后先加载会话上下文，再由 Router 识别意图，Supervisor 分发到对应专业 Agent。Agent 根据需要调用 SQL 工具或 RAG 工具，RAG 采用 Milvus 向量粗召回、Rerank 精排、Top-4 证据注入，最后通过 SSE 流式返回。

### 16.2 为什么用多 Agent？

推荐回答：

> 单 Agent 挂太多工具时，Prompt 会很长，工具选择也容易混乱。多 Agent 按业务边界拆分，每个 Agent 的工具权限、上下文和输出格式更清晰，也方便排查问题。但多 Agent 会增加延迟，所以简单问题直接单 Agent 处理，复杂问题才由 Supervisor 协调。

### 16.3 Router 和 Supervisor 的区别？

推荐回答：

> Router 解决“去哪儿”的问题，判断用户问题属于订单、售后、推荐、数据分析、运营洞察还是异常检测。Supervisor 解决“怎么执行”的问题，决定调用哪个 Agent、是否需要多 Agent 协作、什么时候持久化和结束。

### 16.4 RAG 为什么要加 Rerank？

推荐回答：

> 向量检索更偏召回，可能召回语义相似但证据不完整的 chunk。Rerank 会对 query 和候选 chunk 做交叉匹配打分，把真正包含完整证据的 chunk 排到前面。它通常能提升 MRR 和 Precision@K，减少无关片段干扰生成。

### 16.5 Rerank 放在什么位置？

推荐回答：

> 放在向量召回之后、生成回答之前。先用 Milvus 召回 Top-20，再用 cross-encoder reranker 重排，最后取 Top-4 注入 prompt。

### 16.6 RAG 评测怎么做？

推荐回答：

> 项目用固定评测集，每个 case 定义 query、collection 和完整证据组。只有召回 chunk 同时包含要求的证据组，才算相关。然后计算 Recall@4、Precision@4 和 MRR。当前 Recall@4 是 85.71%，MRR 是 0.7738。

### 16.7 上下文怎么处理？

推荐回答：

> 使用 L1/L2/L3 分层记忆。L1 是最近原文，L2 是会话滚动摘要，L3 是跨会话用户画像。每轮开始时加载并按 token 预算裁剪，每轮结束后追加写入消息，并按需压缩旧消息和更新长期记忆。

### 16.8 SQLite 和 MySQL/Redis 怎么看？

推荐回答：

> 当前项目为了本地可运行和部署简单使用 SQLite，没有实际使用 MySQL 和 Redis。生产化时可以用 MySQL 存核心业务数据和会话数据，用 Redis 做热点缓存、会话缓存、工具结果缓存、任务状态和限流。

### 16.9 如果 Milvus 挂了怎么办？

推荐回答：

> 系统会降级到 SQLite 的 `knowledge_chunks` 表，使用关键词、短语和中文 bigram 做 fallback 检索。效果不如语义检索，但可以保证系统可用。

### 16.10 如果 Agent 调错工具怎么办？

推荐回答：

> 工具调用有结构化 schema、参数校验和工具权限边界。Router 有 confidence 和 fallback。工具结果如果为空或不匹配，Agent 会提示用户补充信息或重新路由。高风险操作不直接执行写操作，需要人工确认。

## 17. 项目不足和优化方向

当前不足：

- SQLite 适合本地演示，生产并发能力有限
- 当前 RAG 数据规模不大，评测集还可以扩充
- Rerank 会增加延迟，需要性能优化
- Router 小样本准确率不能代表线上泛化
- 医疗/客服等高风险场景需要更严格安全策略和人工审核

优化方向：

- SQLite 迁移 MySQL/PostgreSQL
- Redis 做热点缓存和任务状态
- RAG 使用 Top-20 粗召回 + rerank 精排
- 扩充 RAG 评测集和负样本
- 增加 LLM-as-judge 和人工评估
- 接入 LangGraph checkpoint，实现长任务中断恢复
- 增加权限控制和审计日志
- 对工具调用、模型调用、RAG 召回做全链路 trace

## 18. 最终面试总结口径

可以用下面这段作为最后总结：

> 这个项目本质上是把 Python 后端、LangGraph 多 Agent 编排、业务 SQL 工具、RAG 检索和会话记忆结合起来，解决电商客服和商家运营里的真实数据问答问题。  
> 用户请求进入 FastAPI 后，先加载 L1/L2/L3 上下文，再由 Router 判断意图，Supervisor 调度专业 Agent。Agent 内部采用 ReAct 和 Function Calling 调用 SQL 工具或 RAG 工具。RAG 采用 Milvus 向量粗召回、Rerank 精排、Top-4 证据注入，并用 Recall@4、Precision@4、MRR 做检索评估。  
> 数据层当前使用 SQLite 和 Milvus，SQLite 负责订单、会话、记忆和 fallback 检索，Milvus 负责向量召回。项目也考虑了异常兜底，比如 Milvus 不可用降级 SQLite、模型超时返回错误事件、工具失败返回结构化错误、长会话通过摘要压缩控制 token。整体目标是让大模型不是凭空回答，而是基于真实业务数据和可追溯知识生成结果。
