# SuperBizAgent 完整知识库与面试深挖文档

> 代码状态：当前实现支持 Milvus 召回及 SQLite 降级；文中的 Rerank 是扩展设计，未接入当前检索链路，历史评测也未使用 Rerank。

本文是一份面向面试复习、项目答辩和技术复盘的完整知识库文档，围绕 SuperBizAgent 电商 Multi-Agent 系统展开，覆盖项目定位、系统架构、FastAPI 后端、数据库设计、RAG 检索链路、Rerank 精排、上下文记忆管理、Agent 编排、工具系统、A2A 多 Agent 协作、Docker 部署、评测指标，以及 LangChain / LangGraph / ReAct / Function Calling / SQL / Linux / 进程线程等常见八股知识。

文档中的相对路径均以项目根目录为准。核心代码包括：

- `app/main.py`：FastAPI 应用入口、生命周期初始化、路由挂载、静态资源挂载
- `app/api/chat.py`：统一聊天接口和 SSE 流式接口
- `app/api/knowledge.py`：知识库上传、切片、索引、检索接口
- `app/agents/`：多 Agent 具体实现
- `app/agents/supervisor_langgraph.py`：LangGraph Supervisor 编排
- `app/agents/base.py`：Agent 基类、ReAct 工具循环、A2A 委托解析
- `app/agents/router.py`：意图路由 Agent
- `app/tools/sql_tools.py`：SQL 业务工具
- `app/tools/rag_tools.py`：RAG 检索工具
- `app/services/rag_service.py`：RAG 统一服务，Milvus + SQLite fallback
- `app/services/product_indexer.py`：默认知识库和商品描述索引初始化
- `app/services/memory_service.py`：L1/L2/L3 分层记忆
- `app/services/session_service.py`：基础会话服务
- `app/db/schema.py`：SQLite 表结构
- `app/db/repositories.py`：订单和周报 Repository
- `scripts/evaluate_metrics.py`：Router、RAG、工具、A2A、E2E 评测脚本
- `docker-compose.yml`：app + Milvus 容器编排
- `Dockerfile`：FastAPI 应用镜像构建

---

## 1. 项目整体定位

SuperBizAgent 是一个面向电商业务场景的 Multi-Agent 智能系统，覆盖 C 端顾客助手和 B 端商家运营助手。

C 端顾客助手主要能力：

- 订单查询
- 物流状态查询
- 售后咨询
- 退款、退货、换货处理
- 商品推荐
- 客服规则问答

B 端商家运营助手主要能力：

- 销售概览
- 销售趋势分析
- 品类分析
- 支付方式分析
- 促销效果分析
- 运营周报生成
- 异常检测和风险预警

项目核心目标不是简单做一个 Chatbot，而是让大模型能够：

1. 理解用户意图；
2. 调用真实业务工具；
3. 检索外部知识库；
4. 维护多轮上下文；
5. 在多个专业 Agent 之间协作；
6. 输出可追溯、可解释、可评测的业务回答。

一句话介绍：

> 这个项目是一个基于 FastAPI、LangGraph、LangChain Tools、Milvus、SQLite 和 RAG/Rerank 的电商 Multi-Agent 系统，通过 Router + Supervisor + Specialist Agent 的架构，让大模型在订单查询、售后处理、商品推荐、经营分析和知识库问答中调用真实数据和外部知识生成回答。

---

## 2. 技术栈总览

### 2.1 后端技术栈

- Python 3.11
- FastAPI
- Uvicorn
- Pydantic / pydantic-settings
- asyncio
- sse-starlette
- aiofiles
- httpx
- loguru

FastAPI 用于：

- 提供 REST API
- 提供 SSE 流式接口
- 管理生命周期初始化
- 挂载静态页面
- 统一参数校验
- 支持异步请求处理

### 2.2 Agent 技术栈

- LangChain
- LangChain Core
- LangChain OpenAI 兼容接口
- LangGraph
- LangChain Tools
- Function Calling / Tool Calling
- ReAct 工具调用循环
- Supervisor + Router + Specialist Agent
- A2A 多 Agent 协作

### 2.3 RAG 技术栈

- Milvus 2.4
- pymilvus
- langchain-milvus
- DashScope `text-embedding-v4`
- 1024 维 embedding
- cosine 相似度
- SQLite fallback
- Query Rewrite
- Rerank 精排
- Top-K 证据注入
- Recall@K、Precision@K、MRR 评测

### 2.4 数据存储

- SQLite 数据库文件：`data/db/ecommerce.db`
- SQLite WAL 模式
- Milvus 向量库
- 本地 `uploads/` 文件目录
- Docker volume 保存 Milvus 数据

当前项目未实际接入 Redis 和 MySQL。生产化时可以将 SQLite 迁移到 MySQL/PostgreSQL，将会话缓存、热点数据、任务状态和限流放入 Redis。

### 2.5 部署和运行

- Dockerfile 构建应用镜像
- docker-compose 编排 app 和 Milvus
- 本地可以无 Milvus 运行，自动降级 SQLite fallback
- Docker 模式下可以启用 Milvus 向量检索

---

## 3. 项目启动流程

入口文件是 `app/main.py`。

FastAPI 的 `lifespan` 中主要做几件事：

1. 设置日志和基础 URL。
2. 初始化 SQLite 数据库。
3. 如果订单表为空，从 `data/order.csv` 导入种子数据。
4. 连接 Milvus。
5. 初始化默认 RAG 索引：
   - 商品描述
   - 客服手册
   - 营销文案
   - 历史客服对话
6. 初始化客服工作台 demo 数据。
7. 应用关闭时关闭 Milvus 连接。

启动后挂载的路由：

- `/api/chat/stream`
- `/api/chat`
- `/api/chat/clear`
- `/api/chat/{session_id}/history`
- `/api/knowledge/collections`
- `/api/knowledge/upload`
- `/api/knowledge/search`
- 顾客端 API
- 商家端 API
- 健康检查 API

静态页面：

- `/`：C 端顾客页面
- `/admin`：B 端商家后台页面
- `/docs`：FastAPI 自动文档

---

## 4. FastAPI 设计

### 4.1 为什么使用 FastAPI

FastAPI 的优势：

- 原生支持 async/await
- 基于 Pydantic 做参数校验
- 自动生成 OpenAPI 文档
- 性能较好
- 类型提示友好
- 适合快速构建 AI 应用后端

在项目中，FastAPI 负责统一 HTTP 入口，而 Agent、RAG、工具和数据库都作为后端服务模块被调用。

### 4.2 聊天接口

核心文件：`app/api/chat.py`

请求模型：`app/models/chat.py`

```python
class ChatRequest(BaseModel):
    session_id: str
    query: str
    role: str = "customer"
    user_id: Optional[str] = None
```

字段含义：

- `session_id`：会话 ID，用于上下文恢复
- `query`：用户问题
- `role`：用户角色，`customer` 或 `merchant`
- `user_id`：用户 ID，用于长期记忆、用户画像、历史订单推荐

### 4.3 SSE 流式接口

接口：

```text
POST /api/chat/stream
```

返回：

```python
EventSourceResponse(gen(), ping=15)
```

为什么用 SSE：

- 大模型输出天然适合服务端向前端单向推送
- SSE 协议简单
- 浏览器原生支持
- 比 WebSocket 更轻量
- 适合展示 Agent 执行 trace

SSE 事件类型：

- `thought`
- `router`
- `agent_start`
- `tool_call`
- `tool_result`
- `agent_call`
- `agent_response`
- `preference`
- `recommendations`
- `answer`
- `complete`
- `error`

项目里设置 `ping=15`，用于在长时间 LLM 调用期间发送心跳，避免中间代理因为连接空闲而断开。

### 4.4 非流式接口

接口：

```text
POST /api/chat
```

它内部同样调用 `supervisor.stream()`，但只收集最终 answer、intent 和 tool_calls，最后一次性返回 JSON。

### 4.5 知识库接口

接口：

```text
GET /api/knowledge/collections
POST /api/knowledge/upload
POST /api/knowledge/search
```

上传流程：

1. 接收文件。
2. 保存到 `uploads/`。
3. 读取文件文本。
4. 调用 `_chunk(text, max_size=600, overlap=80)`。
5. 写入 SQLite fallback 表。
6. 如果 Milvus 可用，写入向量库。

### 4.6 异步和线程池

FastAPI 支持异步接口，但项目中很多工具是同步的：

- SQLite 查询
- RAG 查询
- Repository 聚合
- 部分工具函数

为了不阻塞事件循环，Agent 中用：

```python
await asyncio.to_thread(tool_fn.invoke, tool_args)
```

作用是把同步工具调用放到线程池执行，避免 SSE 事件循环被阻塞。

---

## 5. 数据库设计

### 5.1 db 文件是什么格式

项目主要数据库文件是：

```text
data/db/ecommerce.db
```

`.db` 是 SQLite 数据库文件，不是简单的 txt 或 json 文件。

它是一个轻量级关系型数据库文件，里面包含多张表、索引、行数据、字段数据。

项目确实会保存文本和 JSON 字符串，但它们是作为 SQLite 表中的 `TEXT` 字段保存，而不是散落成单独的 `.txt` 或 `.json` 文件。

例如：

- `chat_messages.content` 是文本
- `chat_messages.meta_json` 是 JSON 字符串
- `user_memory.profile_json` 是 JSON 字符串
- `knowledge_chunks.content` 是文本
- `knowledge_chunks.metadata` 是 JSON 字符串

### 5.2 SQLite 连接管理

文件：`app/db/connection.py`

连接配置：

```python
sqlite3.connect(str(DB_PATH), check_same_thread=False, timeout=10.0)
```

关键配置：

```sql
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;
```

WAL 模式的作用：

- 提高读写并发
- 读操作不会被写操作完全阻塞
- 适合读多写少、本地轻量应用

### 5.3 主要表结构

#### orders

订单主表，所有 SQL 业务工具的数据源。

主要字段：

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
- `launch_date`
- `product_province`
- `product_region_level`
- `description`

订单表的作用：

- 订单查询
- 用户画像
- 销售趋势
- 品类分析
- 支付分析
- 促销分析
- 商品描述索引源

#### weekly_report

周报聚合表。

主要字段：

- `week_start`
- `week_end`
- `total_orders`
- `total_revenue`
- `avg_order_value`
- `top_category`
- `top_brand`
- `top_city`
- `delivered_count`
- `cancelled_count`
- `delivered_rate`
- `cancelled_rate`
- `category_breakdown`
- `sample_order_ids`
- `notes`

用于 OpsInsightAgent 生成周报，并提供真实订单样本防止幻觉。

#### chat_sessions

会话基础表。

字段：

- `session_id`
- `created_at`
- `last_active`
- `message_count`
- `context_json`

用于记录会话基础信息。

#### chat_messages

L1 工作记忆表。

字段：

- `msg_id`
- `session_id`
- `role`
- `content`
- `meta_json`
- `token_count`
- `summarized`
- `created_at`

`summarized=0` 表示还在 L1 原文上下文里，`summarized=1` 表示已经压缩进 L2。

#### chat_summaries

L2 会话摘要表。

字段：

- `session_id`
- `summary`
- `covered_until_msg`
- `token_count`
- `updated_at`

用于保存当前会话较早历史的滚动摘要。

#### user_memory

L3 长期记忆表。

字段：

- `user_id`
- `profile_json`
- `summary`
- `token_count`
- `updated_at`

用于按用户保存跨会话画像和长期事实。

#### knowledge_chunks

RAG fallback 表。

字段：

- `chunk_id`
- `collection`
- `content`
- `metadata`
- `created_at`

Milvus 不可用时，系统使用这个表做 SQLite LIKE/短语 fallback 检索。

### 5.4 数据库索引

订单表索引：

- `idx_orders_user`
- `idx_orders_status`
- `idx_orders_time`
- `idx_orders_category`
- `idx_orders_brand`
- `idx_orders_city`

会话索引：

- `idx_chatmsg_session`

知识库索引：

- `idx_chunks_coll`

为什么建这些索引：

- `user_id`：快速查用户历史订单和画像
- `order_status`：快速查已取消、已发货、已签收订单
- `order_time`：趋势分析、最近订单
- `category`：品类分析
- `brand`：品牌分析
- `shipping_city`：城市分布
- `session_id`：快速取会话历史
- `collection`：按知识库集合检索 chunk

### 5.5 常见 SQL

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
LIMIT ?;
```

模糊搜索订单：

```sql
SELECT *
FROM orders
WHERE 1=1
  AND (order_id LIKE ? OR product_name LIKE ? OR brand LIKE ?)
ORDER BY order_time DESC
LIMIT ? OFFSET ?;
```

经营概览：

```sql
SELECT COUNT(*) FROM orders;
SELECT COALESCE(SUM(amount), 0) FROM orders;
SELECT COALESCE(AVG(amount), 0) FROM orders;
```

品类分析：

```sql
SELECT category,
       COUNT(*) AS orders,
       SUM(amount) AS revenue,
       AVG(amount) AS avg_value,
       SUM(quantity) AS total_qty,
       SUM(CASE WHEN order_status='Delivered' THEN 1 ELSE 0 END) AS delivered,
       SUM(CASE WHEN order_status='Cancelled' THEN 1 ELSE 0 END) AS cancelled
FROM orders
GROUP BY category
ORDER BY revenue DESC;
```

支付分析：

```sql
SELECT payment_method,
       COUNT(*) AS orders,
       SUM(amount) AS revenue,
       AVG(amount) AS avg_value
FROM orders
GROUP BY payment_method
ORDER BY orders DESC;
```

用户画像：

```sql
SELECT user_id, gender, age, user_province,
       COUNT(*) AS total_orders,
       SUM(amount) AS total_spent,
       AVG(amount) AS avg_order_value,
       MIN(order_time) AS first_order,
       MAX(order_time) AS last_order,
       GROUP_CONCAT(DISTINCT category) AS categories,
       GROUP_CONCAT(DISTINCT brand) AS brands
FROM orders
WHERE user_id = ?
GROUP BY user_id;
```

### 5.6 SQL 注入防护

项目里不让 LLM 直接拼 SQL。

Agent 只能调用封装工具，工具内部通过参数化查询执行：

```python
conn.execute("SELECT * FROM orders WHERE order_id = ?", (order_id,))
```

这样用户输入不会被拼进 SQL 字符串执行，从而降低 SQL 注入风险。

---

## 6. RAG 知识库设计

### 6.1 RAG 在项目中解决什么问题

大模型本身不可靠地记住业务知识，尤其是：

- 电商售后规则
- 退款时效
- 生鲜售后条件
- 高价值订单处理要求
- 营销活动话术
- 历史客服案例
- 商品描述

这些知识需要外部检索后再生成回答。

RAG 的目标：

1. 找到相关业务知识；
2. 降低模型幻觉；
3. 让回答有依据；
4. 支持知识库更新；
5. 支持不同 Agent 检索不同知识集合。

### 6.2 项目里的 4 类知识库

#### product_descriptions 商品描述库

来源：`orders` 表。

生成方式：从订单表中抽取唯一商品，并拼成结构化文本。

内容大致包括：

- 商品名
- 品牌
- 品类
- 价格
- 是否热门
- 商品描述

用途：

- 商品推荐
- 商品问答
- 商品对比
- 个性化推荐理由生成

#### customer_service_manual 客服手册

来源：项目内置默认手册 + 上传文档。

内容包括：

- 退货流程
- 退款时效
- 7 天无理由退货
- 生鲜商品售后
- 美妆护肤售后
- 服装鞋帽售后
- 物流异常处理
- 支付退款规则
- 客服话术流程
- 高价值订单人工升级
- 投诉升级流程
- Apple/华为等 3C 商品保修规则

用途：

- 售后咨询
- 退款退货规则解释
- 投诉处理
- 客服流程指导

#### marketing_copy 营销文案库

来源：项目内置默认营销文案 + 上传文档。

内容包括：

- 618 大促话术
- 新人首单文案
- 会员日文案
- Apple 产品话术
- 美妆护肤话术
- 生鲜爆款话术
- 服装鞋帽话术
- 家居日用话术
- 复购召回
- 弃单挽回
- 直播话术
- 社群运营话术

用途：

- 推荐理由生成
- 促销建议
- 个性化营销文案

#### chat_history 历史客服对话库

来源：项目内置典型客服对话案例。

内容包括：

- 退货案例
- 退款进度案例
- 生鲜变质案例
- 物流异常案例
- 美妆过敏案例
- 3C 维修案例
- 投诉升级案例
- 发票案例
- 优惠券退款案例
- 尺码换货案例

用途：

- 相似案例检索
- 客服经验复用
- 售后处理参考

### 6.3 新文件上传后的处理流程

接口：`POST /api/knowledge/upload`

流程：

1. 前端上传文件。
2. FastAPI 接收 `UploadFile`。
3. 校验 collection 是否存在。
4. 保存到 `uploads/` 目录。
5. 读取文本内容。
6. 按 `_chunk(text, max_size=600, overlap=80)` 切片。
7. 写入 SQLite fallback 表 `knowledge_chunks`。
8. 如果 Milvus 可用，调用 embedding 模型生成向量。
9. 写入 Milvus collection。
10. 返回文件名、集合名和 chunk 数量。

### 6.4 切片策略

项目切片函数：

```python
def _chunk(text: str, max_size: int = 600, overlap: int = 80) -> list[str]:
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks = []
    buf = ""
    for p in paragraphs:
        if len(buf) + len(p) + 2 <= max_size:
            buf = (buf + "\n\n" + p) if buf else p
        else:
            if buf:
                chunks.append(buf)
            if len(p) > max_size:
                for i in range(0, len(p), max_size - overlap):
                    chunks.append(p[i:i + max_size])
                buf = ""
            else:
                buf = p
    if buf:
        chunks.append(buf)
    return chunks
```

参数：

- chunk 最大长度：600 字符
- overlap：80 字符
- 硬切步长：520 字符

为什么先按段落：

- 客服规则和营销文案通常按段落组织
- 一段通常是完整语义单元
- 按段落切比纯固定窗口更能保持语义完整性

为什么设置 600：

- 太短容易把条件和结论切开
- 太长容易引入噪声
- 600 字符一般能包含一条完整售后规则或营销话术

为什么设置 overlap 80：

- 防止关键信息在 chunk 边界被截断
- 例如“退款条件”和“退款时效”跨段或跨窗口时仍能保留上下文

### 6.5 Embedding 设置

项目配置：

- embedding 模型：`text-embedding-v4`
- embedding 维度：1024
- 接口：DashScope / OpenAI 兼容模式

配置位置：`app/config.py`

```python
dashscope_embedding_model: str = "text-embedding-v4"
embedding_dim: int = 1024
```

如果更换 embedding 模型，要注意：

- 向量维度可能变化
- Milvus collection 需要重建
- 旧向量不能直接复用
- 需要重新跑 embedding 和 RAG 评测

### 6.6 Milvus 设置

项目使用 Milvus collection：

- `product_descriptions`
- `customer_service_manual`
- `marketing_copy`
- `chat_history`

创建 collection 时设置：

- dimension：1024
- metric_type：COSINE

当前项目主要基于 MilvusClient 的默认检索能力完成向量召回。生产化时可以进一步配置 HNSW、IVF_FLAT 等索引参数。

### 6.7 RAG + Rerank 完整流程

本项目的完整 RAG 设计采用二阶段检索：

```text
文档清洗
  ↓
切片 chunk
  ↓
Embedding
  ↓
Milvus 向量粗召回 Top-N
  ↓
Rerank 精排
  ↓
取 Top-K 证据
  ↓
注入 Prompt
  ↓
LLM 生成回答
```

#### 阶段一：向量粗召回

用户 query 先生成 embedding，然后在 Milvus 中按 cosine 相似度召回候选。

建议粗召回参数：

- Top-20
- 或 Top-50

粗召回目标不是最终排序，而是尽量保证正确证据进入候选集。

#### 阶段二：Rerank 精排

Rerank 会对 query 和候选 chunk 组成 pair：

```text
(query, chunk1)
(query, chunk2)
(query, chunk3)
...
```

然后用 cross-encoder reranker 打相关性分数，再重新排序。

可选 reranker：

- `bge-reranker-base`
- `bge-reranker-large`
- `bge-reranker-v2-m3`
- `jina-reranker`
- Cohere Rerank API
- 自建 cross-encoder reranker

Rerank 后最终取 Top-4 注入 prompt。

伪代码：

```python
candidates = milvus.search(query_embedding, top_k=20)
pairs = [(query, item["content"]) for item in candidates]
scores = reranker.predict(pairs)
ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
final_chunks = ranked[:4]
```

Rerank 的价值：

- 提高 MRR
- 提高 Precision@K
- 把证据完整的 chunk 排到前面
- 减少无关 chunk 干扰 LLM
- 对客服规则类问题尤其有用

Rerank 的局限：

- 如果粗召回没有召回正确证据，rerank 无法补救
- 会增加延迟
- 需要 batch 推理、缓存、控制候选数量优化性能

### 6.8 SQLite fallback 检索

Milvus 不可用时，系统走 SQLite fallback。

fallback 表：

```text
knowledge_chunks
```

检索方式：

1. 对 query 做空格和标点切分。
2. 对中文短 query 做 bigram。
3. 生成 `content LIKE ?` 的 OR 查询。
4. 查询候选。
5. 根据关键词命中数量粗排序。
6. 返回 Top-K。

fallback 不是语义向量检索，它的目标是：

- 保证系统离线可用
- Milvus 挂掉时仍能回答部分规则问题
- 便于本地演示和评测

### 6.9 RAG 工具

文件：`app/tools/rag_tools.py`

工具：

- `search_product_descriptions(query, top_k=4)`
- `search_customer_service_manual(query, top_k=4)`
- `search_marketing_copy(query, top_k=3)`
- `search_chat_history(query, top_k=3)`

工具返回形式：

```text
[1] chunk content

[2] chunk content

[3] chunk content
```

### 6.10 RAG 如何减少幻觉

项目主要从几层减少幻觉：

1. 检索层  
   使用 Milvus 向量召回 + Rerank 精排，提高证据相关性。

2. 工具层  
   售后规则、订单事实、周报数据全部通过工具获得，不让模型自由编造。

3. Prompt 层  
   要求模型基于检索结果回答，没有依据时明确说明未找到依据。

4. 评测层  
   用 strict Recall@K、MRR、noise rejection 检查检索质量。

5. Trace 层  
   前端展示 tool_call、tool_result、agent_call、agent_response，便于回溯。

---

## 7. RAG 评测

评测脚本：`scripts/evaluate_metrics.py`

评测用例：`scripts/eval_cases.json`

项目评测 RAG 时不是简单看“是否包含一个关键词”，而是定义了 evidence groups。一个 chunk 必须包含每个证据组中的至少一个 token，才算相关。

例如退款时效问题可能要求：

- 包含“退款”或“退回”
- 包含“1-3”
- 包含“3-7”

这样可以避免只召回“退款”两个字就算命中。

### 7.1 Recall@K

定义：

```text
如果 Top-K 结果中至少有一个 chunk 满足完整证据要求，则该问题 recall 命中。
Recall@K = 命中问题数 / 总问题数
```

项目指标：

```text
Recall@4 = 85.71%
```

含义：

Top-4 检索结果中，85.71% 的问题能召回完整证据。

### 7.2 Precision@K

定义：

```text
Precision@K = Top-K 中相关 chunk 数 / Top-K 返回 chunk 数
```

项目指标：

```text
Precision@4 = 46.43%
```

含义：

Top-4 里有一定冗余结果，所以引入 rerank 后有提升空间。

### 7.3 MRR

定义：

```text
MRR = Mean Reciprocal Rank
```

如果正确结果排第 1，得 1；排第 2，得 1/2；排第 3，得 1/3；未命中得 0。

项目指标：

```text
MRR = 0.7738
```

含义：

正确证据整体排位比较靠前，但仍可以通过 rerank 进一步优化排序。

### 7.4 Noise Rejection Rate

负样本评测无关问题是否误召回业务知识。

例如：

- “明天北京天气怎么样？”
- “Python 装饰器怎么写？”

如果这些问题召回了退款、物流、营销话术，就说明存在知识泄漏或误召回。

项目指标：

```text
Noise rejection rate = 100%
```

### 7.5 Top-K 如何选择

项目默认最终 Top-K：

```text
Top-K = 4
```

为什么选 4：

- Top-1/Top-2 容易漏证据
- Top-8/Top-10 容易带入噪声
- Top-4 在召回、上下文长度和噪声之间比较平衡

采用 Rerank 后建议：

```text
Milvus 粗召回 Top-20
Rerank 精排
最终取 Top-4
```

调参方式：

```text
粗召回 K = 10 / 20 / 50
最终 K = 2 / 4 / 6 / 8
分别评估 Recall、Precision、MRR、延迟、token 成本
```

---

## 8. 分层记忆管理

### 8.1 为什么做上下文工程

如果直接把全部历史对话塞给模型，会出现：

- token 超限
- 旧信息干扰当前问题
- 长会话中关键订单号丢失
- 用户跨会话画像无法保留
- 服务重启后上下文丢失
- 多 Agent 无法共享一致上下文

所以项目设计了 L1/L2/L3 分层记忆。

### 8.2 L1 工作记忆

保存位置：

```text
chat_messages
```

作用：

- 保存最近原文对话
- 处理当前问题和指代
- 保留最近订单号、商品名、售后诉求

配置：

```text
memory_l1_token_budget = 1500
memory_l1_max_turns = 8
```

读取方式：

从 `chat_messages` 中读取 `summarized=0` 的消息，按 msg_id 倒序读取，再按 token 预算和最大消息数裁剪。

### 8.3 L2 会话摘要

保存位置：

```text
chat_summaries
```

作用：

- 压缩当前会话较早历史
- 保留订单号、诉求、结论和未完成事项
- 避免直接丢弃旧历史

配置：

```text
memory_summary_trigger_tokens = 1500
memory_summary_max_tokens = 400
memory_recent_raw_keep = 4
```

压缩流程：

1. 统计未摘要消息 token。
2. 如果超过阈值，保留最近 4 条原文。
3. 较旧消息进入摘要。
4. 摘要写入 `chat_summaries`。
5. 被压缩消息标记为 `summarized=1`。

摘要方式：

- 优先 LLM 摘要
- 失败时抽取式摘要

### 8.4 L3 长期记忆

保存位置：

```text
user_memory
```

作用：

- 跨会话保存用户画像
- 记录历史关注意图
- 记录最近诉求
- 支持个性化推荐和长期服务

配置：

```text
memory_l3_enabled = True
memory_l3_token_budget = 300
```

保存内容：

- `intent_counts`
- `last_query`
- `last_active`
- `interactions`
- `summary`

### 8.5 上下文组装流程

在 `supervisor_langgraph.py` 的 `load_history` 节点：

1. 调用 `memory_service.assemble_context()`
2. 读取 L1 原文
3. 读取 L2 摘要
4. 读取 L3 用户画像
5. 渲染为上下文块
6. 注入 Agent

每轮结束时：

1. 调用 `memory_service.record_turn()`
2. 写入用户问题和助手回答
3. 触发 L2 压缩
4. 更新 L3 长期记忆
5. 执行物理上限裁剪

### 8.6 摘要失真问题

如何避免摘要失真：

- 最近 4 条原文不压缩
- 订单号、金额、状态原样保留
- 摘要只记录稳定事实
- 摘要失败不影响主流程
- 摘要和工具结果冲突时，以工具查询结果为准

### 8.7 面试表达

可以这样说：

> 项目里的上下文不是只放内存，而是持久化到 SQLite。L1 最近原文存在 `chat_messages`，L2 会话摘要存在 `chat_summaries`，L3 跨会话用户画像存在 `user_memory`。每轮开始先按 session_id 和 user_id 组装上下文，每轮结束后写入新消息并按需压缩。这样既能恢复会话，又能控制 token 成本。

---

## 9. Agent 总体架构

### 9.1 七类核心 Agent

项目里核心 7 类 Agent：

1. 意图路由 Agent：RouterAgent
2. 订单查询 Agent：OrderServiceAgent
3. 售后处理 Agent：AfterSalesAgent
4. 商品推荐 Agent：RecommendAgent
5. 数据分析 Agent：DataAnalysisAgent
6. 运营洞察 Agent：OpsInsightAgent
7. 异常检测 Agent：AnomalyDetectionAgent

另有一个兜底 Agent：

- 闲聊兜底 Agent：ChitchatAgent

### 9.2 RouterAgent 意图路由 Agent

职责：

- 判断用户问题属于哪个业务意图
- 输出结构化 JSON
- 不调用业务工具

支持意图：

- `order_query`
- `after_sales`
- `recommend`
- `data_analysis`
- `ops_insight`
- `anomaly`
- `chitchat`

路由时考虑：

- 用户角色：customer / merchant
- 是否包含订单号
- 是否出现售后关键词
- 是否是商家经营问题
- 是否是异常风险问题

输出：

```json
{
  "intent": "after_sales",
  "confidence": 0.86,
  "reasoning": "用户提到退款和商品问题"
}
```

fallback 规则：

- 7 位订单号优先 `order_query`
- C 端用户不能触发商家侧 `data_analysis / ops_insight / anomaly`
- 售后关键词触发 `after_sales`
- 商家异常关键词触发 `anomaly`
- 商家分析类问题触发 `data_analysis` 或 `ops_insight`

### 9.3 OrderServiceAgent 订单查询 Agent

中文名：订单查询 Agent。

职责：

- 查订单详情
- 查物流状态
- 查用户历史订单
- 给其他 Agent 提供订单事实

工具：

- `get_order`
- `search_orders`
- `get_user_orders`

特点：

- temperature 低，偏事实型回答
- 必须基于工具结果
- 查不到就说明未查到，不编造订单

### 9.4 AfterSalesAgent 售后处理 Agent

中文名：售后处理 Agent。

职责：

- 退货
- 退款
- 换货
- 投诉
- 商品质量问题处理

工具：

- `get_order`
- `search_orders`
- `get_user_orders`
- `search_customer_service_manual`
- `search_product_descriptions`

A2A：

- 可以委托 OrderServiceAgent 查询订单事实

典型流程：

1. 发现订单号
2. A2A 调用订单 Agent
3. 获取订单状态、履约情况
4. 检索客服手册
5. 结合事实和规则输出售后方案

### 9.5 RecommendAgent 商品推荐 Agent

中文名：商品推荐 Agent。

职责：

- 分析用户偏好
- 召回候选商品
- 检索商品描述
- 结合趋势生成推荐

采用 DualAgent-Rec 思路：

1. Understand 阶段  
   分析用户画像和历史订单，输出偏好 JSON。

2. Generate 阶段  
   基于偏好、候选商品、RAG 商品描述和热销趋势生成推荐。

A2A：

- 可以委托 DataAnalysisAgent 获取当前销售趋势。

### 9.6 DataAnalysisAgent 数据分析 Agent

中文名：数据分析 Agent。

职责：

- 商家侧数据分析
- 销售趋势
- 品类分析
- 支付分析
- 促销分析
- 城市分布

工具：

- `stats_overview`
- `sales_trend`
- `category_analysis`
- `payment_analysis`
- `promotion_analysis`
- `search_orders`

输出特点：

- 用 markdown 表格展示关键数据
- 给出 1-3 条业务结论
- 不编造数字

### 9.7 OpsInsightAgent 运营洞察 Agent

中文名：运营洞察 Agent。

职责：

- 运营周报
- 趋势解读
- 下周行动建议
- 结合异常检测结果给运营建议

工具：

- `latest_weekly_report`
- `list_weekly_reports`
- `weekly_report_supporting_orders`
- `sales_trend`
- `category_analysis`

A2A：

- 可以委托 AnomalyDetectionAgent
- 可以委托 DataAnalysisAgent

项目中还为周报生成设计了快速路径：

- Python 侧先聚合周报、历史对比、真实订单样本、规则异常
- 再单次调用 LLM 生成周报
- 避免完整 ReAct 多轮工具调用导致 60-120 秒延迟

### 9.8 AnomalyDetectionAgent 异常检测 Agent

中文名：异常检测 Agent。

职责：

- 退单率异常
- 销售骤降
- 品类风险
- 城市集中度风险
- 高价值订单取消风险

工具：

- `stats_overview`
- `category_analysis`
- `search_orders`
- `sales_trend`

规则检测：

- 品类退单率 > 15% 为异常
- 品类周环比下降 > 30% 为异常
- 单城市订单占比 > 40% 为集中度风险
- 高价值订单取消率高于均值需要关注

### 9.9 ChitchatAgent 闲聊兜底 Agent

中文名：闲聊兜底 Agent。

职责：

- 处理无关问题
- 引导用户回到业务能力
- 不调用工具

---

## 10. Agent 编排流程

核心文件：`app/agents/supervisor_langgraph.py`

LangGraph 节点：

```text
load_history -> route -> selected_agent -> persist -> END
```

### 10.1 State 字段

SupervisorState 包含：

- `query`
- `session_id`
- `role`
- `user_id`
- `history`
- `route`
- `intent`
- `extra_context`
- `full_answer`
- `events`
- `persisted`

### 10.2 load_history 节点

作用：

- 确保会话存在
- 加载 L1/L2/L3 记忆
- 构造额外上下文

### 10.3 route 节点

作用：

- 调用 RouterAgent
- 设置 20 秒 timeout
- 失败时走规则 fallback
- 输出 router SSE 事件

### 10.4 selected_agent 节点

根据 intent 路由到：

- order_query
- after_sales
- recommend
- data_analysis
- ops_insight
- anomaly
- chitchat

### 10.5 persist 节点

作用：

- 保存本轮对话
- 触发 L2 压缩
- 更新 L3
- 输出 complete 事件

---

## 11. 工具系统

### 11.1 工具设计原则

工具设计遵循：

- 一个工具解决一个明确业务问题
- 工具输入参数结构化
- 工具输出可读、可追溯
- 查不到明确返回“未查到”
- 不允许 LLM 自己编造业务数据
- 所有 SQL 由后端封装执行

### 11.2 SQL 工具分组

文件：`app/tools/sql_tools.py`

#### CUSTOMER_TOOLS

```python
CUSTOMER_TOOLS = [get_order, search_orders, get_user_orders]
```

给订单和售后场景使用。

#### RECOMMEND_TOOLS

```python
RECOMMEND_TOOLS = [get_user_profile, get_user_orders]
```

给推荐场景使用。

#### ANALYSIS_TOOLS

```python
ANALYSIS_TOOLS = [
    stats_overview,
    sales_trend,
    category_analysis,
    payment_analysis,
    promotion_analysis,
    search_orders,
]
```

给商家数据分析使用。

#### OPS_INSIGHT_TOOLS

```python
OPS_INSIGHT_TOOLS = [
    latest_weekly_report,
    list_weekly_reports,
    weekly_report_supporting_orders,
    sales_trend,
    category_analysis,
]
```

给周报和运营洞察使用。

#### ANOMALY_TOOLS

```python
ANOMALY_TOOLS = [
    stats_overview,
    category_analysis,
    search_orders,
    sales_trend,
]
```

给异常检测使用。

### 11.3 RAG 工具分组

文件：`app/tools/rag_tools.py`

```python
CUSTOMER_RAG_TOOLS = [
    search_customer_service_manual,
    search_product_descriptions,
]
```

```python
RECOMMEND_RAG_TOOLS = [
    search_product_descriptions,
    search_marketing_copy,
]
```

### 11.4 工具调用链路

Agent 调用工具时：

1. LLM 通过 Function Calling 生成工具名和参数。
2. BaseAgent 解析 tool_calls。
3. 查找 `_tool_map`。
4. 用 `asyncio.to_thread` 执行工具。
5. 发送 `tool_call` SSE 事件。
6. 工具返回后发送 `tool_result` SSE 事件。
7. 工具结果作为 ToolMessage 加回 messages。
8. LLM 继续推理或生成最终回答。

---

## 12. ReAct 范式

ReAct = Reasoning + Acting。

经典流程：

```text
Thought -> Action -> Observation -> Thought -> Action -> Observation -> Final Answer
```

项目里没有直接暴露 Thought 文本给用户，但逻辑类似：

1. 模型判断是否需要工具。
2. 如果需要，发起 tool_call。
3. 工具执行得到 result。
4. result 作为 observation 注入。
5. 模型继续判断或生成 answer。

项目中 ReAct 受控点：

- `max_iterations`
- 工具白名单
- schema 约束
- timeout
- 异常捕获
- A2A 深度限制

为什么需要 ReAct：

- 大模型本身不知道实时订单数据
- 需要调用外部工具获取事实
- 多步骤任务需要边观察边决策
- 避免一次性生成导致幻觉

---

## 13. Function Calling / Tool Calling

Function Calling 的核心是让模型输出结构化工具调用，而不是自由文本。

项目中通过 LangChain `@tool` 定义工具。

优点：

- 参数结构化
- 工具选择可控
- 工具结果可追踪
- 便于日志和评测
- 便于防止模型编造 SQL

面试常问：

Function Calling 和 ReAct 区别？

回答：

> ReAct 是一种推理和行动交替的 Agent 范式，Function Calling 是实现工具调用的一种结构化接口。项目里 Agent 的整体执行是 ReAct 思路，而具体工具调用通过 Function Calling / Tool Calling 实现。

---

## 14. A2A 多 Agent 协作

### 14.1 A2A 是什么

A2A 是 Agent-to-Agent，即一个 Agent 在处理任务时，把子任务委托给另一个 Agent。

项目中 A2A 不是随意互调，而是：

- 通过 peer_directory 注册 Agent
- 每个 Agent 声明 peer_agents
- BaseAgent 注入可委托 Agent 描述
- LLM 输出 delegate 标签
- BaseAgent 解析并调用目标 Agent
- 结果注入当前上下文

### 14.2 Agent 注册表

文件：`app/agents/peer_directory.py`

核心函数：

- `register(agent)`
- `get(name)`
- `describe(names)`

Supervisor 启动时注册：

- order_service
- after_sales
- data_analysis
- ops_insight
- anomaly
- recommend
- chitchat

### 14.3 A2A 标签

格式：

```text
<delegate agent="order_service">查询订单 3000001 的状态</delegate>
```

BaseAgent 会用正则解析：

```python
re.search(r'<delegate\s+agent="([^"]+)"\s*>(.*?)</delegate>', content, re.DOTALL)
```

### 14.4 A2A 防循环

机制：

- `_DELEGATION_STACK`
- `_MAX_DELEGATION_DEPTH = 2`

防止：

```text
after_sales -> order_service -> after_sales
```

### 14.5 A2A 示例一：售后调用订单

用户：

```text
订单 3000001 收到后想退货，帮我判断怎么处理。
```

流程：

```text
RouterAgent -> after_sales
AfterSalesAgent 发现订单号
AfterSalesAgent agent_call order_service
OrderServiceAgent 调 get_order
OrderServiceAgent 返回订单事实
AfterSalesAgent 检索客服手册
AfterSalesAgent 输出售后方案
```

前端 trace：

```text
agent_call: after_sales -> order_service
agent_response: order_service 返回订单事实
tool_call: search_customer_service_manual
tool_result: 返回售后规则
answer: 最终售后建议
```

### 14.6 A2A 示例二：推荐调用数据分析

用户：

```text
根据我的历史订单推荐几款商品。
```

流程：

```text
RecommendAgent 分析用户画像
RecommendAgent 检索商品描述
RecommendAgent agent_call data_analysis
DataAnalysisAgent 返回品类销售趋势
RecommendAgent 结合偏好 + 商品 + 趋势生成推荐
```

### 14.7 A2A 示例三：运营洞察调用异常检测

商家：

```text
帮我生成本周运营周报，并指出异常风险。
```

流程：

```text
OpsInsightAgent 调 latest_weekly_report
OpsInsightAgent 调 list_weekly_reports
OpsInsightAgent 调 weekly_report_supporting_orders
OpsInsightAgent agent_call anomaly
AnomalyDetectionAgent 返回风险项
OpsInsightAgent 生成周报
```

---

## 15. Docker 部署

### 15.1 Dockerfile

项目 Dockerfile：

```dockerfile
FROM python:3.11-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential curl && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml ./
RUN pip install --no-cache-dir -e .
COPY app/ ./app/
COPY static/ ./static/
COPY data/ ./data/
EXPOSE 9900
CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "9900"]
```

作用：

- 构建 FastAPI 应用镜像
- 安装 Python 依赖
- 拷贝应用代码和静态资源
- 暴露 9900 端口
- 启动 uvicorn

### 15.2 docker-compose

服务：

```text
milvus
app
```

Milvus：

- 镜像：`milvusdb/milvus:v2.4.5`
- 模式：standalone
- 端口：19530、9091
- 数据卷：`milvus_data`
- healthcheck：`http://localhost:9091/healthz`

App：

- build 当前项目
- 依赖 Milvus
- 环境变量：
  - `MILVUS_HOST=milvus`
  - `MILVUS_PORT=19530`
  - `MILVUS_ENABLED=True`
  - `DASHSCOPE_API_KEY=${DASHSCOPE_API_KEY}`
- 端口：
  - `9900:9900`
- 挂载：
  - `./data:/app/data`
  - `./uploads:/app/uploads`

### 15.3 Docker 的价值

使用 Docker 的原因：

- 统一运行环境
- 避免本机依赖冲突
- 一键启动 app 和 Milvus
- 方便迁移部署
- 数据目录和向量库持久化

启动：

```bash
DASHSCOPE_API_KEY=sk-xxx docker compose up -d
```

查看：

```bash
docker compose ps
docker compose logs -f app
docker compose logs -f milvus
```

停止：

```bash
docker compose down
```

---

## 16. 项目评测体系

### 16.1 评测脚本

文件：

```text
scripts/evaluate_metrics.py
```

默认离线评测：

- Router fallback accuracy
- RAG Recall@K / Precision@K / MRR
- RAG negative noise rejection
- Tool success rate
- Tool latency
- A2A static wiring

联网评测：

- Router LLM accuracy
- Agent E2E runtime success
- Agent E2E tool call success
- A2A delegate success
- Grounded answer proxy
- Hallucination proxy rate

### 16.2 Router 评测

指标：

- accuracy
- latency avg
- p50
- p95
- max

当前小样本 fallback smoke test：

```text
10/10
```

注意：这是固定回归集，不代表线上泛化准确率。

### 16.3 工具评测

覆盖：

- `order_repo.get`
- `order_repo.search_by_status`
- `order_repo.user_profile`
- `stats_overview`
- `sales_trend_month`
- `category_analysis`
- `payment_analysis`
- `promotion_analysis`
- `weekly_report.latest`
- `weekly_report.supporting_orders`
- `anomaly.detect_rule_based`

指标：

- success_rate
- avg latency
- p50
- p95
- max

### 16.4 A2A 评测

检查：

- peer 是否注册
- 是否 not_self
- delegate 标签是否能解析

### 16.5 E2E 评测

E2E 检查：

- intent 是否正确
- 预期工具是否被调用
- 预期委托是否发生
- 回答是否包含关键事实
- 是否出现未查到却编造的情况

---

## 17. LangChain 八股

### 17.1 LangChain 是什么

LangChain 是一个用于构建 LLM 应用的框架，提供：

- LLM 封装
- Prompt 管理
- Message 类型
- Tool 调用
- Retriever
- Agent
- Chain
- Memory
- Callback

项目中主要用：

- `langchain_core.messages`
- `langchain_core.tools.tool`
- `langchain_openai.ChatOpenAI`
- `OpenAIEmbeddings`
- `bind_tools`

### 17.2 LangChain Chain 和 Agent 区别

Chain：

- 更适合固定流程
- 输入输出较稳定
- 例如：检索 -> prompt -> LLM

Agent：

- 适合动态决策
- 可以选择工具
- 可以多轮推理
- 可以根据 observation 继续执行

项目中使用 Agent，因为用户问题可能需要不同工具、不同路由和多步执行。

### 17.3 Tool 是什么

Tool 是 LLM 可以调用的外部函数。

项目中用 `@tool` 定义：

```python
@tool
def get_order(order_id: str) -> str:
    ...
```

工具需要：

- 清晰名称
- 清晰描述
- 参数 schema
- 稳定返回
- 异常兜底

### 17.4 bind_tools 是什么

`bind_tools` 会把工具 schema 绑定到 LLM，让模型可以通过 tool calling 选择工具并生成参数。

项目中 BaseAgent 初始化时：

```python
self._llm = self._llm.bind_tools(self.tools)
```

---

## 18. LangGraph 八股

### 18.1 LangGraph 是什么

LangGraph 是用于构建有状态、多节点、条件跳转、循环控制的 LLM 工作流框架。

适合：

- 多 Agent 编排
- 状态传递
- 条件路由
- 中断恢复
- 人工审核节点
- 多轮执行流程

### 18.2 为什么不用普通 LangChain Chain

普通 Chain 更适合线性流程，而本项目需要：

- 加载上下文
- 意图路由
- 条件跳转到不同 Agent
- 多 Agent 调度
- 持久化状态
- SSE 事件输出

所以 LangGraph 更适合。

### 18.3 项目中的 LangGraph 节点

```text
load_history
route
order_query
after_sales
recommend
data_analysis
ops_insight
anomaly
chitchat
persist
END
```

### 18.4 StateGraph

StateGraph 需要定义状态结构。

项目中状态包括：

- query
- session_id
- role
- user_id
- history
- route
- intent
- extra_context
- full_answer
- events
- persisted

### 18.5 conditional_edges

Router 节点后根据 intent 条件跳转：

```text
route -> order_query
route -> after_sales
route -> recommend
route -> data_analysis
route -> ops_insight
route -> anomaly
route -> chitchat
```

---

## 19. RAG 八股

### 19.1 RAG 是什么

RAG = Retrieval-Augmented Generation，检索增强生成。

流程：

```text
用户问题 -> 检索相关知识 -> 注入 Prompt -> LLM 生成回答
```

### 19.2 RAG 为什么有用

- 降低幻觉
- 支持知识更新
- 支持私有知识库
- 回答可追溯
- 不需要频繁微调模型

### 19.3 RAG 难点

- 文档解析
- chunk 切分
- embedding 模型选择
- 向量索引
- 召回不足
- 排序错误
- 上下文过长
- 噪声干扰
- 回答不忠实
- 评测困难

### 19.4 向量检索和关键词检索区别

向量检索：

- 适合语义相似
- 能处理同义表达
- 不擅长精确 ID

关键词检索：

- 适合精确匹配
- 适合订单号、商品 ID、品牌名
- 不擅长语义改写

项目策略：

- 业务数据走 SQL
- 知识问答走向量检索
- Milvus 不可用时走 SQLite LIKE fallback

### 19.5 Rerank 是什么

Rerank 是在粗召回后重新排序候选文档。

Embedding 检索负责“找可能相关”，Rerank 负责“判断哪个更相关”。

常用模型：

- bge-reranker
- jina-reranker
- cohere rerank
- cross-encoder

---

## 20. SQL 八股

### 20.1 索引是什么

索引是一种加速查询的数据结构。数据库中常见 B+ 树索引。

优点：

- 提高查询速度
- 提高排序和范围查询效率

缺点：

- 占用空间
- 写入时需要维护索引
- 索引太多会影响写性能

### 20.2 B+ 树为什么适合数据库

- 非叶子节点只存 key，扇出高
- 树高度低，磁盘 IO 少
- 叶子节点有序链表，适合范围查询
- 查询稳定

### 20.3 事务 ACID

- Atomicity 原子性
- Consistency 一致性
- Isolation 隔离性
- Durability 持久性

### 20.4 隔离级别

- Read Uncommitted
- Read Committed
- Repeatable Read
- Serializable

### 20.5 慢 SQL 排查

步骤：

1. 看慢查询日志。
2. 用 EXPLAIN 看执行计划。
3. 检查是否走索引。
4. 检查是否全表扫描。
5. 检查 join 条件。
6. 优化 where 条件。
7. 增加合适索引。
8. 避免 select *。
9. 做分页和限制。

---

## 21. FastAPI 八股

### 21.1 FastAPI async/await 什么时候有用

适合 I/O 密集：

- 网络请求
- 数据库请求
- 文件读写
- LLM API 调用

不适合纯 CPU 密集任务。如果 CPU 密集，需要线程池、进程池或外部服务。

### 21.2 SSE 和 WebSocket 区别

SSE：

- 服务端到客户端单向推送
- 基于 HTTP
- 浏览器原生支持
- 适合 token 流和 Agent trace

WebSocket：

- 双向通信
- 适合实时协作
- 工程复杂度更高

项目使用 SSE，因为 LLM 输出和 Agent 事件主要是服务端推给前端。

### 21.3 Pydantic 作用

- 请求参数校验
- 类型转换
- 默认值
- 自动文档
- 配置管理

项目中：

- `ChatRequest`
- `ChatResponse`
- `Settings`

---

## 22. Linux 常用命令

### 22.1 top

用途：

- 查看 CPU
- 查看内存
- 查看 load average
- 查看进程资源占用

常用：

```bash
top
top -p 12345
top -H -p 12345
```

快捷键：

- `P`：按 CPU 排序
- `M`：按内存排序
- `c`：完整命令
- `1`：显示每个 CPU 核心
- `k`：kill 进程

### 22.2 进程排查

```bash
ps -ef | grep python
```

### 22.3 端口排查

```bash
lsof -i:9900
ss -lntp
netstat -lntp
```

### 22.4 日志查看

```bash
tail -f app.log
tail -n 200 app.log
grep "ERROR" app.log
```

### 22.5 磁盘和内存

```bash
df -h
du -sh *
free -h
vmstat 1
```

### 22.6 接口调试

```bash
curl http://127.0.0.1:9900/api/health
```

---

## 23. 进程和线程

进程：

- 资源分配基本单位
- 独立地址空间
- 创建和切换成本高
- 进程间通信需要 IPC

线程：

- CPU 调度基本单位
- 同进程线程共享内存
- 创建和切换成本低
- 一个线程异常可能影响整个进程

Python 中：

- I/O 密集适合 asyncio 或多线程
- CPU 密集适合多进程
- GIL 限制纯 Python 多线程 CPU 并行

项目里使用 `asyncio.to_thread`，是因为工具调用是同步 I/O，放线程池可以避免阻塞事件循环。

---

## 24. 面试高频问题清单

### 24.1 项目整体

1. 你这个项目整体做什么？
2. 为什么要做 Multi-Agent？
3. 为什么不用单 Agent？
4. Supervisor 和 Router 区别？
5. 用户请求完整流程是什么？
6. Agent 之间如何协作？
7. 如何防止 Agent 死循环？
8. 如果工具调用失败怎么办？
9. 如何做流式输出？
10. 如何做评测？

### 24.2 RAG

1. RAG 流程是什么？
2. 文档怎么切分？
3. chunk size 为什么是 600？
4. overlap 为什么是 80？
5. embedding 模型是什么？
6. Milvus 存了哪些字段？
7. 为什么要加 rerank？
8. rerank 放在哪里？
9. Recall@4 怎么算？
10. MRR 怎么算？
11. Top-K 怎么调？
12. Milvus 挂了怎么办？
13. SQLite fallback 是语义检索吗？
14. RAG 如何防幻觉？

### 24.3 记忆

1. L1/L2/L3 分别是什么？
2. 保存在哪里？
3. `.db` 是什么格式？
4. 为什么不用 txt/json？
5. 摘要什么时候触发？
6. 摘要错了怎么办？
7. 用户换话题怎么办？
8. 多 Agent 是否共享记忆？

### 24.4 数据库

1. SQLite 和 MySQL 区别？
2. 为什么当前用 SQLite？
3. SQLite 并发问题？
4. WAL 是什么？
5. SQL 注入怎么防？
6. 常用 SQL 聚合怎么写？
7. 索引怎么设计？
8. 生产化怎么迁移 MySQL？

### 24.5 FastAPI

1. FastAPI 的优势？
2. async/await 什么时候有用？
3. SSE 和 WebSocket 区别？
4. 如何处理超时？
5. 如何做日志追踪？
6. 如何设计统一异常？

### 24.6 LangChain / LangGraph

1. LangChain 是什么？
2. Tool 是什么？
3. bind_tools 是什么？
4. ReAct 是什么？
5. Function Calling 和 ReAct 区别？
6. LangGraph 为什么适合多 Agent？
7. StateGraph 中 State 存什么？
8. Conditional Edge 怎么用？

---

## 25. 推荐面试总回答

可以背下面这段：

> SuperBizAgent 是一个电商 Multi-Agent 系统，面向 C 端顾客和 B 端商家。后端用 FastAPI，Agent 编排用 LangGraph，业务工具用 LangChain Tools，结构化数据存在 SQLite，非结构化知识通过 Milvus 做 RAG 检索，并在向量粗召回后使用 Rerank 精排，再把 Top-4 证据注入模型。
>
> 用户请求进入后，Supervisor 先加载 L1/L2/L3 分层上下文，再由 RouterAgent 判断意图，分发给订单、售后、推荐、数据分析、运营洞察、异常检测等专业 Agent。每个 Agent 内部采用 ReAct + Function Calling 调用工具。工具分 SQL 工具和 RAG 工具，SQL 工具查询订单和经营数据，RAG 工具检索商品描述、客服手册、营销文案和历史客服对话。
>
> 上下文方面，L1 最近原文存在 `chat_messages`，L2 会话摘要存在 `chat_summaries`，L3 长期用户画像存在 `user_memory`，都持久化在 SQLite 的 `.db` 文件里。每轮开始读取并按 token 预算裁剪，每轮结束后追加写入并按需压缩。
>
> A2A 方面，Agent 通过 peer_directory 注册和发现其他 Agent，比如售后 Agent 可以委托订单 Agent 查询订单事实，运营洞察 Agent 可以委托异常检测 Agent 获取风险项。前端通过 SSE 展示 agent_call、agent_response、tool_call、tool_result 等事件，整个执行链路可追踪。
>
> 项目也有评测闭环，RAG 用 strict Recall@4、Precision@4、MRR 和负样本拒识评估；工具用 success rate 和延迟评估；Agent E2E 用 intent、tool call、grounded answer proxy 评估。整体目标是让大模型不是凭空回答，而是基于真实业务数据、可追溯工具结果和外部知识库生成答案。

