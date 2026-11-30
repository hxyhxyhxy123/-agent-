# SuperBizAgent 面试重点精讲版

> 代码状态：当前实现支持 Milvus 召回及 SQLite 降级；文中的 Rerank 是扩展设计，未接入当前检索链路，历史评测也未使用 Rerank。

这份文档只保留面试最容易被追问的内容，重点讲清楚：

- Router / Supervisor / LangGraph 到底是什么
- RAG 从文档切分、embedding、Milvus 粗召回、Rerank 精排到最终生成的完整流程
- L1 / L2 / L3 上下文记忆怎么存、怎么取、怎么压缩
- 项目里有哪些 Agent、哪些工具、怎么调度
- A2A 是怎么实现和体现的
- FastAPI / SSE / SQLite / Docker 怎么用
- LangChain、ReAct、Function Calling、RAG 评测等常见八股怎么回答

---

# 1. Router、Supervisor、LangGraph 到底是什么？

你一定要把这三者分清楚：

```text
Router：分流器，判断用户问题该去哪。
Supervisor：调度员，决定任务怎么执行。
LangGraph：流程图框架，把 Router、Agent、工具、持久化这些节点组织成可控工作流。
```

一句话记忆：

> Router 解决“去哪儿”，Supervisor 解决“怎么执行”，LangGraph 负责“把整个过程画成可执行的状态图”。

---

## 1.1 Router：判断“这个问题属于哪类”

Router 的核心是意图识别。

项目中的 RouterAgent 会根据用户角色和问题内容，输出结构化结果：

```json
{
  "intent": "after_sales",
  "confidence": 0.86,
  "reasoning": "用户提到退货和商品质量问题"
}
```

项目支持的 intent：

```text
order_query   订单查询
after_sales   售后处理
recommend     商品推荐
data_analysis 商家数据分析
ops_insight   运营洞察/周报
anomaly       异常检测
chitchat      闲聊兜底
```

举例：

用户问：

> 帮我查一下订单 3000001 的物流状态

Router 输出：

```text
intent = order_query
target_agent = OrderServiceAgent
```

用户问：

> 收到的水果坏了，能退款吗？

Router 输出：

```text
intent = after_sales
target_agent = AfterSalesAgent
```

商家问：

> 本月各品类销售额排名怎么看？

Router 输出：

```text
intent = data_analysis
target_agent = DataAnalysisAgent
```

商家问：

> 最近退款和投诉变多了，帮我排查异常

Router 输出：

```text
intent = anomaly
target_agent = AnomalyDetectionAgent
```

---

## 1.2 Router 怎么实现？

项目里 Router 主要是 **LLM 分类 + 规则 fallback**。

LLM 分类：

- 输入用户角色：`customer` 或 `merchant`
- 输入用户问题
- 输出严格 JSON：`intent / confidence / reasoning`

规则 fallback：

- 如果 LLM 调用失败
- 如果 JSON 解析失败
- 如果 intent 不合法
- 如果超时

就走规则兜底。

项目里的典型规则：

```text
1. 问题中有 7 位订单号，优先 order_query
2. customer 不能触发 data_analysis / ops_insight / anomaly
3. 出现“退、退款、退货、投诉、坏了、不能用”等，customer 走 after_sales
4. merchant 出现“异常、风险、投诉变多、退款变多”，走 anomaly
5. merchant 问趋势、周报、建议、洞察，走 ops_insight
6. merchant 普通数据查询，走 data_analysis
```

面试回答：

> Router 不是直接执行业务逻辑，它只做意图判断。项目里要求 Router 输出结构化 JSON，包括 intent、confidence 和 reasoning。如果 LLM 路由失败，会用规则 fallback，比如识别订单号、售后关键词、商家分析关键词。这样可以提高路由稳定性。

---

## 1.3 Supervisor：判断“怎么完成这个任务”

Supervisor 比 Router 更高一层。

Router 只判断方向，Supervisor 要做调度：

```text
1. 加载上下文
2. 调用 Router 判断意图
3. 根据 intent 选择 Agent
4. 把 L1/L2/L3 上下文传给 Agent
5. 收集 Agent 执行过程
6. 持久化本轮对话
7. 输出 complete 事件
```

项目里的 LangGraph 主流程：

```text
load_history
    ↓
route
    ↓
selected_agent
    ↓
persist
    ↓
END
```

对应代码在：

```text
app/agents/supervisor_langgraph.py
```

---

## 1.4 LangGraph 在项目里怎么用？

LangGraph 主要有三个核心概念：

```text
State：共享状态
Node：执行节点
Edge：节点之间的连线
```

项目里的 State 包括：

```python
class SupervisorState(TypedDict, total=False):
    query: str
    session_id: str
    role: str
    user_id: str | None
    history: list[dict]
    route: dict
    intent: str
    extra_context: str
    full_answer: str
    events: list[dict]
    persisted: bool
```

这些字段的作用：

| 字段 | 含义 |
|---|---|
| `query` | 用户问题 |
| `session_id` | 会话 ID |
| `role` | 用户角色，customer / merchant |
| `user_id` | 用户 ID |
| `history` | L1 最近原文上下文 |
| `route` | Router 输出 |
| `intent` | 意图 |
| `extra_context` | L2/L3 等额外上下文 |
| `full_answer` | 最终答案 |
| `events` | SSE 事件 |
| `persisted` | 是否已经持久化 |

面试回答：

> LangGraph 的 State 让各个节点共享同一份结构化状态。比如 load_history 节点写入 history 和 extra_context，route 节点写入 intent，Agent 节点写入 full_answer，persist 节点根据 full_answer 保存会话。这样比手写 if-else 流程更清晰，也方便扩展 checkpoint、人工审核和失败恢复。

---

# 2. 项目完整请求流程

用户发起一次问题后，完整流程是：

```text
前端发送 query/session_id/role/user_id
        ↓
FastAPI /api/chat/stream
        ↓
LangGraph Supervisor
        ↓
load_history：加载 L1/L2/L3 上下文
        ↓
RouterAgent：判断 intent
        ↓
conditional_edges：根据 intent 选择 Agent
        ↓
Specialist Agent：执行 ReAct 工具调用
        ↓
SQL 工具 / RAG 工具 / A2A 协作
        ↓
生成最终回答
        ↓
persist：保存会话，更新记忆
        ↓
SSE 返回 complete
```

前端通过 SSE 能看到：

```text
router
agent_start
thought
tool_call
tool_result
agent_call
agent_response
answer
complete
error
```

这也是项目“可观测”的体现：不是只返回一个答案，而是能看到 Agent 调了什么工具、是否发生 A2A、最终答案依据是什么。

---

# 3. RAG 流程详解：从切片到 Rerank 再到评测

RAG 是面试最容易深挖的部分。你要讲清楚：

```text
文档是什么
怎么切
怎么存
怎么 embedding
怎么召回
怎么 rerank
怎么注入 prompt
怎么评测
怎么降级
```

---

## 3.1 项目里 RAG 索引了哪些内容？

项目里有 4 类知识库：

```text
product_descriptions       商品描述库
customer_service_manual    客服手册库
marketing_copy             营销文案库
chat_history               历史客服对话库
```

---

### 3.1.1 商品描述库 product_descriptions

来源：

```text
orders 表中的商品字段
```

不是用户上传的长文档，而是从订单数据中抽取唯一商品，然后拼成一段结构化文本。

大致内容：

```text
商品：Apple AirPods Pro
品类：3C 电子
价格：1299.00
是否热门：是
描述：主动降噪、空间音频、适合通勤和运动场景
```

用途：

- 商品推荐
- 商品问答
- 商品对比
- 推荐理由生成

---

### 3.1.2 客服手册库 customer_service_manual

内容包括：

```text
退货流程
退款时效
7 天无理由退货
生鲜商品售后
美妆护肤售后
服装鞋帽退换货
物流异常处理
支付退款规则
高价值订单人工升级
投诉升级流程
3C 商品保修
客服话术
```

例子：

```text
退款时效：微信/支付宝 1-3 个工作日，银行卡/信用卡 3-7 个工作日。
生鲜商品：不适用 7 天无理由，但收到时腐烂、变质，可以 24 小时内提交照片申请退款。
高价值订单：超过 5000 元的退款需要升级人工审核，避免 LLM 直接承诺退款。
```

用途：

- 售后政策问答
- 投诉处理
- 退款退货判断
- 客服流程指导

---

### 3.1.3 营销文案库 marketing_copy

内容包括：

```text
618 大促话术
新人首单
会员日
Apple 产品促销
美妆护肤话术
生鲜爆款
服装鞋帽话术
复购召回
弃单挽回
直播话术
社群运营话术
```

用途：

- 推荐理由
- 个性化营销话术
- 商家运营建议

---

### 3.1.4 历史客服对话库 chat_history

内容包括典型客服案例：

```text
退货案例
退款进度案例
生鲜变质案例
物流异常案例
美妆过敏案例
3C 维修案例
投诉升级案例
发票开具案例
优惠券退款案例
尺码换货案例
```

用途：

- 相似案例检索
- 客服经验复用
- 售后回答参考

---

## 3.2 新上传一个大文件后，如何分片和切块？

接口：

```text
POST /api/knowledge/upload
```

代码位置：

```text
app/api/knowledge.py
```

完整流程：

```text
1. FastAPI 接收 UploadFile
2. 校验 collection 是否合法
3. 保存到 uploads/ 目录
4. 读取文本内容
5. 调用 _chunk(text, max_size=600, overlap=80)
6. 得到 chunks
7. 每个 chunk 写入 SQLite knowledge_chunks
8. 如果 Milvus 可用，生成 embedding
9. 写入 Milvus collection
10. 返回 chunks 数量
```

项目里的切片参数：

```text
max_size = 600 字符
overlap = 80 字符
step = 600 - 80 = 520 字符
```

---

## 3.3 切片逻辑具体是什么？

项目切片不是一上来就固定窗口硬切，而是：

```text
先按段落切
再合并短段落
超长段落再固定窗口切
```

伪代码：

```python
def chunk(text, max_size=600, overlap=80):
    paragraphs = text.split("\n\n")
    chunks = []
    buffer = ""

    for paragraph in paragraphs:
        if len(buffer) + len(paragraph) <= max_size:
            buffer += "\n\n" + paragraph
        else:
            if buffer:
                chunks.append(buffer)

            if len(paragraph) > max_size:
                for i in range(0, len(paragraph), max_size - overlap):
                    chunks.append(paragraph[i:i + max_size])
                buffer = ""
            else:
                buffer = paragraph

    if buffer:
        chunks.append(buffer)

    return chunks
```

---

## 3.4 为什么先按段落切？

因为客服手册、营销文案、历史对话通常本来就是按段落组织的。

比如一段客服规则往往是：

```text
生鲜商品不适用 7 天无理由退货，但如果收到时有腐烂、变质、缺斤少两等质量问题，用户可在 24 小时内提供照片申请退款。
```

这一整段最好作为一个 chunk。如果强行按固定长度切，有可能变成：

```text
chunk1：生鲜商品不适用 7 天无理由退货，但如果收到时有腐烂……
chunk2：……用户可在 24 小时内提供照片申请退款。
```

这样会导致检索结果证据不完整。

所以项目优先按段落保留语义完整性。

---

## 3.5 为什么 chunk size 是 600？

面试答法：

> 600 字符是结合客服规则和营销文案长度做的折中。太短会把规则条件和结论切开，导致召回证据不完整；太长会带入过多无关内容，增加 prompt token 成本，也会影响 rerank 和最终生成。600 字符通常可以容纳一条完整售后规则或一段完整营销话术。

比如：

```text
退款问题需要同时包含：
1. 退款方式
2. 退款时间
3. 不同支付方式差异
```

如果 chunk 太小，只召回“退款方式”，没有“退款时间”，模型回答就可能不完整。

---

## 3.6 为什么 overlap 是 80？

面试答法：

> overlap 主要解决边界信息丢失问题。如果一个规则刚好跨越两个 chunk，保留 80 字符重叠可以让前后 chunk 都带上部分上下文。80 字符不会太大，不会造成大量重复，也足够覆盖一句中文规则或关键条件。

例子：

```text
... 微信/支付宝 1-3 个工作日；银行卡/信用卡 3-7 个工作日 ...
```

如果边界刚好切在 “银行卡/信用卡” 前后，没有 overlap 就可能漏掉后半段。加 overlap 后，两个 chunk 都能保留关键上下文。

---

## 3.7 chunk 存在哪里？

chunk 会写入 SQLite：

```text
knowledge_chunks
```

字段：

```text
chunk_id
collection
content
metadata
created_at
```

说明：

- `chunk_id`：由 collection + 文本 md5 生成，避免重复
- `collection`：属于哪个知识库
- `content`：chunk 文本
- `metadata`：来源文件、商品信息等 JSON 字符串
- `created_at`：创建时间

如果 Milvus 可用，还会写入 Milvus：

```text
id
vector
text
metadata
```

---

## 3.8 embedding 如何做？

项目使用：

```text
embedding 模型：text-embedding-v4
向量维度：1024
接口：DashScope OpenAI 兼容接口
```

配置位置：

```text
app/config.py
```

```python
dashscope_embedding_model = "text-embedding-v4"
embedding_dim = 1024
```

流程：

```text
chunk 文本
  ↓
OpenAIEmbeddings / DashScope compatible API
  ↓
1024 维向量
  ↓
写入 Milvus
```

文档入库时：

```python
vectors = emb.embed_documents(texts)
```

查询时：

```python
qvec = emb.embed_query(query)
```

面试回答：

> 文档入库时对每个 chunk 做 embedding，用户查询时也对 query 做 embedding。然后通过向量相似度在 Milvus 中召回语义最相近的 chunk。

---

## 3.9 Milvus 如何检索？

项目 Milvus collection：

```text
product_descriptions
customer_service_manual
marketing_copy
chat_history
```

参数：

```text
dimension = 1024
metric_type = COSINE
```

检索流程：

```text
query
  ↓
query embedding
  ↓
Milvus search
  ↓
返回候选 chunks
```

项目默认最终 `top_k = 4`。

如果加入 Rerank，推荐流程是：

```text
Milvus 粗召回 Top-20
Rerank 精排
最终取 Top-4
```

---

## 3.10 粗排和精排分别是什么？

RAG 里通常分两步：

```text
粗排：embedding 向量检索
精排：rerank 模型重新排序
```

### 粗排：Milvus 向量召回

粗排目标是：

> 尽量把可能相关的候选召回来。

特点：

- 速度快
- 可以在大量文档中快速搜索
- 适合语义召回
- 排序不一定最准确

项目中粗排可以召回：

```text
Top-20 或 Top-50
```

### 精排：Rerank

精排目标是：

> 在候选文档中判断哪个和问题最相关、证据最完整。

Rerank 输入：

```text
(query, chunk1)
(query, chunk2)
(query, chunk3)
...
```

Rerank 输出：

```text
每个 chunk 的相关性分数
```

然后按分数排序，取前 4 个。

---

## 3.11 Rerank 为什么有必要？

向量检索容易出现这种情况：

用户问：

> 退款多久到账？

向量召回可能返回：

```text
1. 退货流程
2. 退款时效
3. 优惠券退款
4. 物流异常退款
```

这些都和“退款”相关，但用户真正需要的是：

```text
退款时效：微信/支付宝 1-3 个工作日，银行卡 3-7 个工作日
```

Rerank 可以让“退款时效”排到最前。

面试回答：

> 向量检索更偏召回，容易召回语义相关但证据不完整的片段。Rerank 会同时看 query 和 chunk 的匹配关系，判断哪个 chunk 更能回答问题，所以通常能提升 MRR 和 Precision@K。

---

## 3.12 Rerank 用什么模型？

可以选择：

```text
bge-reranker-base
bge-reranker-large
bge-reranker-v2-m3
jina-reranker
Cohere Rerank API
自建 cross-encoder reranker
```

推荐面试口径：

> 如果接入生产，我会选择 bge-reranker-v2-m3 或 bge-reranker-large 这类 cross-encoder reranker。先让 Milvus 召回 Top-20，再用 reranker 重排，最后取 Top-4 注入 prompt。

---

## 3.13 RAG 最终如何注入 Prompt？

最终给 LLM 的上下文大致包括：

```text
系统角色说明
用户问题
L1 最近对话
L2 会话摘要
L3 用户画像
RAG Top-4 证据片段
工具调用结果
回答约束
```

RAG 证据可以组织成：

```text
[知识片段 1]
来源：customer_service_manual
内容：微信/支付宝退款 1-3 个工作日，银行卡 3-7 个工作日。

[知识片段 2]
来源：chat_history
内容：用户退款 3 天未到账时，客服建议核对支付方式并说明银行卡可 3-7 个工作日。
```

回答约束：

```text
1. 必须基于知识片段回答
2. 如果知识库没有明确依据，不要编造
3. 涉及退款承诺、高价值订单，需要提示人工审核
4. 回答简洁，并给出下一步操作建议
```

---

## 3.14 Milvus 不可用怎么办？

项目有 SQLite fallback。

fallback 表：

```text
knowledge_chunks
```

fallback 检索方式：

```text
1. 对 query 做关键词拆分
2. 中文短句做 bigram
3. 用 content LIKE ? 查询
4. 按关键词命中数排序
5. 返回 Top-K
```

注意：

> SQLite fallback 不是语义检索，只是关键词/短语检索。它的目标是保证系统离线可用，不是替代 Milvus 的效果。

面试回答：

> Milvus 不可用时，系统不会直接挂掉，而是降级到 SQLite 的 knowledge_chunks 表做关键词召回。这样即使没有向量库，也能回答一部分客服规则问题。

---

## 3.15 RAG 评测怎么做？

项目评测脚本：

```text
scripts/evaluate_metrics.py
```

评测用例：

```text
scripts/eval_cases.json
```

项目不是简单关键词命中，而是 strict evidence match。

比如问题：

> 退款多久到账？

要求召回 chunk 同时满足：

```text
证据组 1：包含“退款”或“退回”
证据组 2：包含“1-3”
证据组 3：包含“3-7”
```

只有一个 chunk 同时满足这些证据组，才算相关。

---

### 3.15.1 Recall@4 怎么算？

定义：

```text
如果 Top-4 中至少有一个 chunk 满足完整证据要求，则该 query 命中。
Recall@4 = 命中的 query 数 / 总 query 数
```

项目指标：

```text
Recall@4 = 85.71%
```

面试回答：

> Recall@4 衡量的是检索器能不能在前 4 个结果里找到正确证据。我们项目里命中标准比较严格，不是任意关键词命中，而是必须满足完整证据组。

---

### 3.15.2 Precision@4 怎么算？

定义：

```text
Precision@4 = Top-4 中相关 chunk 数 / Top-4 返回 chunk 数
```

项目指标：

```text
Precision@4 = 46.43%
```

说明：

> 这说明 Top-4 能召回正确证据，但也有一些冗余或弱相关片段。因此引入 Rerank 后，主要优化目标就是提高 Precision@4 和 MRR。

---

### 3.15.3 MRR 怎么算？

定义：

```text
MRR = Mean Reciprocal Rank
```

如果正确 chunk 排第 1：

```text
得分 = 1
```

排第 2：

```text
得分 = 1/2
```

排第 3：

```text
得分 = 1/3
```

没命中：

```text
得分 = 0
```

所有问题取平均。

项目指标：

```text
MRR = 0.7738
```

面试回答：

> MRR 关注正确证据排得靠不靠前。Rerank 对 MRR 提升通常比较明显，因为它不一定增加召回，但能把正确证据排到更前面。

---

### 3.15.4 负样本评测

项目还做了无关问题拒识：

```text
天气问题
Python 编程问题
```

检查这些问题是否错误召回退款、物流、营销等业务知识。

指标：

```text
noise rejection rate = 100%
```

---

## 3.16 RAG 面试总回答

可以背这一段：

> 项目里的 RAG 有 4 类知识库：商品描述、客服手册、营销文案和历史客服对话。上传文档后，先按段落切分，短段落合并到 600 字符以内，超长段落按 600 字符窗口切，overlap 是 80 字符，避免边界信息丢失。每个 chunk 会写入 SQLite 的 knowledge_chunks 表，同时如果 Milvus 可用，会用 text-embedding-v4 生成 1024 维向量写入 Milvus。查询时先对 query 做 embedding，用 Milvus 进行 Top-20 粗召回，再用 reranker 对 query-chunk pair 打分重排，最后取 Top-4 作为证据注入 prompt。评测上用 strict Recall@4、Precision@4 和 MRR，要求 chunk 包含完整证据组才算命中。

---

# 4. L1/L2/L3 上下文记忆

---

## 4.1 L1/L2/L3 是不是离线保存？

是的，项目里的 L1/L2/L3 都持久化保存到 SQLite。

数据库文件：

```text
data/db/ecommerce.db
```

注意：

> `.db` 是 SQLite 数据库文件，不是 txt 或 json。里面有很多表，表中的某些字段会存文本或 JSON 字符串。

---

## 4.2 L1：工作记忆

保存位置：

```text
chat_messages
```

内容：

```text
最近几轮用户消息和助手回答原文
```

字段：

```text
msg_id
session_id
role
content
meta_json
token_count
summarized
created_at
```

作用：

```text
解决当前对话上下文
解决“这个订单”“刚才那个商品”这类指代
保留最近事实
```

配置：

```text
memory_l1_token_budget = 1500
memory_l1_max_turns = 8
```

---

## 4.3 L2：会话摘要

保存位置：

```text
chat_summaries
```

内容：

```text
当前 session 较早历史的滚动摘要
```

配置：

```text
memory_summary_trigger_tokens = 1500
memory_summary_max_tokens = 400
memory_recent_raw_keep = 4
```

触发时机：

```text
未摘要的 L1 历史超过 1500 tokens
```

处理方式：

```text
1. 保留最近 4 条原文
2. 较旧消息压缩成摘要
3. 摘要写入 chat_summaries
4. 被压缩消息标记 summarized=1
```

摘要保留：

```text
订单号
用户诉求
已确认事实
处理结论
未完成事项
是否需要人工介入
```

---

## 4.4 L3：长期记忆

保存位置：

```text
user_memory
```

按 `user_id` 保存。

内容：

```text
用户历史关注意图
最近一次诉求
累计交互次数
稳定偏好
长期画像摘要
```

配置：

```text
memory_l3_token_budget = 300
```

例子：

```json
{
  "intent_counts": {
    "order_query": 5,
    "after_sales": 2
  },
  "last_query": "订单 3000001 能不能退",
  "interactions": 7
}
```

---

## 4.5 每轮对话如何使用记忆？

每轮开始：

```text
1. 根据 session_id 找 chat_sessions
2. 读取 chat_messages 中 summarized=0 的消息作为 L1
3. 读取 chat_summaries 作为 L2
4. 根据 user_id 读取 user_memory 作为 L3
5. 按 token 预算裁剪
6. 传给 Router 和具体 Agent
```

每轮结束：

```text
1. 写入用户问题
2. 写入助手回答
3. 更新 session last_active
4. 检查是否超过摘要阈值
5. 超过则压缩旧消息到 L2
6. 更新 L3 用户画像
```

---

## 4.6 为什么不直接存 txt 或 json？

面试回答：

> txt/json 文件不方便按 session_id、user_id、collection 做结构化查询，也不好建索引和做并发控制。SQLite 是轻量关系型数据库，可以把原文、摘要、用户画像、知识块都用表管理，查询更方便，也支持 WAL 模式。表里的某些字段本身可以是 JSON 字符串，比如 meta_json、profile_json、metadata。

---

# 5. 7 类 Agent 和工具调配

---

## 5.1 7 类核心 Agent

| 英文类名 | 中文名 | 主要职责 |
|---|---|---|
| RouterAgent | 意图路由 Agent | 判断用户问题属于哪类 |
| OrderServiceAgent | 订单查询 Agent | 查订单、物流、历史订单 |
| AfterSalesAgent | 售后处理 Agent | 退款、退货、投诉、质量问题 |
| RecommendAgent | 商品推荐 Agent | 用户画像 + 商品 RAG + 趋势推荐 |
| DataAnalysisAgent | 数据分析 Agent | 销售、品类、支付、促销分析 |
| OpsInsightAgent | 运营洞察 Agent | 周报、趋势解读、运营建议 |
| AnomalyDetectionAgent | 异常检测 Agent | 退单率、风险、异常检测 |

额外兜底：

| 英文类名 | 中文名 | 主要职责 |
|---|---|---|
| ChitchatAgent | 闲聊兜底 Agent | 无关问题和兜底回答 |

---

## 5.2 工具有哪些？

### 订单类工具

```text
get_order
search_orders
get_user_orders
get_user_profile
```

### 数据分析类工具

```text
stats_overview
sales_trend
category_analysis
payment_analysis
promotion_analysis
```

### 周报类工具

```text
latest_weekly_report
list_weekly_reports
weekly_report_supporting_orders
```

### RAG 工具

```text
search_product_descriptions
search_customer_service_manual
search_marketing_copy
search_chat_history
```

### 异常检测工具

```text
anomaly.detect_rule_based
```

---

## 5.3 Agent 如何绑定工具？

订单 Agent：

```text
get_order
search_orders
get_user_orders
```

售后 Agent：

```text
get_order
search_orders
get_user_orders
search_customer_service_manual
search_product_descriptions
```

推荐 Agent：

```text
get_user_profile
get_user_orders
search_product_descriptions
search_marketing_copy
```

数据分析 Agent：

```text
stats_overview
sales_trend
category_analysis
payment_analysis
promotion_analysis
search_orders
```

运营洞察 Agent：

```text
latest_weekly_report
list_weekly_reports
weekly_report_supporting_orders
sales_trend
category_analysis
```

异常检测 Agent：

```text
stats_overview
category_analysis
search_orders
sales_trend
```

面试回答：

> 工具不是全部挂给一个大 Agent，而是按业务边界分配。这样每个 Agent 的工具权限更清晰，Prompt 更短，工具误调用概率更低，也方便调试。

---

# 6. ReAct、Function Calling、A2A

---

## 6.1 ReAct 是什么？

ReAct = Reasoning + Acting。

经典流程：

```text
Thought -> Action -> Observation -> Thought -> Action -> Observation -> Final Answer
```

项目里的表现：

```text
LLM 判断是否需要工具
    ↓
生成 tool_call
    ↓
后端执行工具
    ↓
工具结果作为 ToolMessage 返回给 LLM
    ↓
LLM 继续判断或生成最终回答
```

项目里每个 BaseAgent 默认最多执行若干轮，例如订单 Agent 4 轮、售后 Agent 5 轮，避免无限循环。

---

## 6.2 Function Calling 是什么？

Function Calling 是结构化工具调用。

项目里工具用 LangChain `@tool` 定义，再用：

```python
self._llm = self._llm.bind_tools(self.tools)
```

绑定到模型。

区别：

```text
ReAct 是 Agent 执行范式
Function Calling 是工具调用接口
```

面试回答：

> 项目内部是 ReAct 风格的工具循环，但具体工具调用通过 Function Calling 实现。模型不会自由拼 SQL，而是按工具 schema 生成参数，后端执行封装好的 Python 函数。

---

## 6.3 A2A 是怎么实现的？

A2A = Agent-to-Agent。

项目里有：

```text
peer_directory
```

它是 Agent 注册表。

启动时注册：

```text
order_service
after_sales
recommend
data_analysis
ops_insight
anomaly
chitchat
```

每个 Agent 可以声明自己能委托谁：

```python
peer_agents = ["order_service"]
```

LLM 可以输出：

```text
<delegate agent="order_service">查询订单 3000001 的状态</delegate>
```

BaseAgent 解析标签，找到目标 Agent，调用目标 Agent 的 `run()`，再把结果注入当前上下文。

---

## 6.4 A2A 例子：售后 Agent 调订单 Agent

用户问：

> 订单 3000001 收到后想退货，帮我判断怎么处理。

流程：

```text
RouterAgent 判断 after_sales
    ↓
Supervisor 调 AfterSalesAgent
    ↓
AfterSalesAgent 发现订单号
    ↓
agent_call -> OrderServiceAgent
    ↓
OrderServiceAgent 调 get_order
    ↓
返回订单状态、商品、金额、履约情况
    ↓
AfterSalesAgent 检索 customer_service_manual
    ↓
结合订单事实 + 售后规则生成方案
```

前端能看到：

```text
agent_call: after_sales -> order_service
agent_response: order_service 返回订单事实
tool_call: search_customer_service_manual
tool_result: 返回售后政策
answer: 最终售后方案
```

防死循环：

```text
最大委托深度 = 2
使用 delegation_stack 检测循环
```

---

# 7. FastAPI、SSE、数据库和 Docker

---

## 7.1 FastAPI 用来做什么？

项目里 FastAPI 负责：

```text
聊天接口
SSE 流式接口
知识库上传
知识库检索
顾客端 API
商家端 API
健康检查
静态页面挂载
```

核心接口：

```text
POST /api/chat/stream
POST /api/chat
POST /api/knowledge/upload
POST /api/knowledge/search
GET  /api/knowledge/collections
```

---

## 7.2 为什么用 SSE？

面试回答：

> 大模型回答和 Agent 执行过程适合服务端持续推送给前端。SSE 是基于 HTTP 的单向流式推送，比 WebSocket 更简单，适合 token 流和 Agent trace 展示。

项目里 SSE 推送：

```text
router
agent_start
tool_call
tool_result
agent_call
agent_response
answer
complete
```

---

## 7.3 SQLite 数据库是什么格式？

数据库文件：

```text
data/db/ecommerce.db
```

`.db` 是 SQLite 数据库文件。

不是直接存 txt/json。

但表里的字段可以是：

```text
普通结构化字段
TEXT 文本
JSON 字符串
```

例如：

```text
chat_messages.content      文本
chat_messages.meta_json    JSON 字符串
user_memory.profile_json   JSON 字符串
knowledge_chunks.content   文本
knowledge_chunks.metadata  JSON 字符串
```

---

## 7.4 Docker 怎么用？

项目有：

```text
Dockerfile
docker-compose.yml
```

Dockerfile 做：

```text
1. 基于 python:3.11-slim
2. 安装依赖
3. 拷贝 app/static/data
4. 暴露 9900
5. 启动 uvicorn
```

docker-compose 有两个服务：

```text
milvus
app
```

Milvus：

```text
image: milvusdb/milvus:v2.4.5
ports: 19530, 9091
volume: milvus_data
```

App：

```text
build: .
ports: 9900:9900
environment:
  MILVUS_HOST=milvus
  MILVUS_PORT=19530
  MILVUS_ENABLED=True
volumes:
  ./data:/app/data
  ./uploads:/app/uploads
```

启动：

```bash
DASHSCOPE_API_KEY=sk-xxx docker compose up -d
```

面试回答：

> Docker 主要用于统一运行环境，并把 FastAPI 应用和 Milvus 一起编排。app 容器通过服务名 `milvus` 访问向量库，data 和 uploads 目录挂载到宿主机，保证 SQLite 数据和上传文件持久化。

---

# 8. 常见八股简答

---

## 8.1 LangChain 是什么？

LangChain 是构建 LLM 应用的框架，提供：

```text
LLM 封装
Prompt
Messages
Tools
Agent
Retriever
Memory
Callback
```

项目中主要用：

```text
ChatOpenAI
OpenAIEmbeddings
@tool
bind_tools
SystemMessage / HumanMessage / ToolMessage
```

---

## 8.2 LangGraph 和 LangChain Chain 区别？

面试回答：

> LangChain Chain 更适合固定线性流程，比如 prompt -> LLM -> parser。LangGraph 更适合有状态、多节点、条件跳转和循环控制的复杂 Agent 工作流。我的项目有 Router、Supervisor、多 Agent、工具调用和上下文持久化，所以用 LangGraph 更合适。

---

## 8.3 RAG 如何防幻觉？

回答：

```text
1. 使用外部知识库检索证据
2. 用 rerank 提高证据相关性
3. prompt 要求基于证据回答
4. 无证据时说明无法确认
5. 工具结果优先于模型记忆
6. 记录检索结果和工具调用链路，方便回溯
```

---

## 8.4 SQL 注入怎么防？

回答：

> 项目不让 LLM 直接写 SQL，而是调用封装好的工具。工具内部使用参数化查询，比如 `WHERE order_id = ?`，用户输入作为参数传入，而不是拼接 SQL 字符串。

---

## 8.5 SQLite 和 MySQL 区别？

SQLite：

```text
轻量
本地文件
部署简单
适合 demo、单机、小规模
```

MySQL：

```text
服务端数据库
并发能力更强
权限、事务、备份更完善
适合生产环境
```

项目回答：

> 当前项目为了本地可运行使用 SQLite。如果生产化，会把订单、用户、会话、日志迁移到 MySQL 或 PostgreSQL，把热点缓存和任务状态放到 Redis。

---

## 8.6 top 命令怎么看？

常用：

```bash
top
top -p PID
top -H -p PID
```

看：

```text
load average
CPU 使用率
内存
Swap
PID
%CPU
%MEM
RES
COMMAND
```

快捷键：

```text
P 按 CPU 排序
M 按内存排序
c 显示完整命令
1 显示每个 CPU 核心
k kill 进程
```

---

# 9. 最终面试总回答

可以背这一版：

> 我这个项目是一个电商 Multi-Agent 系统，后端用 FastAPI，Agent 编排用 LangGraph，数据存在 SQLite，知识检索用 Milvus + RAG。用户问题进入后，Supervisor 先加载 L1/L2/L3 上下文，再由 Router 判断意图，分发给订单、售后、推荐、数据分析、运营洞察或异常检测 Agent。每个 Agent 内部使用 ReAct + Function Calling 调用工具，工具包括订单查询、用户画像、销售趋势、品类分析、支付分析、客服手册检索、商品描述检索等。
>
> RAG 方面，我们有商品描述、客服手册、营销文案、历史客服对话四类知识库。上传文档后先按段落切分，短段落合并到 600 字符以内，超长段落按 600 字符窗口切，overlap 是 80 字符。chunk 会写入 SQLite，也会用 text-embedding-v4 生成 1024 维向量写入 Milvus。查询时先 Milvus 粗召回 Top-20，再用 reranker 对 query 和 chunk 做精排，最后取 Top-4 注入 prompt。评测用 strict Recall@4、Precision@4 和 MRR，要求命中的 chunk 包含完整证据组。
>
> 记忆方面，我们做了 L1/L2/L3。L1 是最近原文，存在 chat_messages；L2 是会话摘要，存在 chat_summaries；L3 是用户长期画像，存在 user_memory。这些都持久化在 SQLite 的 `.db` 文件里。每轮开始加载并按 token 预算裁剪，每轮结束写入新消息并按需压缩。
>
> A2A 方面，Agent 通过 peer_directory 注册和发现，比如售后 Agent 可以委托订单 Agent 查询订单事实，运营洞察 Agent 可以委托异常检测 Agent 获取风险项。前端通过 SSE 展示 agent_call、agent_response、tool_call、tool_result，所以整个 Agent 执行过程是可追踪的。

