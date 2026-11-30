"""商品描述索引服务 — 从订单中抽取唯一商品描述，索引到 RAG product_descriptions 集合"""

from __future__ import annotations

from loguru import logger

from app.db.connection import get_connection
from app.services.rag_service import rag_service


def index_product_descriptions(force: bool = False) -> int:
    """从 orders 表抽取唯一商品描述索引到向量库。

    Args:
        force: True 时即使已索引也重建
    Returns:
        索引条数
    """
    conn = get_connection()

    # 检查是否已索引
    existed = conn.execute(
        "SELECT COUNT(*) FROM knowledge_chunks WHERE collection = 'product_descriptions'"
    ).fetchone()[0]
    if existed > 0 and not force:
        logger.info(f"[indexer] product_descriptions 已索引 {existed} 条，跳过")
        return 0

    # 抽取唯一商品 + 描述
    rows = conn.execute("""
        SELECT product_name, brand, category, MIN(price) as price,
               MAX(is_hot) as is_hot, description
        FROM orders WHERE description IS NOT NULL AND description != ''
        GROUP BY product_name, brand, category
    """).fetchall()

    texts = []
    metas = []
    for r in rows:
        text = (
            f"商品：{r['brand']} {r['product_name']}\n"
            f"品类：{r['category']}\n"
            f"价格：¥{r['price']:.2f}\n"
            f"是否热门：{'是' if r['is_hot'] else '否'}\n"
            f"描述：{r['description']}"
        )
        texts.append(text)
        metas.append({
            "product_name": r["product_name"],
            "brand": r["brand"],
            "category": r["category"],
            "price": r["price"],
        })

    if not texts:
        logger.warning("[indexer] 没有商品描述可索引")
        return 0

    rag_service.index_texts("product_descriptions", texts, metas)
    logger.info(f"[indexer] 已索引 {len(texts)} 条商品描述")
    return len(texts)


def index_default_service_manual() -> int:
    """如未上传客服手册，预先索引一份预设手册"""
    conn = get_connection()
    existed = conn.execute(
        "SELECT COUNT(*) FROM knowledge_chunks WHERE collection = 'customer_service_manual'"
    ).fetchone()[0]
    if existed > 0:
        return 0

    default_chunks = [
        "退货流程：进入「我的订单 → 退货」，选择原因（不喜欢 / 质量问题 / 多拍 / 其他），上传照片，提交后等待审核。审核通过后按引导寄回，到仓后 24 小时内退款。",
        "退款时效：原路退回。微信 / 支付宝 1-3 个工作日；储蓄卡 / 信用卡 3-7 个工作日。退款金额按实付计算，已用优惠券不退还。",
        "退换货政策：商品签收后 7 天内，未影响二次销售可申请无理由退货。3C 电子保留原包装、配件齐全。",
        "生鲜商品政策：生鲜类商品不适用 7 天无理由退货，但若收到时有腐烂、变质、缺斤少两等品质问题，"
        "客户可在 24 小时内提供照片申请退款，平台核实后 1-2 个工作日内原路退回。",
        "美妆护肤政策：未开封商品 7 天内可退；已使用恕不退换，特殊质量问题（过敏、变质）可凭医疗证明申请。",
        "服装鞋帽政策：吊牌完整、未洗涤未穿著可 7 天无理由。内衣袜子等贴身衣物不支持退换。",
        "物流相关：订单发货后 48 小时无物流更新可联系客服催单。长期物流停滞（>72h）支持退款或补发。",
        "支付与退款：原路退回，微信/支付宝 1-3 工作日，银行卡 3-7 工作日。优惠券订单退款后优惠券失效。",
        "客服话术：先共情（理解您的困扰）→ 确认事实（拉订单/物流）→ 给方案（退款/补发/赔偿）→ 留 SLA。",
        "高价值订单（>5000 元）异常时优先升级人工，避免 LLM 直接做出退款承诺。",
        "投诉升级流程：客户情绪激烈或多次投诉未解决 → 标记 'human_review_required' → 通知主管。",
        "Apple/华为等高价 3C 商品：保修期内走厂商保修，平台仅协助引导，不直接受理保修。",
    ]

    rag_service.index_texts(
        "customer_service_manual", default_chunks,
        metadatas=[{"source": "default_manual"} for _ in default_chunks],
    )
    logger.info(f"[indexer] 已索引 {len(default_chunks)} 条预设客服手册")
    return len(default_chunks)


def index_default_marketing_copy() -> int:
    """预灌一批营销文案，作为推荐 / 闲聊场景的素材。"""
    conn = get_connection()
    existed = conn.execute(
        "SELECT COUNT(*) FROM knowledge_chunks WHERE collection = 'marketing_copy'"
    ).fetchone()[0]
    if existed > 0:
        return 0

    chunks = [
        "618 大促主题：盛夏直降，全场大牌满 300 减 50。3C 电子加赠延保，美妆护肤限量赠品，服装鞋帽满 2 件 8 折。直播间整点抢神券。",
        "新人首单礼：注册即领 30 元无门槛券 + 包邮特权，前 30 天内每周三专属 9 折，覆盖全品类。强调「无门槛、零等待」。",
        "会员日（每月 8 号）：黑卡会员双倍积分、专享秒杀池、生日月 88 折，配合「不止省钱、更懂你」品牌主张。",
        "Apple 产品话术：以旧换新最高补贴 1500，0 息分期 12 期，AppleCare+ 半价。强调正品溯源、官方保修同步。",
        "美妆护肤话术：套装组合更划算，赠送旅行装；皮肤测试小程序导流到顾问 1V1，提升复购。",
        "生鲜爆款话术：今日达 / 次日达，破损包赔，建立「鲜到家、放心吃」心智。配合 SKU 限时秒杀拉新。",
        "服装鞋帽话术：上新 7 天 9.5 折、第二件 5 折，吊牌完整 7 天无理由，鼓励多件凑单。",
        "家居日用话术：组合套装比单买省 25%，强调收纳/省空间。家电系列突出能效与售后上门。",
        "复购召回文案：『XX，您喜欢的 {brand} {category} 又上新了』；离店 30 天用户专属 50 元召回券。",
        "弃单挽回文案：30 分钟内回看推送『为您保留 1 小时』+ 5 元优惠券；24 小时再推一次，超出后释放库存。",
        "直播话术：主播口播必带 3 件套——商品卖点 + 价格锚点 + 限时限量；每 5 分钟一波福袋，停留 ≥ 3 分钟可抽。",
        "社群运营话术：每天 3 条内容 = 1 条种草 + 1 条折扣 + 1 条互动；强调真人答疑与售后秒回。",
    ]
    rag_service.index_texts(
        "marketing_copy", chunks,
        metadatas=[{"source": "default_marketing"} for _ in chunks],
    )
    logger.info(f"[indexer] 已索引 {len(chunks)} 条营销文案")
    return len(chunks)


def index_default_chat_history() -> int:
    """预灌一批典型客服对话片段，让 chat_history 集合可被检索到经验。"""
    conn = get_connection()
    existed = conn.execute(
        "SELECT COUNT(*) FROM knowledge_chunks WHERE collection = 'chat_history'"
    ).fetchone()[0]
    if existed > 0:
        return 0

    chunks = [
        "【退货】客户：商品收到不喜欢，能退吗？  客服：理解您的感受。已签收 7 天内、未影响二次销售可无理由退货。我帮您发起退货单，预计 1-3 个工作日原路退款。",
        "【退款进度】客户：申请退款 3 天了还没到账。  客服：抱歉让您久等。微信/支付宝通常 1-3 个工作日，银行卡 3-7 个工作日。我已加急核实，今日内给您短信反馈。",
        "【生鲜变质】客户：水果到货已经烂了。  客服：非常抱歉。烦请您拍 2 张照片发我，订单 24 小时内可申请全额退款，无需寄回，1-2 个工作日原路退回。",
        "【物流异常】客户：发货 3 天还没动静。  客服：我帮您查到运单已停滞 60 小时，超出 48 小时未更新政策可催单或重发。建议先催单，48 小时仍无更新可申请退款或补发。",
        "【美妆过敏】客户：用了之后皮肤过敏。  客服：很抱歉造成困扰。已使用商品需医院开具相关证明，凭证可申请全额退款并报销门诊费（上限 200 元），请添加专员处理。",
        "【3C 维修】客户：手机屏幕坏了，能保修吗？  客服：Apple 类高价 3C 走厂商保修。我把就近 Apple 授权服务点信息发给您；保内可免费维修，保外需收费。",
        "【投诉升级】客户：你们处理太慢，再不解决我投诉到 12315。  客服：完全理解您的心情，已为您升级到主管处理，2 小时内主动回电；本次给您一张 50 元补偿券作为歉意。",
        "【发票】客户：能开发票吗？  客服：可以的。订单详情页 → 申请发票，可选个人/公司，电子发票 24 小时内邮件发送，纸质发票需 5-7 个工作日邮寄。",
        "【优惠券】客户：用了优惠券退款会退多少？  客服：使用了优惠券的订单，退款按实付金额原路退回，优惠券同时失效（不返还）。如需保留优惠券请取消订单后再补单。",
        "【催单】客户：明天就要用了能加急吗？  客服：我帮您备注加急，并跟仓库优先发货；如本地仓有现货可承诺次日达，跨城建议改快递急件（需补差价 5 元）。",
        "【缺货】客户：下单的爆款显示缺货怎么办？  客服：抱歉缺货。两个方案：① 等待补货（预计 3-5 天，到货优先发您）② 全额退款 + 补 10 元券。请问您倾向哪种？",
        "【尺码不合】客户：买的鞋子小了一码。  客服：吊牌完整未穿可 7 天无理由换货，运费由我们承担。我先帮您下换货单，新尺码到仓后立即发出。",
    ]
    rag_service.index_texts(
        "chat_history", chunks,
        metadatas=[{"source": "default_chat_history"} for _ in chunks],
    )
    logger.info(f"[indexer] 已索引 {len(chunks)} 条客服历史对话")
    return len(chunks)
