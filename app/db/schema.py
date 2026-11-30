"""SQLite schema — 以 order.csv 真实数据为核心"""

SCHEMA_STATEMENTS: list[str] = [
    """
    CREATE TABLE IF NOT EXISTS orders (
        order_id        TEXT PRIMARY KEY,
        user_id         TEXT NOT NULL,
        product_id      TEXT NOT NULL,
        order_time      TEXT NOT NULL,
        quantity        INTEGER NOT NULL DEFAULT 1,
        amount          REAL NOT NULL DEFAULT 0,
        payment_method  TEXT,
        promotion_type  TEXT,
        order_status    TEXT NOT NULL,
        shipping_city   TEXT,
        fulfillment_time INTEGER,
        gender          TEXT,
        age             INTEGER,
        user_province   TEXT,
        product_name    TEXT NOT NULL,
        brand           TEXT,
        category        TEXT,
        price           REAL,
        is_hot          INTEGER DEFAULT 0,
        launch_date     TEXT,
        product_province TEXT,
        product_region_level TEXT,
        description     TEXT
    );
    """,
    "CREATE INDEX IF NOT EXISTS idx_orders_user ON orders(user_id);",
    "CREATE INDEX IF NOT EXISTS idx_orders_status ON orders(order_status);",
    "CREATE INDEX IF NOT EXISTS idx_orders_time ON orders(order_time DESC);",
    "CREATE INDEX IF NOT EXISTS idx_orders_category ON orders(category);",
    "CREATE INDEX IF NOT EXISTS idx_orders_brand ON orders(brand);",
    "CREATE INDEX IF NOT EXISTS idx_orders_city ON orders(shipping_city);",

    """
    CREATE TABLE IF NOT EXISTS weekly_report (
        id              INTEGER PRIMARY KEY AUTOINCREMENT,
        week_start      TEXT NOT NULL,
        week_end        TEXT NOT NULL,
        total_orders    INTEGER NOT NULL DEFAULT 0,
        total_revenue   REAL NOT NULL DEFAULT 0,
        avg_order_value REAL NOT NULL DEFAULT 0,
        top_category    TEXT,
        top_brand       TEXT,
        top_city        TEXT,
        delivered_count INTEGER DEFAULT 0,
        cancelled_count INTEGER DEFAULT 0,
        delivered_rate  REAL DEFAULT 0,
        cancelled_rate  REAL DEFAULT 0,
        category_breakdown TEXT,
        sample_order_ids   TEXT,
        notes           TEXT
    );
    """,

    """
    CREATE TABLE IF NOT EXISTS chat_sessions (
        session_id      TEXT PRIMARY KEY,
        created_at      TEXT NOT NULL,
        last_active     TEXT NOT NULL,
        message_count   INTEGER DEFAULT 0,
        context_json    TEXT
    );
    """,

    # ---- 分层记忆：L1 追加式消息行表（取代 context_json 大 blob）----
    """
    CREATE TABLE IF NOT EXISTS chat_messages (
        msg_id          INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id      TEXT NOT NULL,
        role            TEXT NOT NULL,          -- user / assistant
        content         TEXT NOT NULL,
        meta_json       TEXT,
        token_count     INTEGER NOT NULL DEFAULT 0,
        summarized      INTEGER NOT NULL DEFAULT 0,  -- 1 表示已被压缩进 L2 摘要
        created_at      TEXT NOT NULL
    );
    """,
    "CREATE INDEX IF NOT EXISTS idx_chatmsg_session ON chat_messages(session_id, msg_id);",

    # ---- 分层记忆：L2 会话滚动摘要 ----
    """
    CREATE TABLE IF NOT EXISTS chat_summaries (
        session_id          TEXT PRIMARY KEY,
        summary             TEXT NOT NULL DEFAULT '',
        covered_until_msg   INTEGER NOT NULL DEFAULT 0,  -- 已纳入摘要的最大 msg_id
        token_count         INTEGER NOT NULL DEFAULT 0,
        updated_at          TEXT NOT NULL
    );
    """,

    # ---- 分层记忆：L3 跨会话用户画像 / 持久事实 ----
    """
    CREATE TABLE IF NOT EXISTS user_memory (
        user_id         TEXT PRIMARY KEY,
        profile_json    TEXT NOT NULL DEFAULT '{}',  -- 结构化画像（偏好/常购品类/历史诉求）
        summary         TEXT NOT NULL DEFAULT '',    -- 自然语言长期记忆摘要
        token_count     INTEGER NOT NULL DEFAULT 0,
        updated_at      TEXT NOT NULL
    );
    """,

    """
    CREATE TABLE IF NOT EXISTS csr_conversations (
        conv_id         TEXT PRIMARY KEY,
        customer_id     TEXT NOT NULL,
        customer_name   TEXT,
        topic           TEXT,
        status          TEXT NOT NULL DEFAULT 'open',
        priority        TEXT NOT NULL DEFAULT 'normal',
        created_at      TEXT NOT NULL,
        last_active     TEXT NOT NULL,
        assigned_csr    TEXT
    );
    """,
    "CREATE INDEX IF NOT EXISTS idx_csr_status ON csr_conversations(status, last_active DESC);",

    """
    CREATE TABLE IF NOT EXISTS csr_messages (
        msg_id          INTEGER PRIMARY KEY AUTOINCREMENT,
        conv_id         TEXT NOT NULL,
        sender          TEXT NOT NULL,
        content         TEXT NOT NULL,
        ai_assisted     INTEGER NOT NULL DEFAULT 0,
        created_at      TEXT NOT NULL,
        FOREIGN KEY (conv_id) REFERENCES csr_conversations(conv_id) ON DELETE CASCADE
    );
    """,
    "CREATE INDEX IF NOT EXISTS idx_csr_msg_conv ON csr_messages(conv_id, created_at);",
]
