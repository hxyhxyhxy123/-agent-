"""SQLite 连接管理"""

from __future__ import annotations

import os
import sqlite3
import threading
from pathlib import Path
from typing import Optional

from loguru import logger
from app.db.schema import SCHEMA_STATEMENTS

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DB_DIR = PROJECT_ROOT / "data" / "db"
DB_PATH = Path(os.environ.get("SUPERBIZ_DB_PATH", DB_DIR / "ecommerce.db"))

_local = threading.local()


def _create_connection() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False, timeout=10.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute("PRAGMA synchronous = NORMAL;")
    return conn


def get_connection() -> sqlite3.Connection:
    conn: Optional[sqlite3.Connection] = getattr(_local, "conn", None)
    if conn is None:
        conn = _create_connection()
        _local.conn = conn
    return conn


def _migrate_weekly_report(conn: sqlite3.Connection) -> bool:
    """检测 weekly_report 是否缺少新版字段（top_city / category_breakdown / sample_order_ids 等）。

    缺字段时直接 DROP 重建（数据可由 seed_weekly_reports 从 orders 重新生成，无丢失风险）。
    """
    try:
        cols = {r[1] for r in conn.execute("PRAGMA table_info(weekly_report)").fetchall()}
    except Exception:
        return False
    needed = {"top_city", "delivered_count", "cancelled_count",
              "category_breakdown", "sample_order_ids"}
    if cols and not needed.issubset(cols):
        logger.warning("[DB] weekly_report schema 已过时，DROP 后将由 seed 重新生成")
        conn.execute("DROP TABLE weekly_report")
        conn.commit()
        return True
    return False


def _migrate_chat_history(conn: sqlite3.Connection) -> int:
    """一次性把旧版 chat_sessions.context_json 里的 history 回填进 chat_messages 行表。

    幂等：只迁移在 chat_messages 中尚无任何记录的会话，迁移后原 context_json 保留
    （不删除，便于回滚）。返回迁移的消息条数。
    """
    import json
    from datetime import datetime

    try:
        rows = conn.execute(
            "SELECT session_id, context_json FROM chat_sessions WHERE context_json IS NOT NULL"
        ).fetchall()
    except Exception:
        return 0

    migrated = 0
    for row in rows:
        sid = row["session_id"]
        existing = conn.execute(
            "SELECT 1 FROM chat_messages WHERE session_id = ? LIMIT 1", (sid,)
        ).fetchone()
        if existing:
            continue  # 已迁移过，跳过
        try:
            ctx = json.loads(row["context_json"] or "{}")
        except Exception:
            continue
        for h in ctx.get("history", []):
            content = h.get("content", "")
            if not content:
                continue
            conn.execute(
                """INSERT INTO chat_messages
                   (session_id, role, content, meta_json, token_count, summarized, created_at)
                   VALUES (?,?,?,?,?,0,?)""",
                (sid, h.get("role", "user"), content,
                 json.dumps(h.get("meta", {}), ensure_ascii=False), 0,
                 h.get("ts") or datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
            )
            migrated += 1
    if migrated:
        conn.commit()
        logger.info(f"[DB] migrated {migrated} legacy messages into chat_messages")
    return migrated


def init_database(seed_if_empty: bool = True) -> None:
    conn = get_connection()
    weekly_recreated = _migrate_weekly_report(conn)
    from app.services.returns import SCHEMA as return_schema
    from app.services.commerce_gateway import CHECKPOINT_DDL, STEPS_DDL
    for ddl in [*SCHEMA_STATEMENTS, *return_schema, CHECKPOINT_DDL, STEPS_DDL]:
        conn.execute(ddl)
    conn.commit()
    from app.services.rag_service import rag_service
    rag_service.initialize_sqlite()
    _migrate_chat_history(conn)
    logger.info(f"[DB] schema ready: {DB_PATH}")

    if seed_if_empty:
        count = conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0]
        if count == 0:
            from app.db.seed import seed_all
            result = seed_all(conn)
            logger.info(f"[DB] seed complete: {result}")
        else:
            logger.info(f"[DB] {count} orders exist, skip orders seed")
            if weekly_recreated:
                from app.db.seed import seed_weekly_reports
                n = seed_weekly_reports(conn)
                logger.info(f"[DB] weekly_report regenerated: {n} rows")
