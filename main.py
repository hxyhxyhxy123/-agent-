"""SuperBiz 入口脚本 — PyCharm 直接右键 Run 即可启动。

等价于 `python -m app.main` 或 `uvicorn app.main:app`。
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> None:
    import uvicorn

    from app.config import config

    access_host = "127.0.0.1" if config.host in ("0.0.0.0", "::") else config.host
    print("=" * 60)
    print(f" SuperBiz 启动中  →  http://{access_host}:{config.port}")
    print(f" 顾客端: http://{access_host}:{config.port}/")
    print(f" 商家端: http://{access_host}:{config.port}/admin")
    print(f" 接口文档: http://{access_host}:{config.port}/docs")
    print("=" * 60)

    uvicorn.run(
        "app.main:app",
        host=config.host,
        port=config.port,
        reload=config.debug,
        log_level="info",
    )


if __name__ == "__main__":
    main()
