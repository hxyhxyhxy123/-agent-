"""一次性脚本：把项目内所有源代码文件中的繁体中文转换为简体中文。

排除 .venv / volumes / data / logs / __pycache__ / uploads / .idea 等非源码目录。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from opencc import OpenCC

ROOT = Path(__file__).resolve().parents[1]

EXCLUDE_DIRS = {
    ".venv", ".git", ".idea", "__pycache__",
    "volumes", "data", "logs", "uploads", "node_modules",
}

INCLUDE_EXT = {
    ".py", ".js", ".ts", ".html", ".htm", ".css", ".md", ".txt",
    ".yml", ".yaml", ".json", ".env", ".cfg", ".ini", ".toml",
}

# .env 并没有扩展名匹配规则，单独按文件名处理
SPECIAL_NAMES = {".env", "Dockerfile", "Makefile"}


def should_process(p: Path) -> bool:
    if any(part in EXCLUDE_DIRS for part in p.parts):
        return False
    if p.name in SPECIAL_NAMES:
        return True
    return p.suffix.lower() in INCLUDE_EXT


def convert_file(p: Path, cc: OpenCC) -> bool:
    try:
        raw = p.read_bytes()
    except Exception as e:
        print(f"[skip] {p}: read fail {e}")
        return False
    # 仅处理 utf-8 文件；不能解码就跳过
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return False
    new_text = cc.convert(text)
    if new_text == text:
        return False
    p.write_bytes(new_text.encode("utf-8"))
    return True


def main() -> None:
    cc = OpenCC("t2s")
    changed = 0
    scanned = 0
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = [d for d in dirnames if d not in EXCLUDE_DIRS]
        for fn in filenames:
            p = Path(dirpath) / fn
            if not should_process(p):
                continue
            scanned += 1
            if convert_file(p, cc):
                changed += 1
                print(f"[t2s] {p.relative_to(ROOT)}")
    print(f"\nscanned={scanned}  changed={changed}")


if __name__ == "__main__":
    main()
