"""公共数据模型、确定性原语与持久化工具。

核心语义：
- 源数据只依赖 row_id，确定可重建；
- 表达式 v2 = val * 2 是确定性的；
- 表达式 jitter 依赖“运行种子”：同一次运行（attempt）内确定，跨运行不同，
  模拟 SQL 中 random() 一类的非确定性表达式；
- jitter 量化为整数（千分比），使下游聚合可以用整数精确回滚（撤销），
  避免浮点非结合性带来的尾差。
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

GROUPS = 8          # 聚合分组数
TOPK = 5            # 全局 top-k
JITTER_MOD = 1_000_000

REPO_ROOT = Path(__file__).resolve().parent.parent


def _u64(*parts: object) -> int:
    h = hashlib.sha256()
    for p in parts:
        h.update(str(p).encode("utf-8"))
        h.update(b"\x00")
    return int.from_bytes(h.digest()[:8], "big")


def source_tuple(row_id: int) -> tuple[int, int, int]:
    """确定性源行 (id, grp, val)。"""
    return (row_id, _u64("grp", row_id) % GROUPS, _u64("src", row_id) % 1000)


def jitter_permille(run_seed: int, row_id: int) -> int:
    """依赖运行种子的表达式取值：同一运行内确定，跨运行不同。"""
    return _u64("jitter", run_seed, row_id) % JITTER_MOD


@dataclass(frozen=True)
class Row:
    id: int
    grp: int
    val: int
    v2: int
    jitter: int

    def sort_key(self) -> tuple[int, int, int, int]:
        return (self.grp, self.v2, self.jitter, self.id)

    def as_list(self) -> list[int]:
        return [self.id, self.grp, self.val, self.v2, self.jitter]

    @staticmethod
    def from_list(xs) -> "Row":
        return Row(int(xs[0]), int(xs[1]), int(xs[2]), int(xs[3]), int(xs[4]))


def evaluate(src: tuple[int, int, int], run_seed: int) -> Row:
    """对源行求值：确定性表达式 v2 与依赖运行种子的 jitter。"""
    rid, grp, val = src
    return Row(rid, grp, val, val * 2, jitter_permille(run_seed, rid))


def rows_fingerprint(rows: list[Row]) -> str:
    """段内容的规范指纹，用于下游校验已消费片段是否仍然有效。"""
    h = hashlib.sha256()
    for r in rows:
        h.update(json.dumps(r.as_list(), separators=(",", ":")).encode())
        h.update(b"\n")
    return h.hexdigest()


def write_file_atomic(path: Path, data: bytes) -> int:
    """tmp + rename + fsync，模拟持久化写入；返回字节数。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    dfd = os.open(str(path.parent), os.O_DIRECTORY)
    try:
        os.fsync(dfd)
    finally:
        os.close(dfd)
    return len(data)


def dumps_rows(rows: list[Row]) -> bytes:
    return ("\n".join(json.dumps(r.as_list(), separators=(",", ":")) for r in rows) + "\n").encode()


def loads_rows(data: bytes) -> list[Row]:
    text = data.decode().strip()
    if not text:
        return []
    return [Row.from_list(json.loads(line)) for line in text.splitlines()]


@dataclass
class ReadEvent:
    """一次数据读取事件：重新读数据范围的度量来源。"""
    attempt: int
    seg: int
    kind: str      # source | checkpoint | frozen
    reason: str    # initial | re-read | rebuild-downstream
    rows: int
    bytes: int

    def to_json(self) -> str:
        return json.dumps(self.__dict__, separators=(",", ":"))


class EventLog:
    """只追加的事件日志（JSONL），写盘即持久。"""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, ev: ReadEvent) -> None:
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(ev.to_json() + "\n")
            f.flush()
            os.fsync(f.fileno())

    @staticmethod
    def read(path: Path) -> list[dict]:
        p = Path(path)
        if not p.exists():
            return []
        return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
