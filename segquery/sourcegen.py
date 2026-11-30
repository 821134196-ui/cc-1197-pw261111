"""源数据：按段生成 CSV 文件，执行者按段读取（读取范围可度量）。"""
from __future__ import annotations

from pathlib import Path

from .common import source_tuple


def segment_path(source_dir: Path, seg: int) -> Path:
    return Path(source_dir) / f"seg_{seg:03d}.csv"


def generate(source_dir: Path, n_segments: int, rows_per_segment: int) -> None:
    source_dir = Path(source_dir)
    source_dir.mkdir(parents=True, exist_ok=True)
    for seg in range(n_segments):
        lines = []
        for i in range(rows_per_segment):
            rid = seg * rows_per_segment + i
            _, grp, val = source_tuple(rid)
            lines.append(f"{rid},{grp},{val}")
        segment_path(source_dir, seg).write_text("\n".join(lines) + "\n")


def read_segment(source_dir: Path, seg: int) -> tuple[list[tuple[int, int, int]], int]:
    """读取一个源段，返回 (行列表, 字节数)。"""
    data = segment_path(source_dir, seg).read_bytes()
    rows = []
    for line in data.decode().splitlines():
        if line.strip():
            a, b, c = line.split(",")
            rows.append((int(a), int(b), int(c)))
    return rows, len(data)
