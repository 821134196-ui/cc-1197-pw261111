"""下游消费者：维护有序行集、分组聚合与全局 top-k，支持按片段撤销。

撤销语义：每个已消费片段保留行副本与分组部分聚合（partials）。
撤销时从有序结构剔除片段行、用 partials 精确回滚聚合、重建 top-k，
并记录开销（扫描行数、触动分组数、耗时），即“已消费片段的撤销开销”。
"""
from __future__ import annotations

import bisect
import heapq
import time
from dataclasses import dataclass

from .common import GROUPS, TOPK, Row, rows_fingerprint


@dataclass
class Fragment:
    seg: int
    attempt: int
    fingerprint: str
    rows: list[Row]
    partials: dict[int, list[int]]  # grp -> [count, sum_v2, sum_jitter]


@dataclass
class UndoEvent:
    seg: int
    rows_removed: int
    groups_touched: int
    sorter_scanned: int   # 从有序结构剔除时扫描的行数
    topk_scanned: int     # 重建 top-k 时扫描的行数
    elapsed_ns: int

    def to_dict(self) -> dict:
        return self.__dict__.copy()


class Downstream:
    def __init__(self) -> None:
        self.fragments: dict[int, Fragment] = {}
        self.sorted_rows: list[Row] = []
        self.agg: dict[int, list[int]] = {g: [0, 0, 0] for g in range(GROUPS)}
        self.topk: list[tuple[int, int]] = []  # (jitter, id) 升序，保留前 TOPK 大
        self.undo_events: list[UndoEvent] = []
        self.consume_log: list[tuple[int, int, int]] = []  # (seg, attempt, n_rows)

    # ---- 消费 ----
    def consumed(self, seg: int) -> Fragment | None:
        return self.fragments.get(seg)

    def consume(self, seg: int, attempt: int, rows: list[Row]) -> str:
        if seg in self.fragments:
            raise RuntimeError(f"段 {seg} 已被消费，需先撤销再重新消费")
        partials: dict[int, list[int]] = {}
        for r in rows:
            bisect.insort(self.sorted_rows, r, key=lambda x: x.sort_key())
            p = partials.setdefault(r.grp, [0, 0, 0])
            p[0] += 1
            p[1] += r.v2
            p[2] += r.jitter
            a = self.agg[r.grp]
            a[0] += 1
            a[1] += r.v2
            a[2] += r.jitter
            self._topk_add(r)
        fp = rows_fingerprint(rows)
        self.fragments[seg] = Fragment(seg, attempt, fp, list(rows), partials)
        self.consume_log.append((seg, attempt, len(rows)))
        return fp

    # ---- 撤销 ----
    def undo(self, seg: int) -> UndoEvent:
        t0 = time.perf_counter_ns()
        frag = self.fragments.pop(seg)
        doomed = {r.id for r in frag.rows}
        scanned = len(self.sorted_rows)
        self.sorted_rows = [r for r in self.sorted_rows if r.id not in doomed]
        for g, (c, s2, sj) in frag.partials.items():
            a = self.agg[g]
            a[0] -= c
            a[1] -= s2
            a[2] -= sj
        topk_scanned = len(self.sorted_rows)
        self._rebuild_topk()
        ev = UndoEvent(seg, len(frag.rows), len(frag.partials), scanned,
                       topk_scanned, time.perf_counter_ns() - t0)
        self.undo_events.append(ev)
        return ev

    # ---- top-k ----
    def _topk_add(self, r: Row) -> None:
        bisect.insort(self.topk, (r.jitter, r.id))
        if len(self.topk) > TOPK:
            self.topk.pop(0)

    def _rebuild_topk(self) -> None:
        self.topk = sorted(
            heapq.nlargest(TOPK, ((r.jitter, r.id) for r in self.sorted_rows))
        )

    # ---- 结果 ----
    def final_rows(self) -> list[Row]:
        return list(self.sorted_rows)

    def aggregates(self) -> dict:
        return {
            "groups": {g: tuple(v) for g, v in sorted(self.agg.items())},
            "total_rows": sum(v[0] for v in self.agg.values()),
            "topk_ids": [rid for _, rid in sorted(self.topk, reverse=True)],
        }

    @staticmethod
    def aggregates_of(rows: list[Row]) -> dict:
        """由最终行集独立重算聚合，用于交叉验证增量维护的正确性。"""
        agg = {g: [0, 0, 0] for g in range(GROUPS)}
        for r in rows:
            a = agg[r.grp]
            a[0] += 1
            a[1] += r.v2
            a[2] += r.jitter
        top = heapq.nlargest(TOPK, ((r.jitter, r.id) for r in rows))
        return {
            "groups": {g: tuple(v) for g, v in sorted(agg.items())},
            "total_rows": len(rows),
            "topk_ids": [rid for _, rid in top],
        }
