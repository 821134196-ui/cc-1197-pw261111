"""分段执行者（以独立子进程运行，可真实崩溃退出）。

每段流程：读源数据 -> 求值（含依赖运行种子的表达式）-> 按策略持久化 ->
发布到 outbox -> 等下游 ACK。两种持久化策略：

- publish（按段发布，延迟落盘）：先发布，滞后 checkpoint_lag 段才把段结果写入
  checkpoint。崩溃时最近 lag 个“已发布未落盘”的段会丢失，恢复时需重算，
  下游已消费的对应片段必须撤销。
- freeze（冻结中间快照）：发布前先把段结果冻结为快照。已发布段永不丢失，
  恢复时无需撤销；代价是每段多一次同步落盘，下游重建时需重读快照。

崩溃注入：--crash-mid-segment K 表示处理第 K 段时（源数据已读、结果未发布）
进程直接退出，模拟执行者崩溃；内存中未落盘状态全部丢失。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import deque
from pathlib import Path

from .common import (
    EventLog,
    ReadEvent,
    dumps_rows,
    evaluate,
    loads_rows,
    rows_fingerprint,
    write_file_atomic,
)
from .sourcegen import read_segment

ACK_TIMEOUT_S = 60.0


class Manifest:
    """执行者的持久化台账：哪些段已落盘、源段被读过几次、历次尝试记录。"""

    def __init__(self, path: Path):
        self.path = Path(path)
        if self.path.exists():
            self.data = json.loads(self.path.read_text())
        else:
            self.data = {"segments": {}, "reads": {}, "attempts": []}

    def save(self) -> None:
        write_file_atomic(self.path, json.dumps(self.data, indent=1).encode())

    def durable_state(self, seg: int) -> str | None:
        rec = self.data["segments"].get(str(seg))
        return rec["state"] if rec else None

    def durable_record(self, seg: int) -> dict | None:
        return self.data["segments"].get(str(seg))

    def record_durable(self, seg: int, state: str, path: str, rows: int,
                       nbytes: int, fingerprint: str, attempt: int) -> None:
        self.data["segments"][str(seg)] = {
            "state": state, "path": path, "rows": rows, "bytes": nbytes,
            "fingerprint": fingerprint, "attempt": attempt,
        }
        self.save()

    def bump_reads(self, seg: int) -> int:
        """记录一次源段读取，返回此前已读次数（>0 即本次属于重读）。"""
        key = str(seg)
        n = self.data["reads"].get(key, 0)
        self.data["reads"][key] = n + 1
        self.save()
        return n

    def record_attempt(self, attempt: int, seed: int, crashed: bool,
                       crash_mid_segment: int | None) -> None:
        self.data["attempts"].append({
            "attempt": attempt, "seed": seed, "crashed": crashed,
            "crash_mid_segment": crash_mid_segment,
        })
        self.save()


def publish_rows(workdir: Path, attempt: int, seg: int, payload: bytes) -> None:
    """写发布文件并等待下游 ACK（同步消费/背压语义）。"""
    workdir = Path(workdir)
    write_file_atomic(workdir / "outbox" / f"pub_a{attempt}_{seg:03d}.json", payload)
    ack = workdir / "ack" / f"ack_a{attempt}_{seg:03d}"
    deadline = time.monotonic() + ACK_TIMEOUT_S
    while not ack.exists():
        if time.monotonic() > deadline:
            print(f"executor: 等待 {ack.name} 超时", file=sys.stderr)
            os._exit(3)
        time.sleep(0.005)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--attempt", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--strategy", choices=["publish", "freeze"], required=True)
    ap.add_argument("--n-segments", type=int, default=10)
    ap.add_argument("--rows-per-segment", type=int, default=500)
    ap.add_argument("--checkpoint-lag", type=int, default=2)
    ap.add_argument("--crash-mid-segment", type=int, default=None)
    ap.add_argument("--downstream-restarted", action="store_true")
    args = ap.parse_args()

    workdir = Path(args.workdir)
    source_dir = Path(args.source)
    events = EventLog(workdir / "events" / "read_events.jsonl")
    manifest = Manifest(workdir / "manifest.json")
    manifest.record_attempt(args.attempt, args.seed,
                            crashed=args.crash_mid_segment is not None,
                            crash_mid_segment=args.crash_mid_segment)

    # publish 策略：已发布但尚未到落盘时机的段（崩溃即丢失）
    pending: deque[tuple[int, list, bytes]] = deque()

    def persist(seg: int, rows: list, payload: bytes, state: str) -> None:
        sub = "checkpoints" if state == "checkpointed" else "snapshots"
        rel = f"{sub}/seg_{seg:03d}.json"
        size = write_file_atomic(workdir / rel, payload)
        manifest.record_durable(seg, state, rel, len(rows), size,
                                rows_fingerprint(rows), args.attempt)

    for seg in range(args.n_segments):
        state = manifest.durable_state(seg)
        if state in ("checkpointed", "frozen"):
            if args.downstream_restarted:
                # 下游状态也丢失：从 checkpoint/快照重发，无需重算
                rec = manifest.durable_record(seg)
                payload = (workdir / rec["path"]).read_bytes()
                rows = loads_rows(payload)
                events.log(ReadEvent(args.attempt, seg, state,
                                     "rebuild-downstream", len(rows), len(payload)))
                publish_rows(workdir, args.attempt, seg, payload)
            continue

        src, nbytes = read_segment(source_dir, seg)
        prior_reads = manifest.bump_reads(seg)
        events.log(ReadEvent(args.attempt, seg, "source",
                             "initial" if prior_reads == 0 else "re-read",
                             len(src), nbytes))
        rows = [evaluate(t, args.seed) for t in src]

        if args.crash_mid_segment == seg:
            # 崩溃点：源数据已读、结果未发布未落盘，pending 等内存状态丢失
            manifest.save()
            os._exit(1)

        payload = dumps_rows(rows)
        if args.strategy == "freeze":
            persist(seg, rows, payload, "frozen")  # 先冻结，再发布
        publish_rows(workdir, args.attempt, seg, payload)
        if args.strategy == "publish":
            # 先发布，滞后 checkpoint_lag 段再落盘
            pending.append((seg, rows, payload))
            while len(pending) > args.checkpoint_lag:
                old_seg, old_rows, old_payload = pending.popleft()
                persist(old_seg, old_rows, old_payload, "checkpointed")

    # 正常结束：把滞后窗口内已发布的段补落盘
    if args.strategy == "publish":
        while pending:
            old_seg, old_rows, old_payload = pending.popleft()
            persist(old_seg, old_rows, old_payload, "checkpointed")
    manifest.save()


if __name__ == "__main__":
    main()
