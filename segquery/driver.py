"""父进程编排：拉起执行者子进程，实时消费其发布的段，处理崩溃与恢复。

下游（本进程）在执行者崩溃后存活；执行者恢复后若重新发布了某段的新版本，
下游先撤销已消费的旧片段再消费新版本（retraction 语义）。
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from .common import REPO_ROOT, loads_rows, rows_fingerprint, write_file_atomic
from .downstream import Downstream, UndoEvent


@dataclass
class AttemptOutcome:
    attempt: int
    returncode: int = -1
    consumed: list[tuple[int, int, int]] = field(default_factory=list)  # (seg, attempt, n_rows)
    undos: list[UndoEvent] = field(default_factory=list)


def _pub_seg(name: str) -> int:
    return int(name.rsplit("_", 1)[1].split(".")[0])


def run_attempt(workdir, source_dir, attempt, seed, strategy, downstream: Downstream,
                n_segments, rows_per_segment, checkpoint_lag,
                crash_mid_segment=None, downstream_restarted=False) -> AttemptOutcome:
    workdir = Path(workdir)
    cmd = [
        sys.executable, "-m", "segquery.executor_worker",
        "--workdir", str(workdir), "--source", str(source_dir),
        "--attempt", str(attempt), "--seed", str(seed), "--strategy", strategy,
        "--n-segments", str(n_segments), "--rows-per-segment", str(rows_per_segment),
        "--checkpoint-lag", str(checkpoint_lag),
    ]
    if crash_mid_segment is not None:
        cmd += ["--crash-mid-segment", str(crash_mid_segment)]
    if downstream_restarted:
        cmd += ["--downstream-restarted"]
    env = dict(os.environ, PYTHONPATH=str(REPO_ROOT))
    logs = workdir / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    with open(logs / f"attempt{attempt}.out", "wb") as out, \
         open(logs / f"attempt{attempt}.err", "wb") as err:
        proc = subprocess.Popen(cmd, cwd=str(REPO_ROOT), env=env, stdout=out, stderr=err)

    outcome = AttemptOutcome(attempt)
    acked: set[int] = set()
    outbox = workdir / "outbox"
    ackdir = workdir / "ack"

    def drain() -> None:
        """消费执行者已发布、下游尚未确认的段（按段号顺序）。"""
        if not outbox.exists():
            return
        for pub in sorted(outbox.glob(f"pub_a{attempt}_*.json")):
            seg = _pub_seg(pub.name)
            if seg in acked:
                continue
            rows = loads_rows(pub.read_bytes())
            fp = rows_fingerprint(rows)
            frag = downstream.consumed(seg)
            if frag is not None:
                if frag.fingerprint == fp:
                    pass  # 内容相同的重复发布，无需撤销
                else:
                    # 同一段的新版本：先撤销已消费旧片段
                    outcome.undos.append(downstream.undo(seg))
                    downstream.consume(seg, attempt, rows)
                    outcome.consumed.append((seg, attempt, len(rows)))
            else:
                downstream.consume(seg, attempt, rows)
                outcome.consumed.append((seg, attempt, len(rows)))
            write_file_atomic(ackdir / f"ack_a{attempt}_{seg:03d}", fp.encode())
            acked.add(seg)

    while proc.poll() is None:
        drain()
        time.sleep(0.005)
    drain()
    outcome.returncode = proc.wait()
    if crash_mid_segment is None and outcome.returncode != 0:
        raise RuntimeError(f"尝试 {attempt} 意外退出 rc={outcome.returncode}，日志见 {logs}")
    if crash_mid_segment is not None and outcome.returncode == 0:
        raise RuntimeError(f"尝试 {attempt} 预期崩溃却正常退出")
    return outcome
