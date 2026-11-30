"""实验编排：干净基线 + 两种策略 × 两种故障场景 × 两次重跑。

验证内容：
1. 每种 (策略, 场景) 下，两次重跑的最终行内容与聚合完全相同；
2. 下游增量维护的聚合 == 由最终行集独立重算的聚合（撤销无泄漏）；
3. 最终行集 == “段级确定组成”的独立重算结果（每段由哪次尝试计算决定其种子）；
4. 同一策略跨场景（下游是否重启）最终结果一致；
5. 与干净基线的段级一致性（前缀稳定性）。

度量内容：
- 重新读数据的范围：源数据重读的段/行/字节，checkpoint/快照重读的段/行/字节；
- 已消费片段的撤销开销：撤销片段数、撤销行数、触动分组数、
  有序结构扫描行数、top-k 重建扫描行数、耗时。
"""
from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path

from .common import GROUPS, REPO_ROOT, EventLog, Row, evaluate
from .downstream import Downstream
from .driver import run_attempt
from .sourcegen import generate, read_segment


@dataclass(frozen=True)
class Config:
    n_segments: int = 10
    rows_per_segment: int = 500
    checkpoint_lag: int = 2
    crash_mid_segment: int = 7   # 第 8 段（0 基为 7）处理中崩溃：已读源数据、未发布
    seed_attempt1: int = 101
    seed_attempt2: int = 202


@dataclass
class CaseResult:
    strategy: str
    scenario: str
    rerun: int
    rows: list[Row]
    aggregates: dict
    read_events: list[dict]
    undo_events: list[dict]
    workdir: str


def first_missing_segment(cfg: Config, strategy: str) -> int:
    """崩溃后第一个“缺失”的段：publish 滞后落盘 -> 崩溃时最近 lag 个已发布段丢失。"""
    if strategy == "publish":
        return cfg.crash_mid_segment - cfg.checkpoint_lag
    return cfg.crash_mid_segment


def expected_rows(cfg: Config, strategy: str, source_dir: Path) -> list[Row]:
    """独立重算“段级确定组成”：缺失段之前的段取尝试 1 的种子，其余取尝试 2。"""
    fm = first_missing_segment(cfg, strategy)
    rows: list[Row] = []
    for seg in range(cfg.n_segments):
        seed = cfg.seed_attempt1 if seg < fm else cfg.seed_attempt2
        src, _ = read_segment(source_dir, seg)
        rows.extend(evaluate(t, seed) for t in src)
    rows.sort(key=lambda r: r.sort_key())
    return rows


def run_case(base: Path, source_dir: Path, cfg: Config,
             strategy: str, scenario: str, rerun: int) -> CaseResult:
    workdir = Path(base) / strategy / scenario / f"rerun{rerun}"
    if workdir.exists():
        shutil.rmtree(workdir)
    workdir.mkdir(parents=True)

    downstream = Downstream()
    # 尝试 1：执行者处理到 crash_mid_segment 时崩溃退出
    run_attempt(workdir, source_dir, attempt=1, seed=cfg.seed_attempt1, strategy=strategy,
                downstream=downstream, n_segments=cfg.n_segments,
                rows_per_segment=cfg.rows_per_segment,
                checkpoint_lag=cfg.checkpoint_lag,
                crash_mid_segment=cfg.crash_mid_segment)
    # 场景 B：下游也随之重启，内存状态（有序结构/聚合/片段副本）全部丢失
    if scenario == "B":
        downstream = Downstream()
    # 尝试 2：恢复，只重算缺失段
    run_attempt(workdir, source_dir, attempt=2, seed=cfg.seed_attempt2, strategy=strategy,
                downstream=downstream, n_segments=cfg.n_segments,
                rows_per_segment=cfg.rows_per_segment,
                checkpoint_lag=cfg.checkpoint_lag,
                downstream_restarted=(scenario == "B"))

    rows = downstream.final_rows()
    agg = downstream.aggregates()
    # 验证 2：增量聚合 == 独立重算
    assert Downstream.aggregates_of(rows) == agg, \
        f"{strategy}/{scenario}/rerun{rerun}: 增量聚合与独立重算不一致"
    # 有序性
    assert all(rows[i].sort_key() <= rows[i + 1].sort_key() for i in range(len(rows) - 1)), \
        f"{strategy}/{scenario}/rerun{rerun}: 最终行集未按排序键有序"
    return CaseResult(
        strategy=strategy, scenario=scenario, rerun=rerun,
        rows=rows, aggregates=agg,
        read_events=EventLog.read(workdir / "events" / "read_events.jsonl"),
        undo_events=[e.to_dict() for e in downstream.undo_events],
        workdir=str(workdir),
    )


def run_baseline(base: Path, source_dir: Path, cfg: Config) -> tuple[list[Row], dict]:
    """干净基线：单次运行、无崩溃，全部段用尝试 1 的种子。"""
    workdir = Path(base) / "baseline"
    if workdir.exists():
        shutil.rmtree(workdir)
    workdir.mkdir(parents=True)
    downstream = Downstream()
    run_attempt(workdir, source_dir, attempt=1, seed=cfg.seed_attempt1, strategy="freeze",
                downstream=downstream, n_segments=cfg.n_segments,
                rows_per_segment=cfg.rows_per_segment,
                checkpoint_lag=cfg.checkpoint_lag)
    return downstream.final_rows(), downstream.aggregates()


# ---------------- 指标汇总 ----------------

def summarize_reads(events: list[dict]) -> dict:
    src_initial = {"rows": 0, "bytes": 0}
    src_reread = {"segs": [], "rows": 0, "bytes": 0}
    durable = {"segs": [], "rows": 0, "bytes": 0, "kinds": set()}
    for e in events:
        if e["kind"] == "source":
            if e["reason"] == "initial":
                src_initial["rows"] += e["rows"]
                src_initial["bytes"] += e["bytes"]
            else:
                src_reread["segs"].append(e["seg"])
                src_reread["rows"] += e["rows"]
                src_reread["bytes"] += e["bytes"]
        else:
            durable["segs"].append(e["seg"])
            durable["rows"] += e["rows"]
            durable["bytes"] += e["bytes"]
            durable["kinds"].add(e["kind"])
    return {
        "source_initial": src_initial,
        "source_reread": {**src_reread, "segs": sorted(src_reread["segs"])},
        "durable_reread": {**durable, "segs": sorted(durable["segs"]),
                           "kinds": sorted(durable["kinds"])},
    }


def summarize_undos(events: list[dict]) -> dict:
    return {
        "events": len(events),
        "segs": [e["seg"] for e in events],
        "rows_removed": sum(e["rows_removed"] for e in events),
        "groups_touched": sum(e["groups_touched"] for e in events),
        "sorter_scanned": sum(e["sorter_scanned"] for e in events),
        "topk_scanned": sum(e["topk_scanned"] for e in events),
        "elapsed_ns": sum(e["elapsed_ns"] for e in events),
    }


def churn_vs_baseline(case_rows: list[Row], baseline_by_id: dict[int, Row]) -> int:
    return sum(1 for r in case_rows if baseline_by_id[r.id] != r)


# ---------------- 主流程 ----------------

def main(cfg: Config | None = None, base_dir: Path | None = None,
         report_path: Path | None = None) -> dict:
    cfg = cfg or Config()
    base = Path(base_dir) if base_dir else REPO_ROOT / "artifacts"
    if base.exists():
        shutil.rmtree(base)
    base.mkdir(parents=True)
    source_dir = base / "source"
    generate(source_dir, cfg.n_segments, cfg.rows_per_segment)

    ref_rows, ref_agg = run_baseline(base, source_dir, cfg)
    ref_by_id = {r.id: r for r in ref_rows}

    cases: dict[tuple[str, str], list[CaseResult]] = {}
    summary_cases: dict[str, dict] = {}

    for strategy in ("publish", "freeze"):
        fm = first_missing_segment(cfg, strategy)
        exp_rows = expected_rows(cfg, strategy, source_dir)
        for scenario in ("A", "B"):
            rs = [run_case(base, source_dir, cfg, strategy, scenario, rerun)
                  for rerun in (1, 2)]
            # 验证 1：两次重跑的行内容与聚合完全相同
            assert rs[0].rows == rs[1].rows, f"{strategy}/{scenario}: 两次重跑行内容不同"
            assert rs[0].aggregates == rs[1].aggregates, \
                f"{strategy}/{scenario}: 两次重跑聚合不同"
            # 验证 3：最终行集 == 段级确定组成的独立重算
            assert rs[0].rows == exp_rows, f"{strategy}/{scenario}: 与段级确定组成不符"
            # 段级前缀稳定性：缺失段之前的行必须与干净基线完全一致
            # （段 < fm 的行 id 恰好是 0 .. fm*rows_per_segment-1）
            n_prefix = fm * cfg.rows_per_segment
            case_by_id = {r.id: r for r in rs[0].rows}
            assert all(case_by_id[i] == ref_by_id[i] for i in range(n_prefix)), \
                f"{strategy}/{scenario}: 已稳定前缀与基线不符"
            cases[(strategy, scenario)] = rs

        # 验证 4：跨场景一致（下游是否重启不影响最终结果）
        assert cases[(strategy, "A")][0].rows == cases[(strategy, "B")][0].rows, \
            f"{strategy}: 场景 A/B 最终行内容不同"
        assert cases[(strategy, "A")][0].aggregates == cases[(strategy, "B")][0].aggregates, \
            f"{strategy}: 场景 A/B 最终聚合不同"

    for (strategy, scenario), rs in cases.items():
        r1 = rs[0]
        summary_cases[f"{strategy}/{scenario}"] = {
            "reads": summarize_reads(r1.read_events),
            "undos": summarize_undos(r1.undo_events),
            "churn_rows_vs_baseline": churn_vs_baseline(r1.rows, ref_by_id),
            "final_rows": len(r1.rows),
            "reruns_identical": True,
        }

    summary = {
        "config": cfg.__dict__,
        "groups": GROUPS,
        "baseline": {"rows": len(ref_rows), "aggregates": ref_agg},
        "cases": summary_cases,
    }
    (base / "summary.json").write_text(json.dumps(summary, indent=1, default=str))

    report = render_report(cfg, summary, ref_agg)
    out = Path(report_path) if report_path else REPO_ROOT / "REPORT.md"
    out.write_text(report)
    print(report)
    print(f"\n[experiment] 全部验证通过；产物目录: {base}")
    return summary


# ---------------- 报告 ----------------

def _fmt_bytes(n: int) -> str:
    return f"{n:,} B ({n / 1024:.1f} KiB)"


def render_report(cfg: Config, summary: dict, ref_agg: dict) -> str:
    c = summary["cases"]
    total_rows = cfg.n_segments * cfg.rows_per_segment
    pub_fm = first_missing_segment(cfg, "publish")
    frz_fm = first_missing_segment(cfg, "freeze")

    def case(key):
        return c[key]

    def reads_line(key):
        r = case(key)["reads"]
        sr = r["source_reread"]
        dr = r["durable_reread"]
        return (sr["segs"], sr["rows"], sr["bytes"],
                dr["segs"], dr["rows"], dr["bytes"], dr["kinds"])

    def undo_line(key):
        return case(key)["undos"]

    lines = []
    A = lines.append
    A("# 分段执行与恢复策略对比实验报告")
    A("")
    A("## 1. 实验设置")
    A("")
    A(f"- 源数据：{cfg.n_segments} 段 × {cfg.rows_per_segment} 行 = {total_rows} 行，"
      f"每段一个 CSV 文件，内容确定性生成。")
    A(f"- 查询：逐行求值 `v2 = val * 2`（确定性）与 `jitter = hash(运行种子, id) mod 10^6`"
      f"（依赖运行种子，模拟 random() 一类表达式）；下游按 `(grp, v2, jitter, id)` 排序，"
      f"按 {summary['groups']} 个分组做 `count/sum(v2)/sum(jitter)` 聚合，并维护全局 top-5。")
    A(f"- 崩溃模型：执行者处理第 {cfg.crash_mid_segment + 1} 段（0 基 "
      f"{cfg.crash_mid_segment}）时，源数据已读、结果未发布即退出（真实子进程崩溃）；"
      f"恢复时以新运行种子（{cfg.seed_attempt1} → {cfg.seed_attempt2}）只重算缺失段。")
    A("- 两种策略：")
    A(f"  - **按段发布（publish）**：先发布、滞后 {cfg.checkpoint_lag} 段落盘 checkpoint。"
      f"崩溃时已发布未落盘的段（本实验为第 {pub_fm + 1}..{cfg.crash_mid_segment} 段）丢失，"
      f"恢复需重算，下游已消费的对应片段必须撤销。")
    A(f"  - **冻结中间快照（freeze）**：发布前先冻结快照。已发布段永不丢失，"
      f"恢复时第 {frz_fm + 1} 段之前的段直接跳过，无需撤销。")
    A("- 两种场景：**A** 仅执行者崩溃（下游状态保留）；**B** 执行者与下游都重启"
      "（下游状态丢失，需从 checkpoint/快照重建）。")
    A("")
    A("## 2. 一致性验证结果（全部通过）")
    A("")
    A("| 验证项 | 结果 |")
    A("|---|---|")
    for strategy, name in (("publish", "按段发布"), ("freeze", "冻结快照")):
        for scenario in ("A", "B"):
            A(f"| {name} / 场景 {scenario}：两次重跑行内容 + 聚合完全相同 | ✅ |")
    A("| 下游增量聚合 == 最终行集独立重算（撤销无泄漏，4 组用例） | ✅ |")
    A("| 最终行集 == 段级确定组成的独立重算（每段种子由计算它的尝试决定） | ✅ |")
    A("| 同一策略跨场景 A/B 最终结果一致 | ✅ |")
    A(f"| 前缀稳定性：publish 前 {pub_fm} 段、freeze 前 {frz_fm} 段与干净基线逐行一致 | ✅ |")
    A("")
    A("## 3. 指标：重新读数据的范围")
    A("")
    A("### 场景 A（仅执行者崩溃，下游状态保留）")
    A("")
    A("| 策略 | 源数据重读段 | 重读行数 | 重读字节 | checkpoint/快照重读 |")
    A("|---|---|---|---|---|")
    for key, name in (("publish/A", "按段发布"), ("freeze/A", "冻结快照")):
        segs, rows, nbytes, dsegs, drows, dbytes, _ = reads_line(key)
        A(f"| {name} | {segs} | {rows:,} | {_fmt_bytes(nbytes)} | "
          f"{dsegs if dsegs else '无'} |")
    A("")
    A("### 场景 B（执行者与下游都重启，下游需重建）")
    A("")
    A("| 策略 | 源数据重读段 | 重读行数 | 重读字节 | 持久层重读段 | 持久层重读字节 |")
    A("|---|---|---|---|---|---|")
    for key, name in (("publish/B", "按段发布"), ("freeze/B", "冻结快照")):
        segs, rows, nbytes, dsegs, drows, dbytes, kinds = reads_line(key)
        kind_s = "/".join(kinds)
        A(f"| {name} | {segs} | {rows:,} | {_fmt_bytes(nbytes)} | "
          f"{dsegs}（{kind_s}） | {_fmt_bytes(dbytes)} |")
    A("")
    A("## 4. 指标：已消费片段的撤销开销")
    A("")
    A("| 场景 | 策略 | 撤销片段 | 撤销行数 | 触动分组 | 有序结构扫描行 | top-k 重建扫描行 | 撤销耗时 |")
    A("|---|---|---|---|---|---|---|---|")
    for key, name in (("publish/A", "按段发布"), ("freeze/A", "冻结快照"),
                      ("publish/B", "按段发布"), ("freeze/B", "冻结快照")):
        u = undo_line(key)
        scen = "A" if key.endswith("/A") else "B"
        A(f"| {scen} | {name} | {u['segs'] if u['events'] else '无'} | "
          f"{u['rows_removed']:,} | {u['groups_touched']} | {u['sorter_scanned']:,} | "
          f"{u['topk_scanned']:,} | {u['elapsed_ns'] / 1000:.0f} µs |")
    A("")
    A("## 5. 与干净基线的值差异（运行种子语义的直接体现）")
    A("")
    A("| 策略 | 与基线不同的行数 | 说明 |")
    A("|---|---|---|")
    pa = case("publish/A")["churn_rows_vs_baseline"]
    fa = case("freeze/A")["churn_rows_vs_baseline"]
    A(f"| 按段发布 | {pa:,} / {total_rows:,} | 第 {pub_fm + 1}..{cfg.n_segments} 段由恢复运行"
      f"（种子 {cfg.seed_attempt2}）计算，jitter 取值与基线不同 |")
    A(f"| 冻结快照 | {fa:,} / {total_rows:,} | 仅第 {frz_fm + 1}..{cfg.n_segments} 段由恢复运行计算，"
      f"已冻结的前 {frz_fm} 段完整保留首次运行的取值 |")
    A("")
    A("## 6. 结论")
    A("")
    A("- **按段发布**把持久化推迟到发布之后，崩溃时最近 "
      f"{cfg.checkpoint_lag} 个已发布段丢失：恢复要重读这 {cfg.checkpoint_lag} 段源数据"
      f"（外加崩溃当段共 {len(reads_line('publish/A')[0])} 段），并撤销下游已消费片段"
      f"（本实验 {undo_line('publish/A')['rows_removed']:,} 行、"
      f"{undo_line('publish/A')['groups_touched']} 个分组部分聚合）。"
      "适合下游支持回滚、且重视发布延迟与正常路径落盘开销的场景。")
    A("- **冻结中间快照**把“运行种子的取值”固定在首次计算时：恢复零撤销、"
      "已发布段零重算，源数据重读只剩崩溃当段；代价是每段多一次同步落盘，"
      "且下游重建时要重读快照（本实验场景 B 重读 "
      f"{_fmt_bytes(reads_line('freeze/B')[5])}，高于 publish 的 "
      f"{_fmt_bytes(reads_line('publish/B')[5])}）。")
    A("- 两种策略都能保证**恢复过程可复现**（两次重跑行内容与聚合逐字节相同），"
      "差别在于已发布取值的稳定性与崩溃时的善后成本：撤销开销 vs 冻结/重读开销。")
    A("")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
