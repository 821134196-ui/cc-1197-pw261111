"""segquery 单元测试：python3 -m unittest tests.test_segquery -v"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from segquery.common import Row, evaluate, jitter_permille, source_tuple
from segquery.downstream import Downstream
from segquery.experiment import Config, main
from segquery.sourcegen import generate, read_segment

SMALL = Config(n_segments=6, rows_per_segment=40, checkpoint_lag=1,
               crash_mid_segment=4, seed_attempt1=101, seed_attempt2=202)


class TestDeterminism(unittest.TestCase):
    def test_source_deterministic(self):
        with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
            generate(Path(d1), 3, 10)
            generate(Path(d2), 3, 10)
            for seg in range(3):
                self.assertEqual((Path(d1) / f"seg_{seg:03d}.csv").read_bytes(),
                                 (Path(d2) / f"seg_{seg:03d}.csv").read_bytes())

    def test_jitter_depends_on_run_seed(self):
        same = all(jitter_permille(101, i) == jitter_permille(101, i) for i in range(100))
        self.assertTrue(same)
        diff = sum(1 for i in range(100) if jitter_permille(101, i) != jitter_permille(202, i))
        self.assertGreater(diff, 90)  # 绝大多数取值随运行种子改变

    def test_evaluate_composition(self):
        src = source_tuple(7)
        r1 = evaluate(src, 101)
        r2 = evaluate(src, 202)
        self.assertEqual((r1.id, r1.grp, r1.val, r1.v2), (r2.id, r2.grp, r2.val, r2.v2))
        self.assertNotEqual(r1.jitter, r2.jitter)


class TestDownstreamUndo(unittest.TestCase):
    def _rows(self, seg: int, n: int, seed: int) -> list[Row]:
        return [evaluate(source_tuple(seg * 1000 + i), seed) for i in range(n)]

    def test_consume_undo_roundtrip(self):
        ds = Downstream()
        ds.consume(0, 1, self._rows(0, 30, 101))
        ds.consume(1, 1, self._rows(1, 30, 101))
        ds.consume(2, 1, self._rows(2, 30, 101))
        before = ds.aggregates()
        ev = ds.undo(1)
        self.assertEqual(ev.rows_removed, 30)
        remaining = [r for r in ds.final_rows()]
        self.assertEqual(len(remaining), 60)
        self.assertEqual(ds.aggregates(), Downstream.aggregates_of(remaining))
        ds.undo(0)
        ds.undo(2)
        self.assertEqual(ds.final_rows(), [])
        self.assertEqual(ds.aggregates()["total_rows"], 0)
        self.assertNotEqual(ds.aggregates(), before)

    def test_sorted_after_interleaved_consume(self):
        ds = Downstream()
        for seg in range(4):
            ds.consume(seg, 1, self._rows(seg, 25, 101))
        rows = ds.final_rows()
        self.assertTrue(all(rows[i].sort_key() <= rows[i + 1].sort_key()
                            for i in range(len(rows) - 1)))


class TestRecoveryMatrix(unittest.TestCase):
    """小规模完整矩阵：两种策略 × 两种场景 × 两次重跑（experiment.main 内含全部断言）。"""

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        base = Path(cls._tmp.name)
        cls.summary = main(cfg=SMALL, base_dir=base / "artifacts",
                           report_path=base / "REPORT.md")

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_publish_scenario_A_undo(self):
        u = self.summary["cases"]["publish/A"]["undos"]
        self.assertEqual(u["events"], 1)          # 仅第 3 段（0 基）已发布未落盘
        self.assertEqual(u["segs"], [3])
        self.assertEqual(u["rows_removed"], 40)
        self.assertEqual(u["groups_touched"], 8)

    def test_freeze_scenario_A_no_undo(self):
        u = self.summary["cases"]["freeze/A"]["undos"]
        self.assertEqual(u["events"], 0)
        self.assertEqual(u["rows_removed"], 0)

    def test_scenario_B_no_undo(self):
        for key in ("publish/B", "freeze/B"):
            self.assertEqual(self.summary["cases"][key]["undos"]["events"], 0)

    def test_source_reread_scope(self):
        # publish：重算丢失的第 3 段 + 崩溃当段第 4 段被重读
        self.assertEqual(self.summary["cases"]["publish/A"]["reads"]
                         ["source_reread"]["segs"], [3, 4])
        # freeze：只有崩溃当段第 4 段被重读
        self.assertEqual(self.summary["cases"]["freeze/A"]["reads"]
                         ["source_reread"]["segs"], [4])

    def test_durable_reread_on_downstream_rebuild(self):
        pub = self.summary["cases"]["publish/B"]["reads"]["durable_reread"]
        frz = self.summary["cases"]["freeze/B"]["reads"]["durable_reread"]
        self.assertEqual(pub["segs"], [0, 1, 2])        # checkpoint 0..2
        self.assertEqual(frz["segs"], [0, 1, 2, 3])     # 快照 0..3
        self.assertGreater(frz["bytes"], pub["bytes"])  # 冻结策略重读更多持久层字节

    def test_churn_vs_baseline(self):
        # publish：第 3..5 段由恢复运行计算（120 行，允许极少量 jitter 碰撞）
        self.assertGreaterEqual(self.summary["cases"]["publish/A"]
                                ["churn_rows_vs_baseline"], 115)
        # freeze：仅第 4..5 段（80 行）
        self.assertGreaterEqual(self.summary["cases"]["freeze/A"]
                                ["churn_rows_vs_baseline"], 75)


if __name__ == "__main__":
    unittest.main()
