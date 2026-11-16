"""核心逻辑回归测试（标准库 unittest，无需额外依赖）。

运行：
    python -m unittest discover -s tests -v

前置：已执行 `python backend/seed_db.py`（测试只读演示库，不写数据）。
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app import ml_service as M                      # noqa: E402
from backend.app.db import SessionLocal                      # noqa: E402
from backend.app.models import Prediction, Student, WeeklyRecord  # noqa: E402
from backend.app.routers import analytics, predict           # noqa: E402

ADMIN = SimpleNamespace(id=1, role="admin", student_id=None)


class BaseCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db = SessionLocal()
        cls.students = cls.db.query(Student).order_by(Student.id).limit(30).all()
        M.get_bundle()          # 预热模型，避免把冷加载时间算进断言

    @classmethod
    def tearDownClass(cls):
        cls.db.close()


class TestPredict(BaseCase):
    def test_batch_matches_single(self):
        """批量推理必须与单样本推理数值一致（不能为了快而算错）。"""
        probs = M.predict_many(self.db, self.students, "xgboost")
        self.assertEqual(len(probs), len(self.students))
        for s, p in zip(self.students[:10], probs[:10]):
            single = M.predict_student(self.db, s, "xgboost")
            self.assertAlmostEqual(single, p, places=6,
                                   msg=f"{s.student_code} 批量与单样本结果不一致")

    def test_prob_in_range(self):
        for model in ("xgboost", "lstm"):
            for p in M.predict_many(self.db, self.students, model):
                self.assertGreaterEqual(p, 0.0)
                self.assertLessEqual(p, 1.0)

    def test_risk_level_thresholds(self):
        self.assertEqual(M.risk_level(0.95), "高")
        self.assertEqual(M.risk_level(0.55), "中")
        self.assertEqual(M.risk_level(0.10), "低")
        # 阈值抬高后，同概率不应再被判为高风险
        self.assertEqual(M.risk_level(0.55, threshold=0.8), "低")


class TestSequenceAlignment(BaseCase):
    def test_missing_week_padded_not_shifted(self):
        """0-based 数据（OULAD/seed 约定）：缺周补 0，不能把后面的周整体前移。"""
        recs = [SimpleNamespace(week=0, clicks_total=10.0),
                SimpleNamespace(week=2, clicks_total=30.0)]
        seq = M._to_seq(recs, n_weeks=4, features=["clicks_total"])
        self.assertEqual([r.get("clicks_total", 0) for r in seq], [10.0, 0, 30.0, 0])

    def test_one_based_data_shifted_right(self):
        """1-based 数据（week 最大值为 n_weeks）应整体右移一位。"""
        recs = [SimpleNamespace(week=1, clicks_total=10.0),
                SimpleNamespace(week=4, clicks_total=40.0)]
        seq = M._to_seq(recs, n_weeks=4, features=["clicks_total"])
        self.assertEqual([r.get("clicks_total", 0) for r in seq], [10.0, 0, 0, 40.0])

    def test_last_week_features_not_dropped(self):
        """回归：末周累计特征被清零会让模型把所有人判成高风险。"""
        s = self.students[0]
        rows = (self.db.query(WeeklyRecord).filter(WeeklyRecord.student_id == s.id)
                  .all())
        self.assertTrue(rows, "演示库应有周记录")
        seq = M._to_seq(rows, M.get_bundle().n_weeks, M.get_bundle().dyn_features)
        self.assertTrue(seq[-1], "末周特征不能为空（周次基址错会导致末周丢失）")
        self.assertTrue(any(v for v in seq[-1].values()), "末周特征不能全零")

    def test_at_risk_ratio_matches_ground_truth(self):
        """预测的高风险比例应与真实困难率同量级（防止特征错位导致全员高风险）。"""
        all_students = self.db.query(Student).all()
        probs = M.predict_many(self.db, all_students, "xgboost")
        flag_rate = sum(1 for p in probs if p >= 0.5) / len(probs)
        truth = sum(1 for s in all_students
                    if s.final_result in ("Fail", "Withdrawn")) / len(all_students)
        self.assertLess(abs(flag_rate - truth), 0.25,
                        f"判高风险比例 {flag_rate:.2f} 与真实困难率 {truth:.2f} 偏离过大")


class TestAnalytics(BaseCase):
    def test_risk_distribution_is_per_student(self):
        """风险分布必须按「每人最近一次」统计，合计不得超过学生总数。"""
        s = analytics.summary(self.db, ADMIN)
        self.assertEqual(sum(s["risk_distribution"].values()) <= s["students"], True)
        self.assertLessEqual(sum(s["risk_distribution"].values()), s["students"])

    def test_result_distribution_covers_all_students(self):
        s = analytics.summary(self.db, ADMIN)
        self.assertEqual(sum(s["result_distribution"].values()), s["students"])

    def test_risk_distribution_uses_realtime_threshold(self):
        """风险分布按 prob 以 0.5 阈值实时分档，不读写入时的 risk_level 字段。

        回归：最后一次批量用 threshold=0.8 写入时，存储字段会让「中」档恒为 0，
        与预警名单在 0.5 阈值下的分布对不上。这里用 prob 直接重算并比对。
        """
        from sqlalchemy import func
        s = analytics.summary(self.db, ADMIN)
        latest = (self.db.query(Prediction.student_id, func.max(Prediction.id).label("mid"))
                  .group_by(Prediction.student_id).subquery())
        probs = [p for p, in self.db.query(Prediction.prob)
                 .join(latest, Prediction.id == latest.c.mid).all()]
        expect = {"高": 0, "中": 0, "低": 0}
        for p in probs:
            if p >= 0.7:
                expect["高"] += 1
            elif p >= 0.5:
                expect["中"] += 1
            else:
                expect["低"] += 1
        self.assertEqual(s["risk_distribution"], expect)


class TestAlertsAndHistory(BaseCase):
    def test_alerts_pagination(self):
        page = predict.alerts(threshold=0.5, code_module="", risk_level="", status="",
                              page=1, size=3, db=self.db, user=ADMIN)
        self.assertLessEqual(len(page.items), 3)
        self.assertEqual(page.summary.total, page.total)
        self.assertEqual(page.summary.high + page.summary.medium + page.summary.low,
                         page.summary.total)

    def test_alerts_no_duplicate_students(self):
        """每位学生在一页里只能出现一次（防止时间戳撞车导致 join 出重复行）。"""
        page = predict.alerts(threshold=0.0, code_module="", risk_level="", status="",
                              page=1, size=200, db=self.db, user=ADMIN)
        ids = [it.student_id for it in page.items]
        self.assertEqual(len(ids), len(set(ids)))

    def test_alerts_risk_level_matches_current_threshold(self):
        """预警名单的 risk_level 必须按当前 threshold 实时分档，而非存储字段。"""
        page = predict.alerts(threshold=0.5, code_module="", risk_level="", status="",
                              page=1, size=200, db=self.db, user=ADMIN)
        for it in page.items:
            expect = "高" if it.prob >= 0.7 else ("中" if it.prob >= 0.5 else "低")
            self.assertEqual(it.risk_level, expect,
                             f"{it.student_code} prob={it.prob} 应为 {expect} 实为 {it.risk_level}")
        # 名单里不该出现「低」风险（threshold=0.5 已过滤 prob<0.5）
        self.assertEqual(page.summary.low, 0)

    def test_alerts_risk_level_filter_uses_realtime_cut(self):
        """按等级筛选走 prob 实时口径，而不是存储的 risk_level 字段。"""
        page = predict.alerts(threshold=0.5, code_module="", risk_level="中", status="",
                              page=1, size=200, db=self.db, user=ADMIN)
        for it in page.items:
            self.assertEqual(it.risk_level, "中")
            self.assertGreaterEqual(it.prob, 0.5)
            self.assertLess(it.prob, 0.7)

    def test_history_order_and_delta(self):
        s = self.students[0]
        h = predict.prediction_history(s.id, 50, self.db, ADMIN)
        times = [p["created_at"] for p in h["points"]]
        self.assertEqual(times, sorted(times), "趋势点必须按时间正序")
        if len(h["points"]) >= 2:
            expect = round(h["points"][-1]["prob"] - h["points"][0]["prob"], 4)
            self.assertAlmostEqual(h["delta"], expect, places=4)
        else:
            self.assertIsNone(h["delta"])

    def test_history_matches_db(self):
        s = self.students[0]
        h = predict.prediction_history(s.id, 500, self.db, ADMIN)
        n = self.db.query(Prediction).filter(Prediction.student_id == s.id).count()
        self.assertEqual(len(h["points"]), min(n, 500))


class TestLLMInterpret(BaseCase):
    def test_interpret_endpoint_returns_valid_shape(self):
        """解读接口永远可用：无 Key 时走模板，有 Key 时走 GLM，字段结构一致。"""
        r = predict.interpret(self.students[0].id, self.db, ADMIN)
        self.assertIn(r["source"], ("glm", "template"))
        self.assertTrue(r["summary"])
        self.assertLessEqual(len(r["risk_drivers"]), 3)
        self.assertLessEqual(len(r["suggestions"]), 3)

    def test_template_fallback_when_no_key(self):
        from backend.app import llm_service as L
        if L.LLM_API_KEY:
            self.skipTest("已配置 LLM_API_KEY，模板兜底路径不适用")
        s = self.students[0]
        prob = M.predict_student(self.db, s, "xgboost")
        factors = M.explain_student(self.db, s, top_k=5)["factors"]
        weekly = (self.db.query(WeeklyRecord).filter(WeeklyRecord.student_id == s.id)
                    .order_by(WeeklyRecord.week).all())
        out = L.interpret_student(s, prob, M.risk_level(prob), factors, weekly)
        self.assertEqual(out["source"], "template")

    def test_faithfulness_check_catches_hallucination(self):
        """防幻觉校验：编造证据之外的数字必须被拦截，证据内的数字与小整数放行。"""
        from backend.app import llm_service as L
        ev = {"risk_pct": 87.3, "risk_prob": 0.873, "missing": 4, "avg_score": 52.5,
              "top_factors": [{"label": "x", "contribution": 0.12}]}
        self.assertFalse(L.check_faithful("该生缺交 99 次作业，风险 45.6%", ev))
        self.assertTrue(L.check_faithful("风险 87.3%，缺交 4 次，建议 2 周内面谈", ev))


class TestPermission(BaseCase):
    def test_student_cannot_read_others_history(self):
        from fastapi import HTTPException
        other = SimpleNamespace(id=99, role="student", student_id=self.students[-1].id)
        with self.assertRaises(HTTPException) as ctx:
            predict.prediction_history(self.students[0].id, 50, self.db, other)
        self.assertEqual(ctx.exception.status_code, 403)


if __name__ == "__main__":
    unittest.main(verbosity=2)
