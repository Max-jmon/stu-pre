"""平台能力回归测试：批次管理 / 异步任务 / 干预闭环 / 版本化迁移 / 请求上下文。

与 test_core.py 的区别：本文件**会写库**，所以每个用例类都在 `backend/app.db` 的
临时副本上跑（copy 一份 → 用完删），保证演示库的 400 人 / 批次历史不被测试污染。
"""
from __future__ import annotations

import shutil
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app import batch_service, jobs                        # noqa: E402
from backend.app import ml_service as M                            # noqa: E402
from backend.app.config import DB_PATH                             # noqa: E402
from backend.app.db import Base                                    # noqa: E402
from backend.app.migrations import ensure_schema                    # noqa: E402
from backend.app.models import Intervention, Prediction, Student   # noqa: E402
from backend.app.routers import predict                           # noqa: E402

ADMIN = SimpleNamespace(id=1, role="admin", student_id=None, username="tester")


def _wait(job, timeout: float = 60.0) -> None:
    deadline = time.time() + timeout
    while job.status in jobs.ACTIVE and time.time() < deadline:
        time.sleep(0.02)
    if job.status in jobs.ACTIVE:
        raise AssertionError(f"任务超时未结束：{job.status}")


class TempDBCase(unittest.TestCase):
    """把演示库复制到临时目录，读写都在副本上。"""

    @classmethod
    def setUpClass(cls):
        cls.tmpdir = Path(tempfile.mkdtemp(prefix="stu-pre-"))
        cls.db_path = cls.tmpdir / "test.db"
        shutil.copy(DB_PATH, cls.db_path)
        cls.engine = create_engine(f"sqlite:///{cls.db_path.as_posix()}",
                                   connect_args={"check_same_thread": False})
        cls.Session = sessionmaker(bind=cls.engine, autoflush=False, autocommit=False)
        cls.db = cls.Session()
        M.get_bundle()                      # 预热模型，避免把冷加载算进超时

    @classmethod
    def tearDownClass(cls):
        cls.db.close()
        cls.engine.dispose()
        shutil.rmtree(cls.tmpdir, ignore_errors=True)


class TestBatch(TempDBCase):
    def test_run_batch_writes_batch_id_and_summary(self):
        """批量落库必须带批次号，且高/中/低三档之和等于总人数。"""
        res = batch_service.run_batch(self.db, model="xgboost", threshold=0.5)
        self.assertTrue(res["batch_id"].startswith("B"), res["batch_id"])
        n_batch = (self.db.query(Prediction)
                   .filter(Prediction.batch_id == res["batch_id"]).count())
        self.assertEqual(n_batch, res["total"])
        self.assertEqual(res["high"] + res["medium"] + res["low"], res["total"])

        # 分档结果必须与按 prob 实时重算一致（防止 SQL 聚合口径漂移）
        probs = [p for p, in (self.db.query(Prediction.prob)
                                .filter(Prediction.batch_id == res["batch_id"]).all())]
        expect_high = sum(1 for p in probs if p >= 0.7)
        expect_alert = sum(1 for p in probs if p >= 0.5)
        self.assertEqual(res["high"], expect_high)
        self.assertEqual(res["medium"], expect_alert - expect_high)

    def test_list_batches_orders_by_insert_and_handles_high_threshold(self):
        """批次列表按写入顺序倒序；threshold>0.7 时中档必须为 0（high_cut 抬高）。"""
        first = batch_service.run_batch(self.db, model="xgboost", threshold=0.5)
        second = batch_service.run_batch(self.db, model="xgboost", threshold=0.8)

        page = batch_service.list_batches(self.db, page=1, size=5)
        self.assertEqual(page["items"][0]["batch_id"], second["batch_id"])
        self.assertIn(first["batch_id"], [i["batch_id"] for i in page["items"]])

        top = page["items"][0]
        self.assertAlmostEqual(top["threshold"], 0.8, places=4)
        self.assertEqual(top["medium"], 0, "threshold>0.7 时「中」档应当为 0")
        self.assertEqual(top["high"], top["alerted"])
        self.assertEqual(top["high"] + top["low"], top["total"])

    def test_batch_detail_compare_with_previous(self):
        """同一参数两轮 → 模型确定性输出，名单变化应为 0（口径一致才可比）。"""
        prev = batch_service.run_batch(self.db, model="xgboost", threshold=0.5)
        cur = batch_service.run_batch(self.db, model="xgboost", threshold=0.5)

        detail = batch_service.batch_detail(self.db, cur["batch_id"])
        self.assertIsNotNone(detail)
        self.assertEqual(detail["batch_id"], cur["batch_id"])
        self.assertIsNotNone(detail["compare"])
        self.assertEqual(detail["compare"]["batch_id"], prev["batch_id"])
        self.assertEqual(detail["compare"]["gained"], 0)
        self.assertEqual(detail["compare"]["cleared"], 0)
        self.assertEqual(detail["compare"]["net"], 0)

    def test_batch_detail_unknown_returns_none(self):
        self.assertIsNone(batch_service.batch_detail(self.db, "B-not-exist"))

    def test_single_prediction_not_in_batch_history(self):
        """单次预测也带 batch_id（便于追溯），但不该混进「批次历史」让教师困惑。"""
        s = self.db.query(Student).order_by(Student.id).first()
        prob = M.predict_student(self.db, s, "xgboost")
        rec = M.save_prediction(self.db, s.id, prob, "xgboost", 0.5)
        rec.batch_id = batch_service.new_batch_id()
        self.db.commit()

        listed = [i["batch_id"] for i in batch_service.list_batches(self.db, size=50)["items"]]
        self.assertNotIn(rec.batch_id, listed, "单次预测不应出现在批次历史里")

        all_ids = [i["batch_id"] for i in
                   batch_service.list_batches(self.db, size=50, include_single=True)["items"]]
        self.assertIn(rec.batch_id, all_ids, "include_single=True 时应能看到单次预测批次")

    def test_prune_keeps_only_latest_batches(self):
        """保留策略：只留最近 keep 批，其余批次的预测行必须被删掉（解决只增不删）。"""
        ids = [batch_service.run_batch(self.db, model="xgboost", threshold=0.5)["batch_id"]
               for _ in range(3)]
        out = batch_service.prune_batches(self.db, keep=1)
        left = {b for b, in (self.db.query(Prediction.batch_id)
                               .filter(Prediction.batch_id.isnot(None))
                               .group_by(Prediction.batch_id).all())}
        self.assertEqual(left, {ids[-1]})
        self.assertGreater(out["deleted_rows"], 0)
        self.assertIn(ids[0], out["deleted_batches"])


class TestAsyncJob(TempDBCase):
    def setUp(self):
        self.registry = jobs.BatchJobRegistry(keep=3)

    def test_job_runs_to_done_and_matches_batch_service(self):
        """异步任务结果必须与同步批量一致（不能为了异步而算错）。"""
        job = self.registry.submit(self.Session, {"model": "xgboost", "threshold": 0.5,
                                                  "code_module": ""})
        _wait(job)
        self.assertEqual(job.status, "done", job.error)
        self.assertEqual(job.progress, 100)
        self.assertIsNotNone(job.batch_id)

        db = self.Session()
        try:
            students = batch_service.select_students(db)
            expect = M.predict_many(db, students, "xgboost")
            rows = (db.query(Prediction.student_id, Prediction.prob)
                      .filter(Prediction.batch_id == job.batch_id).all())
            got = dict(rows)
            self.assertEqual(len(got), len(students))
            for s, p in zip(students, expect):
                self.assertAlmostEqual(got[s.id], p, places=6)
        finally:
            db.close()

    def test_idempotent_while_running(self):
        """同一 key 在运行中重复提交 → 复用同一任务，不会写两遍库。"""
        gate = threading.Event()
        real = batch_service.run_batch

        def slow(*args, **kwargs):
            gate.wait(20)
            return real(*args, **kwargs)

        with mock.patch.object(jobs.batch_service, "run_batch", slow):
            params = {"model": "xgboost", "threshold": 0.5, "code_module": ""}
            j1 = self.registry.submit(self.Session, params, key="same-key")
            j2 = self.registry.submit(self.Session, params, key="same-key")
            self.assertEqual(j1.id, j2.id, "运行中的同 key 任务必须复用")
            self.assertEqual(j2.reused, 1)
            gate.set()
            _wait(j1)

    def test_failure_is_recorded_not_raised(self):
        """任务失败要把错误写进 job，而不是让后台线程静默死掉。"""
        with mock.patch.object(jobs.batch_service, "run_batch",
                               side_effect=RuntimeError("boom")):
            job = self.registry.submit(self.Session, {"model": "xgboost",
                                                      "threshold": 0.5,
                                                      "code_module": ""})
            _wait(job)
        self.assertEqual(job.status, "failed")
        self.assertIn("boom", job.error or "")

    def test_eviction_keeps_running_jobs(self):
        """注册表超容量时只淘汰已完成任务。"""
        done = self.registry.submit(self.Session, {"model": "xgboost", "threshold": 0.5,
                                                   "code_module": ""})
        _wait(done)
        for i in range(4):
            j = self.registry.submit(self.Session, {"model": "xgboost", "threshold": 0.5,
                                                    "code_module": "", "n": i})
            _wait(j)
            self.assertEqual(j.status, "done", j.error)
        self.assertLessEqual(len(self.registry.snapshot()), 3, "注册表不能无限增长")


class TestIntervention(TempDBCase):
    def test_intervention_records_before_and_measures_after(self):
        """干预闭环：记录时快照「干预前概率」，下一轮预测后可算出风险变化。"""
        s = self.db.query(Student).order_by(Student.id).first()
        # 演示库可能已经带干预记录（人工演示过），先清掉该生的记录，避免用例受数据状态影响
        self.db.query(Intervention).filter(Intervention.student_id == s.id).delete()
        self.db.commit()
        batch_service.run_batch(self.db, model="xgboost", threshold=0.5)

        item = predict.add_intervention(
            s.id, SimpleNamespace(action="电话联系", note="已约谈，安排辅导"), self.db, ADMIN)
        self.assertIsNotNone(item.prob_before)
        self.assertIsNone(item.delta, "刚记录时还没有「之后」的预测")
        self.db.refresh(s)
        self.assertEqual(s.intervention_status, "已干预")

        batch_service.run_batch(self.db, model="xgboost", threshold=0.5)   # 下一轮
        out = predict.list_interventions(s.id, self.db, ADMIN)
        self.assertEqual(out["intervention_status"], "已干预")
        self.assertEqual(len(out["items"]), 1)
        first = out["items"][0]
        self.assertIsNotNone(first.prob_after)
        self.assertAlmostEqual(first.delta, round(first.prob_after - first.prob_before, 4),
                               places=4)
        self.assertEqual(out["evaluated"], 1)
        self.assertIsNotNone(out["avg_delta"])

    def test_student_cannot_read_others_interventions(self):
        from fastapi import HTTPException
        s = self.db.query(Student).order_by(Student.id).first()
        other = SimpleNamespace(id=9, role="student", student_id=s.id + 1)
        with self.assertRaises(HTTPException) as ctx:
            predict.list_interventions(s.id, self.db, other)
        self.assertEqual(ctx.exception.status_code, 403)


class TestMigration(unittest.TestCase):
    def test_fresh_db_builds_schema_and_rerun_is_noop(self):
        """全新库：建表 + 补列一步到位；重复执行必须幂等（CI 每次启动都会调）。"""
        tmpdir = Path(tempfile.mkdtemp(prefix="stu-pre-mig-"))
        try:
            engine = create_engine(f"sqlite:///{(tmpdir / 'fresh.db').as_posix()}")
            done = ensure_schema(engine, Base.metadata)
            self.assertTrue(any("batch_id" in d for d in done), done)

            with engine.connect() as conn:
                cols = {r[1] for r in conn.execute(text("PRAGMA table_info(predictions)"))}
                tables = {r[0] for r in conn.execute(
                    text("SELECT name FROM sqlite_master WHERE type='table'"))}
            self.assertIn("batch_id", cols)
            self.assertIn("interventions", tables)
            self.assertIn("_schema_migrations", tables)

            self.assertEqual(ensure_schema(engine, Base.metadata), [], "重复执行不应再应用迁移")
            engine.dispose()
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)


class TestRequestContext(unittest.TestCase):
    def test_request_id_is_generated_and_echoed(self):
        """中间件：客户端没带 X-Request-ID 时生成，带了就透传，并写回响应头。"""
        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        from backend.app.middleware import RequestContextMiddleware

        app = FastAPI()
        app.add_middleware(RequestContextMiddleware)

        @app.get("/api/ping")
        def ping():
            return {"ok": True}

        with TestClient(app) as client:
            r = client.get("/api/ping", headers={"X-Request-ID": "trace-abc123"})
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.headers.get("X-Request-ID"), "trace-abc123")

            r2 = client.get("/api/ping")
            rid = r2.headers.get("X-Request-ID")
            self.assertTrue(rid and len(rid) == 12, rid)


if __name__ == "__main__":
    unittest.main(verbosity=2)
