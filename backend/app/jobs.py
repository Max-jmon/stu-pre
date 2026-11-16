"""异步批量预测任务：单进程内存注册表 + 后台线程 + 进度上报。

为什么不上 Celery / ARQ：演示规模（400 人，一次矩阵推理约 0.15s）用后台线程足够，
引入 broker 只会多一个部署组件。**已知边界**（面试会问，如实说）：
- 注册表在进程内存里，uvicorn 开多 worker 时各 worker 看不到彼此的任务，
  因此演示路线固定单 worker；多实例部署要换 Redis 存任务状态或直接上任务队列。
- 任务不持久化，进程重启后未完成的任务丢失。
"""
from __future__ import annotations

import logging
import threading
import uuid
from collections import OrderedDict
from datetime import datetime

from . import batch_service
from .config import BATCH_RETENTION, JOB_KEEP

log = logging.getLogger("app.jobs")

ACTIVE = ("queued", "running")


class BatchJob:
    def __init__(self, params: dict, key: str | None = None):
        self.id = uuid.uuid4().hex[:12]
        self.params = dict(params)
        self.key = key
        self.status = "queued"
        self.stage = "queued"
        self.progress = 0
        self.total = 0
        self.batch_id: str | None = None
        self.result: dict | None = None
        self.error: str | None = None
        self.reused = 0                  # 幂等命中次数（同一 key 的重复提交被合并）
        self.created_at = datetime.utcnow()
        self.started_at: datetime | None = None
        self.finished_at: datetime | None = None

    @property
    def elapsed(self) -> float | None:
        if not self.started_at:
            return None
        end = self.finished_at or datetime.utcnow()
        return round((end - self.started_at).total_seconds(), 3)

    def as_dict(self) -> dict:
        return {"job_id": self.id, "status": self.status, "stage": self.stage,
                "progress": self.progress, "total": self.total, "batch_id": self.batch_id,
                "params": self.params, "error": self.error, "reused": self.reused,
                "elapsed": self.elapsed, "created_at": self.created_at,
                "finished_at": self.finished_at, "result": self.result}


class BatchJobRegistry:
    def __init__(self, keep: int = JOB_KEEP):
        self.keep = max(1, keep)
        self._jobs: "OrderedDict[str, BatchJob]" = OrderedDict()
        self._lock = threading.Lock()

    # ---------- 对外 ----------
    def submit(self, session_factory, params: dict, key: str | None = None) -> BatchJob:
        """提交一个批量任务。

        幂等：同一 key 且仍在排队/运行的任务直接复用，不再起第二个线程——
        教师手抖连点两下「一键批量」不会把预测表写两遍。
        已完成的任务不复用（允许用同样参数重跑一轮新批次）。
        """
        with self._lock:
            if key:
                for job in self._jobs.values():
                    if job.key == key and job.status in ACTIVE:
                        job.reused += 1
                        log.info("批量任务幂等命中 job=%s key=%s", job.id, key)
                        return job
            job = BatchJob(params, key)
            self._jobs[job.id] = job
            self._evict_locked()
        threading.Thread(target=self._run, args=(job, session_factory),
                         name=f"batch-{job.id}", daemon=True).start()
        log.info("批量任务已提交 job=%s params=%s", job.id, params)
        return job

    def get(self, job_id: str) -> BatchJob | None:
        with self._lock:
            return self._jobs.get(job_id)

    def snapshot(self) -> list[dict]:
        with self._lock:
            return [j.as_dict() for j in reversed(self._jobs.values())]

    # ---------- 内部 ----------
    def _evict_locked(self) -> None:
        """只淘汰已完成/失败的任务，正在跑的一律保留。"""
        if len(self._jobs) <= self.keep:
            return
        for jid in list(self._jobs.keys()):
            if len(self._jobs) <= self.keep:
                break
            if self._jobs[jid].status not in ACTIVE:
                self._jobs.pop(jid, None)

    def _run(self, job: BatchJob, session_factory) -> None:
        job.status = "running"
        job.started_at = datetime.utcnow()
        db = session_factory()
        try:
            def on_stage(stage: str, pct: int) -> None:
                job.stage, job.progress = stage, pct

            res = batch_service.run_batch(
                db, model=job.params.get("model", "xgboost"),
                threshold=float(job.params.get("threshold", 0.5)),
                code_module=job.params.get("code_module") or None,
                on_stage=on_stage)
            job.batch_id, job.total, job.result = res["batch_id"], res["total"], res
            if BATCH_RETENTION > 0:
                job.result["pruned"] = batch_service.prune_batches(db, BATCH_RETENTION)
            job.status, job.stage, job.progress = "done", "done", 100
            log.info("批量任务完成 job=%s batch=%s total=%d 耗时=%ss",
                     job.id, job.batch_id, job.total, job.elapsed)
        except Exception as exc:                      # noqa: BLE001 —— 任务失败不能让线程静默死掉
            db.rollback()
            job.status, job.stage = "failed", "failed"
            job.error = str(exc)[:300]
            log.exception("批量任务失败 job=%s", job.id)
        finally:
            job.finished_at = datetime.utcnow()
            db.close()


registry = BatchJobRegistry()
