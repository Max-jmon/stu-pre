"""批量预警服务层：批次号、批量推理落库、批次汇总/对比、保留策略。

放在 service 层的原因：同一段逻辑要被三种调用方复用——
同步接口、异步任务（后台线程）、启动后可手动触发的清理，
如果写在路由函数里就会出现「异步任务 import 路由」的反向依赖。
"""
from __future__ import annotations

import logging
import uuid
from datetime import datetime

from sqlalchemy import case, func
from sqlalchemy.orm import Session

from .ml_service import predict_many, risk_level
from .models import Prediction, Student

log = logging.getLogger("app.batch")


def new_batch_id(now: datetime | None = None) -> str:
    """批次号：B + 秒级时间戳 + 4 位随机，人可读又能一眼看出写入时间。"""
    now = now or datetime.utcnow()
    return f"B{now.strftime('%Y%m%d%H%M%S')}{uuid.uuid4().hex[:4].upper()}"


def select_students(db: Session, code_module: str | None = None) -> list[Student]:
    q = db.query(Student)
    if code_module:
        q = q.filter(Student.code_module == code_module)
    return q.order_by(Student.id).all()


def _levels(total: int, n_above: int, n_high70: int, threshold: float) -> tuple[int, int, int]:
    """把 SQL 出来的两个计数还原成 高/中/低。

    口径与 ``ml_service.risk_level`` 完全一致：high_cut = max(threshold, 0.7)。
    同一批次内 threshold 是常量，因此可以用两个聚合值反推，不必逐行读进内存。
    """
    high = n_above if threshold > 0.7 else n_high70
    medium = max(0, n_above - high)
    low = max(0, total - n_above)
    return high, medium, low


def run_batch(db: Session, *, model: str = "xgboost", threshold: float = 0.5,
              code_module: str | None = None, batch_id: str | None = None,
              on_stage=None) -> dict:
    """跑一轮批量预测并落库，返回汇总（含批次号）。

    on_stage(stage, percent) 用于给异步任务上报进度，同步调用时传 None。
    耗时的大头在 predict_many（一次 SQL + 一次矩阵推理），写库是单事务 add_all。
    """
    students = select_students(db, code_module)
    if not students:
        raise ValueError("没有可预测的学生")

    batch_id = batch_id or new_batch_id()
    if on_stage:
        on_stage("predicting", 20)

    probs = predict_many(db, students, model)

    if on_stage:
        on_stage("writing", 80)

    records = []
    for s, prob in zip(students, probs):
        records.append(Prediction(student_id=s.id, prob=prob, model=model,
                                  risk_level=risk_level(prob, threshold),
                                  threshold=threshold, batch_id=batch_id))
    db.add_all(records)
    db.commit()

    results = [{"student_id": s.id, "student_code": s.student_code, "name": s.name,
                "code_module": s.code_module, "prob": round(float(p), 4),
                "risk_level": risk_level(float(p), threshold)}
               for s, p in zip(students, probs)]
    results.sort(key=lambda x: -x["prob"])
    # 分档用未四舍五入的原始概率：边界上的 0.49996 舍成 0.5 会让汇总与库内重算对不上
    high, medium, low = _levels(len(probs),
                                sum(1 for p in probs if p >= threshold),
                                sum(1 for p in probs if p >= 0.7), threshold)
    log.info("批量完成 batch=%s model=%s threshold=%.2f 共 %d 人 高%d/中%d/低%d",
             batch_id, model, threshold, len(results), high, medium, low)
    return {"batch_id": batch_id, "total": len(results), "high": high, "medium": medium,
            "low": low, "threshold": threshold, "model": model, "top": results[:50]}


def _batch_agg(db: Session):
    """批次聚合查询：人数、达到阈值人数、≥0.7 人数、时间、模型、阈值。

    排序用 min(id) 而不是 created_at：批量写库同秒会撞车，自增 id 单调唯一。
    """
    return (db.query(Prediction.batch_id.label("batch_id"),
                     func.min(Prediction.created_at).label("created_at"),
                     func.count(Prediction.id).label("n"),
                     func.sum(case((Prediction.prob >= Prediction.threshold, 1), else_=0))
                     .label("n_above"),
                     func.sum(case((Prediction.prob >= 0.7, 1), else_=0)).label("n_high70"),
                     func.min(Prediction.model).label("model"),
                     func.max(Prediction.threshold).label("threshold"),
                     func.min(Prediction.id).label("first_id"))
            .filter(Prediction.batch_id.isnot(None))
            .group_by(Prediction.batch_id))


def _row_to_item(row) -> dict:
    total, n_above, n_high70 = int(row.n or 0), int(row.n_above or 0), int(row.n_high70 or 0)
    threshold = float(row.threshold or 0.5)
    high, medium, low = _levels(total, n_above, n_high70, threshold)
    return {"batch_id": row.batch_id, "created_at": row.created_at, "model": row.model,
            "threshold": threshold, "total": total, "alerted": n_above,
            "high": high, "medium": medium, "low": low}


def list_batches(db: Session, page: int = 1, size: int = 20,
                 include_single: bool = False) -> dict:
    """批次历史。

    默认只列「批量批次」（人数 ≥ 2）：单次预测也带 batch_id 便于追溯，
    但它跟批量不是一回事，混在列表里会出现「1 人批次 + 无法对比」的噪声行。
    """
    base = _batch_agg(db)
    if not include_single:
        base = base.having(func.count(Prediction.id) > 1)
    total = base.count()
    rows = (base.order_by(func.min(Prediction.id).desc())
                .offset((page - 1) * size).limit(size).all())
    return {"total": total, "items": [_row_to_item(r) for r in rows]}


def _batch_probs(db: Session, batch_id: str) -> dict[int, float]:
    return {sid: float(p) for sid, p in
            db.query(Prediction.student_id, Prediction.prob)
              .filter(Prediction.batch_id == batch_id).all()}


def _prev_batch_id(db: Session, batch_id: str) -> str | None:
    """上一批次 = **同一规模**（人数相同）且更早的批次里最新的那个。

    只跟同规模批次比：单次预测只写 1 行、按课程筛选只跑几十人，
    拿它们跟「全体 400 人」比会得出「新进 78 人」这种没有意义的结论。
    """
    cur = (db.query(func.min(Prediction.id), func.count(Prediction.id))
             .filter(Prediction.batch_id == batch_id).first())
    if cur is None or cur[0] is None:
        return None
    cur_first, cur_n = int(cur[0]), int(cur[1])
    if cur_n <= 1:
        return None
    sub = (db.query(Prediction.batch_id.label("bid"),
                    func.min(Prediction.id).label("fid"),
                    func.count(Prediction.id).label("n"))
             .filter(Prediction.batch_id.isnot(None), Prediction.batch_id != batch_id)
             .group_by(Prediction.batch_id)
             .having(func.count(Prediction.id) == cur_n).subquery())
    row = (db.query(sub.c.bid).filter(sub.c.fid < cur_first)
             .order_by(sub.c.fid.desc()).first())
    return row[0] if row else None


def batch_detail(db: Session, batch_id: str, compare_to: str | None = None,
                 top_k: int = 50) -> dict | None:
    """单批次详情：分档汇总 + 高风险 Top + 与上一批次的名单变化。"""
    row = _batch_agg(db).filter(Prediction.batch_id == batch_id).first()
    if row is None:
        return None
    item = _row_to_item(row)
    threshold = item["threshold"]

    top_rows = (db.query(Prediction, Student)
                  .join(Student, Student.id == Prediction.student_id)
                  .filter(Prediction.batch_id == batch_id, Prediction.prob >= threshold)
                  .order_by(Prediction.prob.desc()).limit(top_k).all())
    item["top"] = [{"student_id": s.id, "student_code": s.student_code, "name": s.name,
                    "code_module": s.code_module, "prob": round(p.prob, 4),
                    "risk_level": risk_level(p.prob, threshold)}
                   for p, s in top_rows]

    # 名单变化：两批阈值可能不同，统一用「本批阈值」重算两批的预警名单，口径才可比
    prev_id = compare_to or _prev_batch_id(db, batch_id)
    if prev_id:
        cur = {sid for sid, p in _batch_probs(db, batch_id).items() if p >= threshold}
        prev_all = _batch_probs(db, prev_id)
        prev = {sid for sid, p in prev_all.items() if p >= threshold}
        gained, cleared = cur - prev, prev - cur
        codes = dict(db.query(Student.id, Student.student_code)
                       .filter(Student.id.in_(list(gained | cleared)[:200])).all())
        item["compare"] = {"batch_id": prev_id, "gained": len(gained),
                           "cleared": len(cleared), "net": len(cur) - len(prev),
                           "common": len(cur & prev),
                           "gained_codes": sorted(codes[i] for i in gained if i in codes),
                           "cleared_codes": sorted(codes[i] for i in cleared if i in codes)}
    else:
        item["compare"] = None
    return item


def prune_batches(db: Session, keep: int) -> dict:
    """保留最近 `keep` 个批次，其余批次的预测记录删除（解决「只增不删」）。

    只动 batch_id 非空的记录：迁移遗留的 NULL 行不删，避免误伤历史数据。
    """
    keep = max(1, keep)
    rows = (_batch_agg(db).order_by(func.min(Prediction.id).desc()).limit(keep).all())
    keep_ids = [r.batch_id for r in rows]
    if not keep_ids:
        return {"kept": 0, "deleted_batches": [], "deleted_rows": 0}

    stale = [b for b, in (db.query(Prediction.batch_id)
                            .filter(Prediction.batch_id.isnot(None))
                            .group_by(Prediction.batch_id).all())
             if b not in keep_ids]
    deleted = 0
    if stale:
        deleted = (db.query(Prediction).filter(Prediction.batch_id.in_(stale))
                     .delete(synchronize_session=False))
        db.commit()
    log.info("批次清理：保留 %d 批，删除 %d 批 / %d 行", len(keep_ids), len(stale), deleted)
    return {"kept": len(keep_ids), "deleted_batches": stale, "deleted_rows": int(deleted)}
