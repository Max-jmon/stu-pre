"""预测：单人 / 批量（同步+异步）/ 批次管理 / 预警名单 / 干预闭环 / 解释。"""
from bisect import bisect_right

from fastapi import APIRouter, Depends, Header, HTTPException, Query
from sqlalchemy import case, func
from sqlalchemy.orm import Session

from .. import batch_service, jobs, llm_service
from ..db import SessionLocal, get_db
from ..ml_service import (explain_student, predict_student, risk_level, save_prediction)
from ..models import Intervention, Prediction, Student, User, WeeklyRecord
from ..schemas import (AlertItem, AlertPage, AlertSummary, AlertUpdate, BatchIn, BatchOut,
                       BatchPage, InterventionIn, InterventionItem, JobOut, PredictIn,
                       PredictOut)
from ..security import get_current_user, require_roles

router = APIRouter(prefix="/api/predict", tags=["predict"])


# ---------------------------------------------------------------- 单人 ----------
@router.post("/single", response_model=PredictOut)
def predict_single(body: PredictIn, db: Session = Depends(get_db),
                   user: User = Depends(require_roles("admin", "teacher"))):
    s = db.get(Student, body.student_id)
    if s is None:
        raise HTTPException(404, "学生不存在")
    prob = predict_student(db, s, body.model)
    rec = save_prediction(db, s.id, prob, body.model, 0.5)
    rec.batch_id = batch_service.new_batch_id()      # 单次预测也留批次号，批次历史里可追溯
    db.commit()
    db.refresh(rec)
    return PredictOut(student_id=s.id, student_code=s.student_code, name=s.name,
                      model=rec.model, prob=round(prob, 4),
                      risk_level=rec.risk_level, threshold=rec.threshold,
                      final_result=s.final_result, batch_id=rec.batch_id,
                      created_at=rec.created_at)


# ---------------------------------------------------------------- 批量 ----------
@router.post("/batch", response_model=BatchOut)
def predict_batch(body: BatchIn, db: Session = Depends(get_db),
                  user: User = Depends(require_roles("admin", "teacher"))):
    """同步批量：一次 SQL 取回全部周记录 + 一次矩阵推理，返回汇总与 Top50。"""
    try:
        return BatchOut(**batch_service.run_batch(
            db, model=body.model, threshold=body.threshold, code_module=body.code_module))
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc


@router.post("/batch/async", response_model=JobOut)
def predict_batch_async(body: BatchIn,
                        idempotency_key: str = Header("", alias="Idempotency-Key"),
                        user: User = Depends(require_roles("admin", "teacher"))):
    """异步批量：立即返回 job_id，前端轮询进度，避免长请求占住连接。

    幂等：带 `Idempotency-Key`（不带宽松按参数去重）时，若已有同 key 的任务在排队/运行，
    直接返回那个任务，不会重复写库。
    """
    params = {"model": body.model, "threshold": body.threshold,
              "code_module": body.code_module or ""}
    key = idempotency_key.strip() or f"{body.model}:{body.threshold}:{body.code_module or ''}"
    job = jobs.registry.submit(SessionLocal, params, key=key)
    return JobOut(**job.as_dict())


@router.get("/jobs", response_model=list[JobOut])
def list_jobs(user: User = Depends(require_roles("admin", "teacher"))):
    """最近的任务快照（内存注册表，进程重启后清空）。"""
    return [JobOut(**j) for j in jobs.registry.snapshot()]


@router.get("/jobs/{job_id}", response_model=JobOut)
def get_job(job_id: str, user: User = Depends(require_roles("admin", "teacher"))):
    job = jobs.registry.get(job_id)
    if job is None:
        raise HTTPException(404, "任务不存在或已被淘汰（注册表只在内存里保留最近若干任务）")
    return JobOut(**job.as_dict())


# ---------------------------------------------------------------- 批次 ----------
@router.get("/batches", response_model=BatchPage)
def list_batches(page: int = Query(1, ge=1), size: int = Query(20, ge=1, le=100),
                 include_single: bool = False,
                 db: Session = Depends(get_db),
                 user: User = Depends(require_roles("admin", "teacher"))):
    """批次历史：每批人数、达到阈值人数、高/中/低，按写入顺序倒序。

    `include_single=false`（默认）只看批量批次；单次预测也带批次号，但不进历史列表。
    """
    return BatchPage(**batch_service.list_batches(db, page, size, include_single))


@router.post("/batches/prune")
def prune_batches(keep: int = Query(5, ge=1, le=100), db: Session = Depends(get_db),
                  user: User = Depends(require_roles("admin"))):
    """保留最近 keep 个批次，删除更早的预测记录（演示库默认不自动清理）。"""
    return batch_service.prune_batches(db, keep)


@router.get("/batches/{batch_id}")
def batch_detail(batch_id: str, compare_to: str = "",
                 db: Session = Depends(get_db),
                 user: User = Depends(require_roles("admin", "teacher"))):
    """单批次详情：分档汇总 + 高风险 Top + 与上一批次的名单变化（新进 / 解除）。"""
    detail = batch_service.batch_detail(db, batch_id, compare_to or None)
    if detail is None:
        raise HTTPException(404, f"批次 {batch_id} 不存在")
    return detail


# ---------------------------------------------------------------- 预警名单 ----------
@router.get("/alerts", response_model=AlertPage)
def alerts(threshold: float = 0.5, code_module: str = "", risk_level: str = "",
           status: str = "", page: int = Query(1, ge=1), size: int = Query(20, ge=1, le=200),
           db: Session = Depends(get_db),
           user: User = Depends(require_roles("admin", "teacher"))):
    """按每位学生最近一次预测，给出预警名单（风险降序）+ 汇总统计，支持筛选与分页。"""
    # 用自增 id 取「最后一次」而非时间戳：批量预测在同一秒落库时时间戳会撞车，导致重复行
    latest = (db.query(Prediction.student_id, func.max(Prediction.id).label("mid"))
                .group_by(Prediction.student_id).subquery())
    q = (db.query(Prediction, Student)
           .join(latest, Prediction.id == latest.c.mid)
           .join(Student, Student.id == Prediction.student_id)
           .filter(Prediction.prob >= threshold))
    if code_module:
        q = q.filter(Student.code_module == code_module)
    # 等级筛选按 prob 实时口径表达（而非存储的 risk_level 字段）：
    # 存储字段是预测时的快照，与当前 threshold 不一致会让教师看到「低」风险混在 0.5 名单里。
    if risk_level == "高":
        q = q.filter(Prediction.prob >= max(threshold, 0.7))
    elif risk_level == "中":
        q = q.filter(Prediction.prob >= threshold, Prediction.prob < max(threshold, 0.7))
    elif risk_level == "低":
        q = q.filter(Prediction.prob < threshold)
    if status:
        q = q.filter(Student.intervention_status == status)

    # 汇总：交给 SQL 聚合，不把整张结果集拉进内存。
    # 分档按 prob 以当前 threshold 实时计算（与前端阈值滑块口径一致）。
    high_cut = max(threshold, 0.7)
    lv_case = case(
        (Prediction.prob >= high_cut, "高"),
        (Prediction.prob >= threshold, "中"),
        else_="低",
    )
    stats = (q.with_entities(lv_case.label("lv"), Student.intervention_status,
                             func.count(Prediction.id))
               .group_by("lv", Student.intervention_status).all())
    total = sum(r[2] for r in stats)
    summary = AlertSummary(
        total=total,
        high=sum(r[2] for r in stats if r[0] == "高"),
        medium=sum(r[2] for r in stats if r[0] == "中"),
        low=sum(r[2] for r in stats if r[0] == "低"),
        pending=sum(r[2] for r in stats if r[1] == "待处理"),
        done=sum(r[2] for r in stats if r[1] == "已干预"),
    )

    def _lv(prob: float) -> str:
        if prob >= high_cut:
            return "高"
        if prob >= threshold:
            return "中"
        return "低"

    rows = q.order_by(Prediction.prob.desc()).offset((page - 1) * size).limit(size).all()
    items = [AlertItem(student_id=s.id, student_code=s.student_code, name=s.name,
                       code_module=s.code_module, final_result=s.final_result,
                       prob=round(p.prob, 4), risk_level=_lv(p.prob), model=p.model,
                       threshold=p.threshold,
                       intervention_status=s.intervention_status or "待处理",
                       intervention_note=s.intervention_note or "",
                       created_at=p.created_at) for p, s in rows]
    return AlertPage(total=total, summary=summary, items=items)


# ---------------------------------------------------------------- 解释 ----------
@router.get("/explain/{student_id}")
def explain(student_id: int, top_k: int = Query(8, ge=1, le=20),
            db: Session = Depends(get_db),
            user: User = Depends(require_roles("admin", "teacher"))):
    """单学生「影响因素」解释：XGBoost 原生贡献值（等价 SHAP）。"""
    s = db.get(Student, student_id)
    if s is None:
        raise HTTPException(404, "学生不存在")
    return explain_student(db, s, top_k)


@router.get("/interpret/{student_id}")
def interpret(student_id: int, db: Session = Depends(get_db),
              user: User = Depends(require_roles("admin", "teacher"))):
    """AI 预警解读与干预建议：LLM 生成，数字经规则校验，失败自动降级为规则模板。"""
    s = db.get(Student, student_id)
    if s is None:
        raise HTTPException(404, "学生不存在")
    prob = predict_student(db, s, "xgboost")
    factors = explain_student(db, s, top_k=5)["factors"]
    weekly = (db.query(WeeklyRecord).filter(WeeklyRecord.student_id == s.id)
                .order_by(WeeklyRecord.week).all())
    return llm_service.interpret_student(s, prob, risk_level(prob), factors, weekly)


# ---------------------------------------------------------------- 干预闭环 ----------
def _latest_prediction(db: Session, student_id: int) -> Prediction | None:
    return (db.query(Prediction).filter(Prediction.student_id == student_id)
              .order_by(Prediction.id.desc()).first())


def _intervention_items(db: Session, student_id: int) -> list[InterventionItem]:
    """干预记录 + 每条记录「之后第一条预测」的风险变化。

    用 pred_id_before（自增 id）定位后续预测，而不是比较 created_at：
    批量写库同秒会撞车，时间戳做区间判断会漏/重。
    """
    recs = (db.query(Intervention).filter(Intervention.student_id == student_id)
              .order_by(Intervention.id).all())
    if not recs:
        return []
    pred_ids = [pid for pid, in (db.query(Prediction.id)
                                   .filter(Prediction.student_id == student_id)
                                   .order_by(Prediction.id).all())]
    prob_by_id = {pid: float(p) for pid, p in
                  (db.query(Prediction.id, Prediction.prob)
                     .filter(Prediction.student_id == student_id).all())}
    items = []
    for r in recs:
        prob_after = None
        if r.pred_id_before is not None and pred_ids:
            idx = bisect_right(pred_ids, r.pred_id_before)
            if idx < len(pred_ids):
                prob_after = prob_by_id.get(pred_ids[idx])
        delta = (round(prob_after - r.prob_before, 4)
                 if prob_after is not None and r.prob_before is not None else None)
        items.append(InterventionItem(
            id=r.id, student_id=r.student_id, action=r.action or "其他", note=r.note or "",
            operator=r.operator or "", prob_before=(round(r.prob_before, 4)
                                                    if r.prob_before is not None else None),
            prob_after=(round(prob_after, 4) if prob_after is not None else None),
            delta=delta, created_at=r.created_at))
    return items


@router.post("/interventions/{student_id}", response_model=InterventionItem)
def add_intervention(student_id: int, body: InterventionIn, db: Session = Depends(get_db),
                     user: User = Depends(require_roles("admin", "teacher"))):
    """记录一次干预（措施 + 备注），并把学生处理状态置为「已干预」。"""
    s = db.get(Student, student_id)
    if s is None:
        raise HTTPException(404, "学生不存在")
    last = _latest_prediction(db, student_id)
    prob_before = float(last.prob) if last else float(predict_student(db, s, "xgboost"))
    rec = Intervention(student_id=student_id, action=body.action, note=body.note,
                       prob_before=prob_before, pred_id_before=(last.id if last else None),
                       operator=user.username)
    s.intervention_status = "已干预"
    s.intervention_note = body.note or s.intervention_note
    db.add(rec)
    db.commit()
    db.refresh(rec)
    return InterventionItem(id=rec.id, student_id=student_id, action=rec.action, note=rec.note,
                            operator=rec.operator, prob_before=round(prob_before, 4),
                            prob_after=None, delta=None, created_at=rec.created_at)


@router.get("/interventions/{student_id}")
def list_interventions(student_id: int, db: Session = Depends(get_db),
                       user: User = Depends(get_current_user)):
    """干预记录列表 + 每次干预后的风险变化（观测对比，非因果归因）。"""
    s = db.get(Student, student_id)
    if s is None:
        raise HTTPException(404, "学生不存在")
    if user.role == "student" and user.student_id != student_id:
        raise HTTPException(403, "只能查看本人记录")
    items = _intervention_items(db, student_id)
    deltas = [i.delta for i in items if i.delta is not None]
    return {"student_id": student_id, "items": items,
            "intervention_status": s.intervention_status or "待处理",
            "evaluated": len(deltas),
            "avg_delta": round(sum(deltas) / len(deltas), 4) if deltas else None}


@router.put("/alerts/{student_id}")
def update_alert(student_id: int, body: AlertUpdate, db: Session = Depends(get_db),
                 user: User = Depends(require_roles("admin", "teacher"))):
    """标记预警处理状态（待处理 / 已干预）并记录备注。"""
    s = db.get(Student, student_id)
    if s is None:
        raise HTTPException(404, "学生不存在")
    s.intervention_status = body.status
    s.intervention_note = body.note
    db.commit()
    return {"ok": True, "student_id": student_id, "status": s.intervention_status,
            "note": s.intervention_note}


# ---------------------------------------------------------------- 趋势 / 本人 ----------
@router.get("/history/{student_id}")
def prediction_history(student_id: int, limit: int = Query(50, ge=1, le=500),
                       db: Session = Depends(get_db),
                       user: User = Depends(get_current_user)):
    """单学生的历史预测序列（风险趋势）：按时间正序返回，供前端画曲线。"""
    s = db.get(Student, student_id)
    if s is None:
        raise HTTPException(404, "学生不存在")
    if user.role == "student" and user.student_id != student_id:
        raise HTTPException(403, "只能查看本人记录")
    rows = (db.query(Prediction).filter(Prediction.student_id == student_id)
              .order_by(Prediction.id.desc()).limit(limit).all())
    rows.reverse()
    points = [{"prob": round(r.prob, 4), "risk_level": r.risk_level, "model": r.model,
               "threshold": r.threshold, "batch_id": r.batch_id,
               "created_at": r.created_at} for r in rows]
    delta = None
    if len(points) >= 2:
        delta = round(points[-1]["prob"] - points[0]["prob"], 4)
    return {"student_id": s.id, "student_code": s.student_code, "name": s.name,
            "final_result": s.final_result,
            "intervention_status": s.intervention_status or "待处理",
            "delta": delta, "points": points}


@router.get("/me")
def my_risk(db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    if user.student_id is None:
        raise HTTPException(400, "当前账号未关联学生")
    s = db.get(Student, user.student_id)
    if s is None:
        raise HTTPException(404, "关联的学生不存在")
    prob = predict_student(db, s, "xgboost")
    return {"student_code": s.student_code, "name": s.name, "prob": round(prob, 4),
            "risk_level": risk_level(prob), "final_result": s.final_result}
