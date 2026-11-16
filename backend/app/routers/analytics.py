"""实验数据看板 + 概览统计（读 results/*.csv 与模型包）。"""
from functools import lru_cache

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import func
from sqlalchemy.orm import Session

from ..config import RESULTS_DIR
from ..db import get_db
from ..ml_service import get_bundle
from ..models import Prediction, Student, User
from ..security import get_current_user, require_roles

router = APIRouter(prefix="/api/analytics", tags=["analytics"])


def _read_csv(name: str):
    p = RESULTS_DIR / name
    if not p.exists():
        raise HTTPException(404, f"缺少实验产物 {name}，请先运行 scripts/run_all.py")
    return pd.read_csv(p, encoding="utf-8-sig")


@router.get("/summary")
def summary(db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    total = db.query(func.count(Student.id)).scalar() or 0

    # 各最终结果分布（SQL 聚合，不拉全表）
    dist = {(fr or "未知"): n for fr, n in
            db.query(Student.final_result, func.count(Student.id))
              .group_by(Student.final_result).all()}

    # 风险分布：每位学生「最近一次」预测，与预警名单口径一致。
    # 分档按 prob 以默认阈值 0.5 实时计算，而非读取写入时的 risk_level 字段——
    # 后者取决于最后一次批量用的 threshold（可能 0.8），会让「中」档在工作台恒为 0，
    # 与预警名单在 threshold=0.5 下看到的分布对不上。存储字段仅留作历史审计。
    latest = (db.query(Prediction.student_id, func.max(Prediction.id).label("mid"))
                .group_by(Prediction.student_id).subquery())
    risk = {"高": 0, "中": 0, "低": 0}
    for prob, in (db.query(Prediction.prob)
                    .join(latest, Prediction.id == latest.c.mid).all()):
        if prob >= 0.7:
            risk["高"] += 1
        elif prob >= 0.5:
            risk["中"] += 1
        else:
            risk["低"] += 1

    modules = db.query(func.count(func.distinct(Student.code_module))).scalar() or 0
    return {"students": total, "modules": modules,
            "result_distribution": dist, "risk_distribution": risk,
            "predictions": db.query(func.count(Prediction.id)).scalar() or 0}


@router.get("/model-metrics")
def model_metrics(user: User = Depends(get_current_user)):
    df = _read_csv("test_metrics.csv")
    return df.to_dict(orient="records")


@router.get("/val-metrics")
def val_metrics(user: User = Depends(get_current_user)):
    """验证集指标（用于选模型的口径）。"""
    df = _read_csv("val_metrics.csv")
    return df.to_dict(orient="records")


@router.get("/calibration")
def calibration(user: User = Depends(get_current_user)):
    """概率校准指标：Brier / LogLoss / ECE（越小越可信）。"""
    return _read_csv("calibration.csv").to_dict(orient="records")


@router.get("/calibration-curve")
def calibration_curve(user: User = Depends(get_current_user)):
    """可靠性曲线数据（每个分箱的预测概率 vs 实际正类比例）。"""
    return _read_csv("calibration_curve.csv").to_dict(orient="records")


@router.get("/bundle-calibration")
def bundle_calibration(user: User = Depends(get_current_user)):
    """在线服务模型的校准信息（模型包内）。"""
    b = get_bundle()
    return {"calibration": b.meta.get("calibration", "无"),
            "test_metrics": b.meta.get("test_metrics", {})}


@router.get("/window-sweep")
def window_sweep(user: User = Depends(get_current_user)):
    df = _read_csv("window_sweep.csv")
    return df.to_dict(orient="records")


@router.get("/small-sample")
def small_sample(user: User = Depends(get_current_user)):
    df = _read_csv("small_sample_f1_mean.csv")
    df = df.rename(columns={df.columns[0]: "fraction"})
    return df.to_dict(orient="records")


@router.get("/error-by-module")
def error_by_module(user: User = Depends(get_current_user)):
    return _read_csv("error_by_module.csv").to_dict(orient="records")


@router.get("/confusion")
def confusion(user: User = Depends(get_current_user)):
    return _read_csv("error_by_result.csv").to_dict(orient="records")


@router.get("/bundle-info")
def bundle_info(user: User = Depends(get_current_user)):
    b = get_bundle()
    return {"n_weeks": b.meta.get("n_weeks"), "dyn_features": b.dyn_features,
            "static_features": len(b.static_features),
            "test_metrics": b.meta.get("test_metrics", {}),
            "cat_values": b.meta.get("cat_values", {})}
