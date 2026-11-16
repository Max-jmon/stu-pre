"""模型服务：加载模型包，把数据库里的学生记录转成特征并预测。

对外提供两级接口：
- ``predict_student`` / ``explain_student``：单样本（单人预测、解释）
- ``predict_many``：批量（一次 SQL + 一次矩阵推理，供预警名单使用）
"""
from __future__ import annotations

import sys
from collections import defaultdict
from functools import lru_cache

import numpy as np
from sqlalchemy.orm import Session

from .config import ROOT, MODEL_DIR
from .models import Prediction, Student, WeeklyRecord

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.serving import ModelBundle  # noqa: E402


@lru_cache(maxsize=1)
def get_bundle() -> ModelBundle:
    if not MODEL_DIR.exists():
        raise RuntimeError(
            f"未找到模型包：{MODEL_DIR}。请先运行 `python scripts/train_for_serving.py`")
    return ModelBundle.load(MODEL_DIR)


def risk_level(prob: float, threshold: float = 0.5) -> str:
    if prob >= max(threshold, 0.7):
        return "高"
    if prob >= threshold:
        return "中"
    return "低"


def _attrs(student: Student) -> dict:
    return {
        "gender": student.gender, "region": student.region,
        "highest_education": student.highest_education, "imd_band": student.imd_band,
        "age_band": student.age_band, "disability": student.disability,
        "num_of_prev_attempts": student.num_of_prev_attempts,
        "studied_credits": student.studied_credits,
        "date_registration": student.date_registration,
    }


def _student_static(student: Student) -> np.ndarray:
    return get_bundle().build_static(_attrs(student))


def _to_seq(records, n_weeks: int, features: list[str]) -> list[dict]:
    """把周记录落到定长序列上：缺周补 0，避免整体错位。

    周次基址：OULAD 与 ``seed_db`` 使用 **0-based（0..n_weeks-1）**。
    若检测到记录里出现 ``week >= n_weeks``（即 1-based 的 1..n_weeks），整体右移一位。
    早期版本固定 ``week - 1``，会把 0-based 数据的首周丢掉、并让末周累计特征清零，
    导致所有学生被误判为高风险——由 ``tests/test_core.py::TestSequenceAlignment`` 守住。
    """
    seq: list[dict] = [{} for _ in range(n_weeks)]
    if not records:
        return seq
    offset = 1 if max(int(r.week) for r in records) >= n_weeks else 0
    for r in records:
        w = int(r.week) - offset
        if 0 <= w < n_weeks:
            seq[w] = {f: getattr(r, f, 0) or 0 for f in features}
    return seq


def _weekly_map(db: Session, student_ids: list[int]) -> dict[int, list]:
    """一次 SQL 取回多个学生的周记录，按 student_id 分组。"""
    if not student_ids:
        return {}
    rows = (db.query(WeeklyRecord)
              .filter(WeeklyRecord.student_id.in_(student_ids))
              .order_by(WeeklyRecord.student_id, WeeklyRecord.week).all())
    grouped: dict[int, list] = defaultdict(list)
    for r in rows:
        grouped[r.student_id].append(r)
    return grouped


def _student_weekly(db: Session, student_id: int) -> np.ndarray:
    b = get_bundle()
    rows = (db.query(WeeklyRecord).filter(WeeklyRecord.student_id == student_id)
              .order_by(WeeklyRecord.week).all())
    return b.build_dyn(_to_seq(rows, b.n_weeks, b.dyn_features))


def predict_student(db: Session, student: Student, model: str = "xgboost") -> float:
    dyn = _student_weekly(db, student.id)
    sta = _student_static(student)
    return float(get_bundle().predict_one(dyn, sta, model))


def predict_many(db: Session, students: list[Student], model: str = "xgboost") -> list[float]:
    """批量预测：1 次周记录查询 + 1 次矩阵推理。

    相比逐样本循环，避免了 N+1 查询与 N 次单样本 predict 的框架开销。
    """
    if not students:
        return []
    b = get_bundle()
    wmap = _weekly_map(db, [s.id for s in students])
    dyn = np.stack([
        b.build_dyn(_to_seq(wmap.get(s.id, []), b.n_weeks, b.dyn_features)) for s in students
    ])
    sta = np.stack([b.build_static(_attrs(s)) for s in students])
    return [float(p) for p in b.predict_batch(dyn, sta, model)]


def explain_student(db: Session, student: Student, top_k: int = 8) -> dict:
    """单学生的「影响因素」解释（XGBoost 原生贡献值）。"""
    dyn = _student_weekly(db, student.id)
    sta = _student_static(student)
    res = get_bundle().explain_one(dyn, sta, top_k=top_k)
    res["student_id"] = student.id
    res["student_code"] = student.student_code
    res["name"] = student.name
    return res


def save_prediction(db: Session, student_id: int, prob: float, model: str, threshold: float):
    rec = Prediction(student_id=student_id, prob=prob, model=model,
                     risk_level=risk_level(prob, threshold), threshold=threshold)
    db.add(rec)
    return rec
