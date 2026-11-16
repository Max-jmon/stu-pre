"""学生 / 成绩（周行为记录）管理。"""
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import func, or_
from sqlalchemy.orm import Session

from ..db import get_db
from ..models import DYN_FEATURES, Student, User, WeeklyRecord
from ..schemas import StudentCreate, StudentOut, StudentPage, StudentUpdate
from ..security import get_current_user, require_roles

router = APIRouter(prefix="/api/students", tags=["students"])


@router.get("", response_model=StudentPage)
def list_students(query: str = "", code_module: str = "",
                  page: int = Query(1, ge=1), size: int = Query(20, ge=1, le=200),
                  db: Session = Depends(get_db),
                  user: User = Depends(require_roles("admin", "teacher"))):
    q = db.query(Student)
    if query:
        like = f"%{query}%"
        q = q.filter(or_(Student.student_code.like(like), Student.name.like(like)))
    if code_module:
        q = q.filter(Student.code_module == code_module)
    total = q.count()
    items = (q.order_by(Student.id).offset((page - 1) * size).limit(size).all())
    return StudentPage(total=total, items=[StudentOut.model_validate(s) for s in items])


@router.get("/modules")
def list_modules(db: Session = Depends(get_db),
                 user: User = Depends(require_roles("admin", "teacher"))):
    rows = db.query(Student.code_module, func.count(Student.id)).group_by(Student.code_module).all()
    return [{"code_module": r[0], "count": r[1]} for r in rows if r[0]]


@router.post("", response_model=StudentOut)
def create_student(body: StudentCreate, db: Session = Depends(get_db),
                   user: User = Depends(require_roles("admin", "teacher"))):
    if db.query(Student).filter(Student.student_code == body.student_code).first():
        raise HTTPException(400, "学号已存在")
    s = Student(**body.model_dump())
    db.add(s)
    db.commit()
    db.refresh(s)
    return StudentOut.model_validate(s)


@router.get("/{sid}", response_model=StudentOut)
def get_student(sid: int, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    s = db.get(Student, sid)
    if s is None:
        raise HTTPException(404, "学生不存在")
    if user.role == "student" and user.student_id != sid:
        raise HTTPException(403, "只能查看本人信息")
    return StudentOut.model_validate(s)


@router.put("/{sid}", response_model=StudentOut)
def update_student(sid: int, body: StudentUpdate, db: Session = Depends(get_db),
                   user: User = Depends(require_roles("admin", "teacher"))):
    s = db.get(Student, sid)
    if s is None:
        raise HTTPException(404, "学生不存在")
    for k, v in body.model_dump(exclude_none=True).items():
        setattr(s, k, v)
    db.commit()
    db.refresh(s)
    return StudentOut.model_validate(s)


@router.delete("/{sid}")
def delete_student(sid: int, db: Session = Depends(get_db),
                   user: User = Depends(require_roles("admin"))):
    s = db.get(Student, sid)
    if s is None:
        raise HTTPException(404, "学生不存在")
    db.delete(s)
    db.commit()
    return {"ok": True}


@router.get("/{sid}/weekly")
def get_weekly(sid: int, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    if user.role == "student" and user.student_id != sid:
        raise HTTPException(403, "只能查看本人数据")
    rows = (db.query(WeeklyRecord).filter(WeeklyRecord.student_id == sid)
              .order_by(WeeklyRecord.week).all())
    if not rows:
        raise HTTPException(404, "该学生暂无周行为记录")
    return {
        "weeks": [r.week for r in rows],
        "clicks_total": [r.clicks_total for r in rows],
        "active_days": [r.active_days for r in rows],
        "n_submitted_cum": [r.n_submitted_cum for r in rows],
        "n_missing_cum": [r.n_missing_cum for r in rows],
        "avg_score_cum": [r.avg_score_cum for r in rows],
        "features": DYN_FEATURES,
    }
