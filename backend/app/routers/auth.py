"""登录 / 用户管理。"""
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from ..db import get_db
from ..models import User
from ..schemas import LoginIn, RegisterIn, TokenOut, UserCreate, UserOut, UserUpdate
from ..security import (create_token, get_current_user, hash_password,
                        require_roles, verify_password)

router = APIRouter(prefix="/api/auth", tags=["auth"])

ROLE_CHOICES = ("admin", "teacher", "student")


@router.post("/login", response_model=TokenOut)
def login(body: LoginIn, db: Session = Depends(get_db)):
    user = db.query(User).filter(User.username == body.username).first()
    if user is None or not verify_password(body.password, user.hashed_password):
        raise HTTPException(401, "用户名或密码错误")
    return TokenOut(access_token=create_token(user), user=UserOut.model_validate(user).model_dump())


@router.get("/me", response_model=UserOut)
def me(user: User = Depends(get_current_user)):
    return UserOut.model_validate(user)


@router.get("/users", response_model=list[UserOut])
def list_users(db: Session = Depends(get_db), _: User = Depends(require_roles("admin"))):
    return [UserOut.model_validate(u) for u in db.query(User).order_by(User.id).all()]


@router.post("/users", response_model=UserOut)
def create_user(body: UserCreate, db: Session = Depends(get_db),
                _: User = Depends(require_roles("admin"))):
    if db.query(User).filter(User.username == body.username).first():
        raise HTTPException(400, "用户名已存在")
    if body.role not in ROLE_CHOICES:
        raise HTTPException(400, "非法角色")
    u = User(username=body.username, hashed_password=hash_password(body.password),
             name=body.name, role=body.role, student_id=body.student_id)
    db.add(u)
    db.commit()
    db.refresh(u)
    return UserOut.model_validate(u)


@router.post("/register", response_model=TokenOut)
def register(body: RegisterIn, db: Session = Depends(get_db)):
    """公开注册（仅 teacher / student 角色），注册成功直接返回登录态。"""
    if db.query(User).filter(User.username == body.username).first():
        raise HTTPException(400, "用户名已被占用")
    role = body.role if body.role in ("teacher", "student") else "teacher"
    u = User(username=body.username, hashed_password=hash_password(body.password),
             name=body.name or body.username, role=role)
    db.add(u)
    db.commit()
    db.refresh(u)
    return TokenOut(access_token=create_token(u), user=UserOut.model_validate(u).model_dump())


@router.put("/users/{uid}", response_model=UserOut)
def update_user(uid: int, body: UserUpdate, db: Session = Depends(get_db),
                me: User = Depends(require_roles("admin"))):
    u = db.get(User, uid)
    if u is None:
        raise HTTPException(404, "用户不存在")
    data = body.model_dump(exclude_none=True)
    if "role" in data:
        if data["role"] not in ROLE_CHOICES:
            raise HTTPException(400, "非法角色")
        # 不允许把最后一个管理员降级
        if u.role == "admin" and data["role"] != "admin" and _admin_count(db) <= 1:
            raise HTTPException(400, "系统至少需保留一名管理员")
    if "password" in data:
        if len(data["password"]) < 6:
            raise HTTPException(400, "密码至少 6 位")
        u.hashed_password = hash_password(data.pop("password"))
    for k, v in data.items():
        setattr(u, k, v)
    db.commit()
    db.refresh(u)
    return UserOut.model_validate(u)


@router.delete("/users/{uid}")
def delete_user(uid: int, db: Session = Depends(get_db),
                me: User = Depends(require_roles("admin"))):
    if uid == me.id:
        raise HTTPException(400, "不能删除当前登录账号")
    u = db.get(User, uid)
    if u is None:
        raise HTTPException(404, "用户不存在")
    if u.role == "admin" and _admin_count(db) <= 1:
        raise HTTPException(400, "系统至少需保留一名管理员")
    db.delete(u)
    db.commit()
    return {"ok": True}


def _admin_count(db: Session) -> int:
    return db.query(User).filter(User.role == "admin").count()
