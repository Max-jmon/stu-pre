"""Pydantic 请求/响应模型。"""
from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field


# ---------------- 鉴权 ----------------
class LoginIn(BaseModel):
    username: str
    password: str


class TokenOut(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: dict


class UserOut(BaseModel):
    id: int
    username: str
    name: str
    role: str
    student_id: Optional[int] = None

    class Config:
        from_attributes = True


class UserCreate(BaseModel):
    username: str
    password: str
    name: str = ""
    role: str = "teacher"
    student_id: Optional[int] = None


class RegisterIn(BaseModel):
    """公开注册：只允许 teacher / student，禁止自助注册管理员。"""
    username: str = Field(min_length=3, max_length=32)
    password: str = Field(min_length=6, max_length=64)
    name: str = ""
    role: str = "teacher"


class UserUpdate(BaseModel):
    name: Optional[str] = None
    role: Optional[str] = None
    password: Optional[str] = None
    student_id: Optional[int] = None


# ---------------- 学生 ----------------
class StudentBase(BaseModel):
    student_code: str
    name: str = ""
    gender: Optional[str] = None
    region: Optional[str] = None
    highest_education: Optional[str] = None
    imd_band: Optional[str] = None
    age_band: Optional[str] = None
    disability: Optional[str] = None
    num_of_prev_attempts: float = 0
    studied_credits: float = 0
    date_registration: float = 0
    code_module: Optional[str] = None
    code_presentation: Optional[str] = None
    final_result: Optional[str] = None
    note: str = ""
    intervention_status: str = "待处理"
    intervention_note: str = ""


class StudentCreate(StudentBase):
    pass


class StudentUpdate(BaseModel):
    name: Optional[str] = None
    gender: Optional[str] = None
    region: Optional[str] = None
    highest_education: Optional[str] = None
    imd_band: Optional[str] = None
    age_band: Optional[str] = None
    disability: Optional[str] = None
    num_of_prev_attempts: Optional[float] = None
    studied_credits: Optional[float] = None
    date_registration: Optional[float] = None
    code_module: Optional[str] = None
    code_presentation: Optional[str] = None
    final_result: Optional[str] = None
    note: Optional[str] = None


class StudentOut(StudentBase):
    id: int

    class Config:
        from_attributes = True


class StudentPage(BaseModel):
    total: int
    items: list[StudentOut]


# ---------------- 预测 ----------------
class PredictIn(BaseModel):
    student_id: int
    model: str = Field(default="xgboost", pattern="^(xgboost|lstm)$")


class PredictOut(BaseModel):
    student_id: int
    student_code: str
    name: str
    model: str
    prob: float
    risk_level: str
    threshold: float
    final_result: Optional[str] = None
    batch_id: Optional[str] = None
    created_at: datetime


class BatchIn(BaseModel):
    model: str = Field(default="xgboost", pattern="^(xgboost|lstm)$")
    threshold: float = Field(default=0.5, ge=0.05, le=0.95)
    code_module: Optional[str] = None


class BatchOut(BaseModel):
    batch_id: Optional[str] = None
    total: int
    high: int
    medium: int
    low: int
    threshold: float
    top: list[dict]


# ---------------- 异步批量任务 ----------------
class JobOut(BaseModel):
    job_id: str
    status: str                     # queued / running / done / failed
    stage: str = ""
    progress: int = 0
    total: int = 0
    batch_id: Optional[str] = None
    params: dict = {}
    error: Optional[str] = None
    reused: int = 0
    elapsed: Optional[float] = None
    created_at: Optional[datetime] = None
    finished_at: Optional[datetime] = None
    result: Optional[dict] = None


# ---------------- 批次 ----------------
class BatchItem(BaseModel):
    batch_id: str
    created_at: Optional[datetime] = None
    model: Optional[str] = None
    threshold: float = 0.5
    total: int = 0
    alerted: int = 0
    high: int = 0
    medium: int = 0
    low: int = 0


class BatchPage(BaseModel):
    total: int
    items: list[BatchItem]


# ---------------- 干预记录 ----------------
class InterventionIn(BaseModel):
    action: str = Field(default="其他", min_length=1, max_length=32)
    note: str = ""


class InterventionItem(BaseModel):
    id: int
    student_id: int
    action: str
    note: str = ""
    operator: str = ""
    prob_before: Optional[float] = None
    prob_after: Optional[float] = None
    delta: Optional[float] = None        # 干预后最近一次预测 − 干预前，负值表示风险下降
    created_at: datetime


# ---------------- 预警名单 ----------------
class AlertItem(BaseModel):
    student_id: int
    student_code: str
    name: str
    code_module: Optional[str] = None
    final_result: Optional[str] = None
    prob: float
    risk_level: str
    model: str
    threshold: float
    intervention_status: str = "待处理"
    intervention_note: str = ""
    created_at: datetime


class AlertSummary(BaseModel):
    total: int
    high: int
    medium: int
    low: int
    pending: int
    done: int


class AlertPage(BaseModel):
    total: int
    summary: AlertSummary
    items: list[AlertItem]


class AlertUpdate(BaseModel):
    status: str = Field(pattern="^(待处理|已干预)$")
    note: str = ""
