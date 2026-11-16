"""ORM 模型：用户 / 学生 / 周行为记录 / 预测结果。"""
from datetime import datetime

from sqlalchemy import (Column, DateTime, Float, ForeignKey, Integer, String, Text)
from sqlalchemy.orm import relationship

from .db import Base

# 与模型输入完全一致的 27 个周级特征（顺序无关，仅用于建表）
DYN_FEATURES = [
    "clicks_total", "active_days", "distinct_sites",
    "clicks_dataplus", "clicks_dualpane", "clicks_externalquiz", "clicks_folder",
    "clicks_forumng", "clicks_glossary", "clicks_homepage", "clicks_htmlactivity",
    "clicks_oucollaborate", "clicks_oucontent", "clicks_ouelluminate", "clicks_ouwiki",
    "clicks_page", "clicks_questionnaire", "clicks_quiz", "clicks_repeatactivity",
    "clicks_resource", "clicks_sharedsubpage", "clicks_subpage", "clicks_url",
    "n_due_cum", "n_submitted_cum", "n_missing_cum", "avg_score_cum",
]


class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True)
    username = Column(String(64), unique=True, nullable=False, index=True)
    hashed_password = Column(String(255), nullable=False)
    name = Column(String(64), default="")
    role = Column(String(16), default="teacher")     # admin / teacher / student
    student_id = Column(Integer, ForeignKey("students.id"), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)


class Student(Base):
    __tablename__ = "students"
    id = Column(Integer, primary_key=True)
    student_code = Column(String(32), unique=True, nullable=False, index=True)
    name = Column(String(64), default="")
    # 静态特征
    gender = Column(String(8))
    region = Column(String(64))
    highest_education = Column(String(64))
    imd_band = Column(String(32))
    age_band = Column(String(16))
    disability = Column(String(4))
    num_of_prev_attempts = Column(Float, default=0)
    studied_credits = Column(Float, default=0)
    date_registration = Column(Float, default=0)
    # 课程 / 说明信息
    code_module = Column(String(16))
    code_presentation = Column(String(16))
    final_result = Column(String(16))     # 真实结果（演示用；实际系统中为事后回填）
    note = Column(Text, default="")
    # 预警处理状态（教师干预跟踪）
    intervention_status = Column(String(8), default="待处理")   # 待处理 / 已干预
    intervention_note = Column(Text, default="")

    weekly = relationship("WeeklyRecord", back_populates="student",
                          cascade="all, delete-orphan")


class WeeklyRecord(Base):
    __tablename__ = "weekly_records"
    id = Column(Integer, primary_key=True)
    student_id = Column(Integer, ForeignKey("students.id", ondelete="CASCADE"), index=True)
    week = Column(Integer, nullable=False)
    student = relationship("Student", back_populates="weekly")
    # 动态特征（27 列）
    clicks_total = Column(Float, default=0)
    active_days = Column(Float, default=0)
    distinct_sites = Column(Float, default=0)
    clicks_dataplus = Column(Float, default=0)
    clicks_dualpane = Column(Float, default=0)
    clicks_externalquiz = Column(Float, default=0)
    clicks_folder = Column(Float, default=0)
    clicks_forumng = Column(Float, default=0)
    clicks_glossary = Column(Float, default=0)
    clicks_homepage = Column(Float, default=0)
    clicks_htmlactivity = Column(Float, default=0)
    clicks_oucollaborate = Column(Float, default=0)
    clicks_oucontent = Column(Float, default=0)
    clicks_ouelluminate = Column(Float, default=0)
    clicks_ouwiki = Column(Float, default=0)
    clicks_page = Column(Float, default=0)
    clicks_questionnaire = Column(Float, default=0)
    clicks_quiz = Column(Float, default=0)
    clicks_repeatactivity = Column(Float, default=0)
    clicks_resource = Column(Float, default=0)
    clicks_sharedsubpage = Column(Float, default=0)
    clicks_subpage = Column(Float, default=0)
    clicks_url = Column(Float, default=0)
    n_due_cum = Column(Float, default=0)
    n_submitted_cum = Column(Float, default=0)
    n_missing_cum = Column(Float, default=0)
    avg_score_cum = Column(Float, default=0)


class Prediction(Base):
    __tablename__ = "predictions"
    id = Column(Integer, primary_key=True)
    student_id = Column(Integer, ForeignKey("students.id", ondelete="CASCADE"), index=True)
    model = Column(String(16), default="xgboost")
    prob = Column(Float, nullable=False)
    risk_level = Column(String(8), default="低")
    threshold = Column(Float, default=0.5)
    # 批次号：同一轮批量预测共享一个，单次预测也占一个批次；
    # 有了它才能做「批次历史 / 批次对比 / 按保留策略清理」，而不是一张只增不删的流水表。
    batch_id = Column(String(32), index=True, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, index=True)


class Intervention(Base):
    """干预记录：教师对某个学生采取的措施 + 措施前的风险快照。

    干预效果不做因果归因（没有对照组），只做「干预前 vs 干预后」的观测对比：
    `prob_before` 是记录时刻最近一次预测的概率，`pred_id_before` 用于定位
    『之后的第一条预测』，避免用时间戳比较（同秒写入会撞车）。
    """
    __tablename__ = "interventions"
    id = Column(Integer, primary_key=True)
    student_id = Column(Integer, ForeignKey("students.id", ondelete="CASCADE"), index=True)
    action = Column(String(32), default="")      # 电话联系 / 学习计划 / 辅导答疑 / 家长沟通 / 其他
    note = Column(Text, default="")
    prob_before = Column(Float, nullable=True)
    pred_id_before = Column(Integer, nullable=True)
    operator = Column(String(64), default="")
    created_at = Column(DateTime, default=datetime.utcnow, index=True)
