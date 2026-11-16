#!/usr/bin/env python
"""初始化数据库：建表 → 建角色账号 → 从 OULAD 抽样导入学生与周行为记录。

用法（项目根目录）：
    python backend/seed_db.py
"""
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import (KEY, MODULE_CN, N_WEEKS, PRESENTATION_CN,  # noqa: E402
                      _assessment_features, _click_features, _static_and_label, load_raw)
from src.experiment import _split  # noqa: E402

from backend.app.db import Base, SessionLocal, engine  # noqa: E402
from backend.app.migrations import ensure_schema  # noqa: E402
from backend.app.models import Student, User, WeeklyRecord  # noqa: E402
from backend.app.security import hash_password  # noqa: E402

N_STUDENTS = 400
AT_RISK_RATIO = 0.18   # 让演示人群更接近真实高校（约 18% 学业困难），而不是原数据集天然的 ~53%
SURNAMES = list("赵钱孙李周吴郑王冯陈褚卫蒋沈韩杨朱秦尤许何吕施张孔曹严华金魏陶姜")
GIVEN = list("伟芳娜秀敏静丽强磊军洋勇艳杰娟涛明超霞平刚桂英志文辉浩宇轩雨欣怡佳琪嘉悦")


def gen_name(rng: random.Random) -> str:
    return rng.choice(SURNAMES) + "".join(rng.choice(GIVEN) for _ in range(rng.randint(1, 2)))


def main():
    print("建表 ...")
    Base.metadata.drop_all(bind=engine)
    ensure_schema(engine, Base.metadata)      # 建表 + 记录迁移版本，与应用启动同一条路径
    db = SessionLocal()

    # ---------- 1) 账号 ----------
    db.add(User(username="admin", hashed_password=hash_password("admin123"),
                name="系统管理员", role="admin"))
    db.add(User(username="teacher", hashed_password=hash_password("teacher123"),
                name="张老师", role="teacher"))
    db.commit()
    print("已创建账号：admin/admin123、teacher/teacher123")

    # ---------- 2) 构造特征 ----------
    print("加载 OULAD 并构造周级特征 ...")
    dfs = load_raw()
    keys = dfs["studentInfo"][KEY].copy()
    key_week = keys.merge(pd.DataFrame({"week": np.arange(N_WEEKS, dtype="int16")}), how="cross")
    click = _click_features(dfs["studentVle"])
    assess = _assessment_features(dfs, key_week)
    dyn = (key_week.merge(click, on=KEY + ["week"], how="left")
                    .merge(assess, on=KEY + ["week"], how="left").fillna(0.0))
    dyn_feats = [c for c in dyn.columns if c not in KEY + ["week"]]
    static = _static_and_label(dfs)

    # 用与训练完全一致的划分，取“测试集”学生 -> 预测对模型是全新的，指标才有意义
    groups = static["id_student"].to_numpy()
    tr, va, te = _split(static["label"].to_numpy(), groups)
    # 同一学生可能出现在多个课程-学期：按学生去重，保证学号唯一
    static_te = static.iloc[te].drop_duplicates(subset=["id_student"])
    print(f"测试集学生 {len(static_te)}，抽样 {N_STUDENTS} 名入库")

    # 抽样：按目标比例（约 18% 学业困难）分层，使人群更贴近真实高校
    n_risk = int(round(N_STUDENTS * AT_RISK_RATIO))
    n_ok = N_STUDENTS - n_risk
    risk_pool = static_te[static_te["final_result"].isin(["Fail", "Withdrawn"])]
    ok_pool = static_te[static_te["final_result"].isin(["Pass", "Distinction"])]

    def split_sample(pool, n):
        """在池内按 final_result 比例抽样，取 n 条。"""
        parts = []
        for fr, grp in pool.groupby("final_result"):
            k = int(round(n * len(grp) / len(pool)))
            if k > 0:
                parts.append(grp.sample(min(k, len(grp)), random_state=42))
        out = pd.concat(parts)
        if len(out) < n:
            rest = pool.drop(index=out.index)
            out = pd.concat([out, rest.sample(n - len(out), random_state=42)])
        return out.head(n)

    sampled = pd.concat([split_sample(risk_pool, n_risk), split_sample(ok_pool, n_ok)])
    # 打乱顺序，避免学号按结果单调排列（否则前若干个全是困难生）
    sampled = sampled.sample(frac=1.0, random_state=7).reset_index(drop=True)
    print(f"目标人群：学业困难 {n_risk} 人（{AT_RISK_RATIO:.0%}）、正常 {n_ok} 人")

    # 周行为记录按 key 建索引，便于逐学生取
    dyn_idx = dyn.set_index(KEY)
    rng = random.Random(42)

    n_week_rows = 0
    for seq, (_, row) in enumerate(sampled.iterrows(), start=1):
        raw_mod, raw_pres = row["code_module"], row["code_presentation"]
        s = Student(
            student_code=f"2023{seq:06d}", name=gen_name(rng),
            gender=row["gender"], region=row["region"],
            highest_education=row["highest_education"], imd_band=row["imd_band"],
            age_band=row["age_band"], disability=row["disability"],
            num_of_prev_attempts=float(row["num_of_prev_attempts"]),
            studied_credits=float(row["studied_credits"]),
            date_registration=float(row["date_registration"]),
            code_module=MODULE_CN.get(raw_mod, raw_mod),
            code_presentation=PRESENTATION_CN.get(raw_pres, raw_pres),
            final_result=row["final_result"],
            intervention_status="待处理",
            note="基于 OULAD 公开数据集重构的演示数据（学生字段已中文化）",
        )
        db.add(s)
        db.flush()   # 取 s.id
        sub = dyn_idx.loc[(row["id_student"], raw_mod, raw_pres)]
        for _, w in sub.iterrows():
            rec = WeeklyRecord(student_id=s.id, week=int(w["week"]))
            for f in dyn_feats:
                setattr(rec, f, float(w[f]))
            db.add(rec)
            n_week_rows += 1
    db.commit()
    print(f"已导入 {len(sampled)} 名学生、{n_week_rows} 条周行为记录")
    print("真实结果分布：", sampled["final_result"].value_counts().to_dict())

    # ---------- 3) 学生账号（关联一名「正常」学生，便于演示学生端页面） ----------
    first = db.query(Student).filter(Student.final_result == "Pass").first() or db.query(Student).first()
    stu_user = User(username="student", hashed_password=hash_password("student123"),
                    name=first.name, role="student", student_id=first.id)
    db.add(stu_user)
    db.commit()
    print(f"已创建学生账号：student/student123（关联 {first.student_code} {first.name}）")

    db.close()
    print("完成。数据库：", ROOT / "backend" / "app.db")


if __name__ == "__main__":
    main()
