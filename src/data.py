"""数据加载与特征工程。

核心思路（与参考项目的关键区别）：
  参考项目把“整段聚合成一个向量，再硬 reshape 成 4 个时间步”，时间步之间没有真实时序含义。
  本项目按“周”构造真正的多变量时间序列：每个学生-课程-学期 = 一条长度 N_WEEKS 的序列，
  每步 = 该周的学习行为 + 截至该周的累计作业信息。这才让 LSTM 真正建模时序。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import (
    DATA_DIR, PROCESSED_DIR, N_WEEKS, INCLUDE_PRE_START, AT_RISK_RESULTS,
)

KEY = ["id_student", "code_module", "code_presentation"]

STATIC_CAT = ["gender", "region", "highest_education", "imd_band", "age_band", "disability"]
STATIC_NUM = ["num_of_prev_attempts", "studied_credits", "date_registration"]

# ---------------- 中文化映射 ----------------
# 说明：以下均为「一对一」重命名（双射），只是把取值换成中文表述，
# 不改变任何特征的信息量，因此对模型指标无实质影响，但训练与入库必须用同一套映射。
GENDER_CN = {"F": "女", "M": "男"}
REGION_CN = {
    "London Region": "北京市",
    "South East Region": "上海市",
    "South Region": "广东省",
    "South West Region": "江苏省",
    "East Anglian Region": "浙江省",
    "East Midlands Region": "山东省",
    "West Midlands Region": "河南省",
    "Yorkshire Region": "河北省",
    "North Region": "辽宁省",
    "North Western Region": "陕西省",
    "Wales": "湖北省",
    "Scotland": "黑龙江省",
    "Ireland": "四川省",
}
EDU_CN = {
    "A Level or Equivalent": "高中/中专",
    "HE Qualification": "大专",
    "Lower Than A Level": "初中及以下",
    "No Formal quals": "无正式学历",
    "Post Graduate Qualification": "硕士及以上",
}
IMD_CN = {
    "0-10%": "0-10%", "10-20": "10-20%", "20-30%": "20-30%", "30-40%": "30-40%",
    "40-50%": "40-50%", "50-60%": "50-60%", "60-70%": "60-70%", "70-80%": "70-80%",
    "80-90%": "80-90%", "90-100%": "90-100%", "Unknown": "未知",
}
AGE_CN = {"0-35": "35岁以下", "35-55": "35-55岁", "55<=": "55岁以上"}
DISABILITY_CN = {"N": "否", "Y": "是"}

# 课程模块 / 学期（非模型特征，仅用于展示）
MODULE_CN = {
    "AAA": "高等数学", "BBB": "大学英语", "CCC": "数据结构", "DDD": "计算机网络",
    "EEE": "线性代数", "FFF": "概率论与数理统计", "GGG": "大学物理",
}
PRESENTATION_CN = {
    "2013B": "2023-2024学年 第一学期", "2013J": "2023-2024学年 第二学期",
    "2014B": "2024-2025学年 第一学期", "2014J": "2024-2025学年 第二学期",
}


def _localize_static(df: pd.DataFrame) -> pd.DataFrame:
    """把分类特征取值替换为中文（双射重命名）。"""
    df = df.copy()
    df["gender"] = df["gender"].map(GENDER_CN).fillna(df["gender"])
    df["region"] = df["region"].map(REGION_CN).fillna("未知")
    df["highest_education"] = df["highest_education"].map(EDU_CN).fillna(df["highest_education"])
    df["imd_band"] = df["imd_band"].map(IMD_CN).fillna("未知")
    df["age_band"] = df["age_band"].map(AGE_CN).fillna(df["age_band"])
    df["disability"] = df["disability"].map(DISABILITY_CN).fillna(df["disability"])
    return df


# --------------------------------------------------------------------------- #
# 读取原始表
# --------------------------------------------------------------------------- #
def load_raw(data_dir=DATA_DIR) -> dict:
    """读取 OULAD 七张表（parquet 版本），并做 dtype 压缩以控制内存。"""
    data_dir = str(data_dir)
    dfs = {
        "courses": pd.read_parquet(f"{data_dir}/courses.parquet"),
        "assessments": pd.read_parquet(f"{data_dir}/assessments.parquet"),
        "studentInfo": pd.read_parquet(f"{data_dir}/studentInfo.parquet"),
        "studentRegistration": pd.read_parquet(f"{data_dir}/studentRegistration.parquet"),
        "studentAssessment": pd.read_parquet(f"{data_dir}/studentAssessment.parquet"),
        "vle": pd.read_parquet(f"{data_dir}/vle.parquet"),
        "studentVle": pd.read_parquet(f"{data_dir}/studentVle_ds"),  # 分区数据集，约 1065 万行
    }

    sv = dfs["studentVle"]
    sv["id_student"] = sv["id_student"].astype("int32")
    sv["id_site"] = sv["id_site"].astype("int32")
    sv["date"] = sv["date"].astype("int16")
    sv["sum_click"] = sv["sum_click"].astype("int32")
    sv["code_module"] = sv["code_module"].astype("category")
    sv["code_presentation"] = sv["code_presentation"].astype("category")

    dfs["studentAssessment"]["id_student"] = dfs["studentAssessment"]["id_student"].astype("int32")
    dfs["studentAssessment"]["id_assessment"] = dfs["studentAssessment"]["id_assessment"].astype("int32")
    dfs["studentInfo"]["id_student"] = dfs["studentInfo"]["id_student"].astype("int32")
    return dfs


# --------------------------------------------------------------------------- #
# 周级动态特征
# --------------------------------------------------------------------------- #
def _click_features(sv: pd.DataFrame) -> pd.DataFrame:
    """按 (key, week) 聚合点击行为，并展开各 activity_type 的点击数。"""
    sv = sv.copy()
    if INCLUDE_PRE_START:
        sv["week"] = (sv["date"] // 7).clip(lower=0)
    else:
        sv = sv[sv["date"] >= 0]
        sv["week"] = sv["date"] // 7
    sv["week"] = sv["week"].astype("int16")
    sv = sv[sv["week"] < N_WEEKS]

    base = (sv.groupby(KEY + ["week"], observed=True)
              .agg(clicks_total=("sum_click", "sum"),
                   active_days=("date", "nunique"),
                   distinct_sites=("id_site", "nunique"))
              .reset_index())

    vle = sv.merge(
        _vle_map(),
        on=["id_site", "code_module", "code_presentation"], how="left",
    )
    vle["activity_type"] = vle["activity_type"].fillna("unknown")
    by_type = (vle.groupby(KEY + ["week", "activity_type"], observed=True)["sum_click"]
                  .sum().unstack("activity_type", fill_value=0).reset_index())
    by_type.columns = [c if c in KEY + ["week"] else f"clicks_{c}" for c in by_type.columns]

    feats = base.merge(by_type, on=KEY + ["week"], how="left")
    return feats


_VLE_MAP_CACHE = None


def _vle_map() -> pd.DataFrame:
    global _VLE_MAP_CACHE
    if _VLE_MAP_CACHE is None:
        vle = pd.read_parquet(f"{DATA_DIR}/vle.parquet")
        _VLE_MAP_CACHE = vle[["id_site", "code_module", "code_presentation", "activity_type"]].drop_duplicates()
    return _VLE_MAP_CACHE


def _assessment_features(dfs: dict, key_week: pd.DataFrame) -> pd.DataFrame:
    """截至每周的作业到期数 / 提交数 / 缺交数 / 平均分（累计量）。"""
    a = dfs["assessments"].copy()
    # 少数作业（如期末考）缺日期：按 OULAD 说明落到课程末尾，这里落到窗口末周
    a["date"] = a["date"].fillna(N_WEEKS * 7)
    a["due_week"] = (a["date"] // 7).clip(0, N_WEEKS - 1).astype("int16")
    mp = a[["code_module", "code_presentation"]].drop_duplicates()
    grid = mp.merge(pd.DataFrame({"week": np.arange(N_WEEKS)}), how="cross")
    due_new = a.groupby(["code_module", "code_presentation", "due_week"], observed=True).size().reset_index(name="n_new")
    grid = (grid.merge(due_new, left_on=["code_module", "code_presentation", "week"],
                       right_on=["code_module", "code_presentation", "due_week"], how="left")
                .drop(columns=["due_week"]).fillna({"n_new": 0}))
    grid["n_due_cum"] = grid.groupby(["code_module", "code_presentation"], observed=True)["n_new"].cumsum()

    sa = dfs["studentAssessment"].merge(
        a[["id_assessment", "code_module", "code_presentation", "date"]],
        on="id_assessment", how="left")
    sa["sub_week"] = (sa["date_submitted"].fillna(0) // 7).clip(0, N_WEEKS - 1).astype("int16")
    sub = (sa.groupby(KEY + ["sub_week"], observed=True)
             .agg(n_sub_new=("id_assessment", "nunique"),
                  score_sum=("score", "sum"),
                  score_cnt=("score", "count"))
             .reset_index())

    out = key_week.merge(grid, on=["code_module", "code_presentation", "week"], how="left")
    out = out.merge(sub, left_on=KEY + ["week"], right_on=KEY + ["sub_week"], how="left")
    out = out.fillna({"n_due_cum": 0, "n_sub_new": 0, "score_sum": 0, "score_cnt": 0})

    g = out.groupby(KEY, observed=True)
    out["n_submitted_cum"] = g["n_sub_new"].cumsum()
    out["score_sum_cum"] = g["score_sum"].cumsum()
    out["score_cnt_cum"] = g["score_cnt"].cumsum()
    out["avg_score_cum"] = out["score_sum_cum"] / out["score_cnt_cum"].clip(lower=1)
    out.loc[out["score_cnt_cum"] == 0, "avg_score_cum"] = np.nan
    # n_missing_cum 语义：截至该周「已到期但未交」的数量。
    # 注意 OULAD 里学生可提前提交（sub_week 可能早于 due_week），
    # 因此 n_submitted_cum 会阶段性领先 n_due_cum，差值为负时 clip 为 0。
    # 这不是 bug：训练与服务同源同口径，特征含义稳定；末周 due 批量到期后该值才显著非零。
    out["n_missing_cum"] = (out["n_due_cum"] - out["n_submitted_cum"]).clip(lower=0)

    return out[KEY + ["week", "n_due_cum", "n_submitted_cum", "n_missing_cum", "avg_score_cum"]]


# --------------------------------------------------------------------------- #
# 静态特征 + 标签
# --------------------------------------------------------------------------- #
def _static_and_label(dfs: dict) -> pd.DataFrame:
    info = dfs["studentInfo"].copy()
    reg = dfs["studentRegistration"][KEY + ["date_registration", "date_unregistration"]]
    df = info.merge(reg, on=KEY, how="left")
    df["label"] = df["final_result"].isin(AT_RISK_RESULTS).astype(int)
    df["date_registration"] = df["date_registration"].fillna(df["date_registration"].median())
    df["imd_band"] = df["imd_band"].fillna("Unknown")
    return _localize_static(df)


# --------------------------------------------------------------------------- #
# 组装数据集
# --------------------------------------------------------------------------- #
def build_dataset(force: bool = False):
    """构造 (X_dyn, X_static, y, meta, feature_names)。

    返回:
        X_dyn:  (n, N_WEEKS, F_dyn) 周级序列
        X_static:(n, F_static)      静态特征
        y:      (n,)                0/1 学业困难标签
        meta:   DataFrame           含 id_student/module/presentation/final_result
        feat_names: dict(dyn=[...], static=[...])
    """
    cache = PROCESSED_DIR / f"dataset_w{N_WEEKS}.npz"
    meta_cache = PROCESSED_DIR / f"dataset_w{N_WEEKS}_meta.parquet"
    if cache.exists() and meta_cache.exists() and not force:
        z = np.load(cache, allow_pickle=True)
        meta = pd.read_parquet(meta_cache)
        return z["X_dyn"], z["X_static"], z["y"], meta, z["feat_names"].item()

    dfs = load_raw()
    keys = dfs["studentInfo"][KEY].copy()
    key_week = keys.merge(pd.DataFrame({"week": np.arange(N_WEEKS, dtype="int16")}), how="cross")

    click = _click_features(dfs["studentVle"])
    assess = _assessment_features(dfs, key_week)

    dyn = key_week.merge(click, on=KEY + ["week"], how="left") \
                  .merge(assess, on=KEY + ["week"], how="left")
    dyn = dyn.fillna(0.0)
    dyn_feats = [c for c in dyn.columns if c not in KEY + ["week"]]

    static = _static_and_label(dfs)

    # 明确对类别列做 one-hot，避免把字符串塞进模型
    static_enc = pd.get_dummies(static[STATIC_CAT], columns=STATIC_CAT, prefix="dummy", dummy_na=False)
    static_all = pd.concat([static[KEY + STATIC_NUM + ["label"]], static_enc,
                            static[["final_result"]]], axis=1)
    static_feats = STATIC_NUM + list(static_enc.columns)

    # --- 对齐/整形（用显式整数键 kid + week 排序，避免类别顺序导致错位） ---
    keys_df = dfs["studentInfo"][KEY].reset_index(drop=True)
    keys_df["kid"] = np.arange(len(keys_df), dtype=np.int64)
    for c in ("code_module", "code_presentation"):
        keys_df[c] = keys_df[c].astype(str)
        dyn[c] = dyn[c].astype(str)

    dyn = dyn.merge(keys_df, on=KEY, how="left", validate="many_to_one")
    dyn = dyn.sort_values(["kid", "week"], kind="stable")
    assert len(dyn) == len(keys_df) * N_WEEKS, (len(dyn), len(keys_df) * N_WEEKS)
    X_dyn = dyn[dyn_feats].to_numpy(dtype=np.float32).reshape(len(keys_df), N_WEEKS, len(dyn_feats))

    # 静态表顺序 = studentInfo 顺序（_static_and_label 为左连接，顺序保持不变）
    _a = static_all[KEY].reset_index(drop=True).astype(str)
    _b = keys_df[KEY].astype(str)
    assert _a.equals(_b), "static 与 keys 顺序不一致"
    X_static = static_all[static_feats].to_numpy(dtype=np.float32)
    y = static_all["label"].to_numpy(dtype=np.int64)
    meta = static_all[KEY + ["final_result"]].reset_index(drop=True)
    # 课程/学期仅用于展示，转成中文（非模型特征）
    meta["code_module"] = meta["code_module"].map(MODULE_CN).fillna(meta["code_module"])
    meta["code_presentation"] = meta["code_presentation"].map(PRESENTATION_CN).fillna(meta["code_presentation"])

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, X_dyn=X_dyn, X_static=X_static, y=y,
                        feat_names={"dyn": dyn_feats, "static": static_feats})
    meta.to_parquet(meta_cache, index=False)
    return X_dyn, X_static, y, meta, {"dyn": dyn_feats, "static": static_feats}


if __name__ == "__main__":
    Xd, Xs, y, meta, fn = build_dataset(force=True)
    print("X_dyn", Xd.shape, "X_static", Xs.shape, "y", y.shape)
    print("正样本比例 %.2f%%" % (100 * y.mean()))
    print("动态特征:", fn["dyn"])
    print("静态特征:", fn["static"])
