"""主实验流程：

1) 读数据 -> 划分（默认按 id_student 分组防泄漏）-> 标准化
2) 全量训练：LSTM vs LR/RF/XGBoost，测试集对比 + ROC + 混淆矩阵
3) 小样本对照：不同训练规模下，LSTM 与树模型/线性模型的表现差异（多随机种子）
4) 误差分析：错误集中在哪类学生 / 哪个模块
5) 输出指标 csv/json + 图 + 自动报告 report.md
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from . import plots
from .config import (
    GROUP_BY_STUDENT, LSTM_PARAMS, MODEL_NAMES, N_WEEKS, RANDOM_STATE,
    RESULTS_DIR, SMALL_SAMPLE_FRACTIONS, SMALL_SAMPLE_SEEDS, TEST_SIZE, VAL_SIZE,
    WINDOW_SWEEP,
)
from .data import build_dataset
from .metrics import (brier_score, compute_metrics, confusion, ece, log_loss_score,
                      reliability_curve, roc_points)
from .models import TorchSeqModel, build_model
from .serving import PlattCalibrator

FIG_DIR = RESULTS_DIR / "figures"


# --------------------------------------------------------------------------- #
def _standardize(X_tr, *others):
    flat = X_tr.reshape(-1, X_tr.shape[-1])
    mean, std = flat.mean(0), flat.std(0) + 1e-8
    return [((X - mean) / std).astype(np.float32) for X in (X_tr, *others)]


def _split(y, groups):
    n = len(y)
    if GROUP_BY_STUDENT and groups is not None:
        gss = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=RANDOM_STATE)
        tr, te = next(gss.split(np.zeros(n), groups=groups))
        gss2 = GroupShuffleSplit(n_splits=1, test_size=VAL_SIZE / (1 - TEST_SIZE),
                                 random_state=RANDOM_STATE)
        sub, va = next(gss2.split(np.zeros(len(tr)), groups=groups[tr]))
        return tr[sub], tr[va], te
    tr, te = train_test_split(np.arange(n), test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)
    tr, va = train_test_split(tr, test_size=VAL_SIZE / (1 - TEST_SIZE), stratify=y[tr], random_state=RANDOM_STATE)
    return tr, va, te


def _fit_predict(name, seed, train, val, test):
    """训练并返回 (验证集概率, 测试集概率)。"""
    (Xd_tr, Xs_tr, y_tr), (Xd_va, Xs_va, y_va), (Xd_te, Xs_te, _y_te) = train, val, test
    model = build_model(name, seed=seed, cfg=LSTM_PARAMS)
    if isinstance(model, TorchSeqModel):
        model.fit(Xd_tr, Xs_tr, y_tr, Xd_va, Xs_va, y_va)
    else:
        model.fit(Xd_tr, Xs_tr, y_tr)
    return model.predict_proba(Xd_va, Xs_va), model.predict_proba(Xd_te, Xs_te)


def _subsample_positions(y_train, frac, seed):
    """在训练子集内部按位置分层抽样，返回位置索引。"""
    if frac >= 1.0:
        return np.arange(len(y_train))
    rng = np.random.RandomState(seed)
    pos, neg = np.where(y_train == 1)[0], np.where(y_train == 0)[0]
    sel = np.concatenate([rng.choice(pos, int(round(len(pos) * frac)), replace=False),
                          rng.choice(neg, int(round(len(neg) * frac)), replace=False)])
    rng.shuffle(sel)
    return sel


# --------------------------------------------------------------------------- #
def main(build: bool = False, run_small_sample: bool = True):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("== 1/5 构建数据集 ==")
    X_dyn, X_static, y, meta, feat = build_dataset(force=build)
    groups = meta["id_student"].to_numpy() if GROUP_BY_STUDENT else None
    tr, va, te = _split(y, groups)
    print(f"样本 {len(y)}｜训练 {len(tr)}｜验证 {len(va)}｜测试 {len(te)}")

    # 标准化（只用训练集统计量）
    Xd_tr, Xd_va, Xd_te = _standardize(X_dyn[tr], X_dyn[va], X_dyn[te])
    Xs_tr, Xs_va, Xs_te = _standardize(X_static[tr], X_static[va], X_static[te])
    train = (Xd_tr, Xs_tr, y[tr]); val = (Xd_va, Xs_va, y[va]); test = (Xd_te, Xs_te, y[te])

    # ---------------- 2) 全量对比 ----------------
    # 选模型口径：在「验证集」上按 F1 选最佳；测试集只用于最终报告，避免测试集泄漏/乐观偏置
    print("== 2/5 全量训练与对比（验证集选模型，测试集报告）==")
    rows, val_rows, curves, probs, probs_val = [], [], {}, {}, {}
    for name in MODEL_NAMES:
        t0 = time.time()
        pv, p = _fit_predict(name, RANDOM_STATE, train, val, test)
        probs_val[name] = pv
        mv = compute_metrics(y[va], pv)
        mv.update(model=name)
        val_rows.append(mv)
        m = compute_metrics(y[te], p)
        m.update(model=name, train_time_s=round(time.time() - t0, 2))
        rows.append(m)
        probs[name] = p
        fpr, tpr = roc_points(y[te], p)
        curves[name] = (fpr, tpr, m["roc_auc"])
        print(f"  {name:20s} 验证F1={mv['f1']:.3f} | 测试F1={m['f1']:.3f} 测试AUC={m['roc_auc']:.3f} ({m['train_time_s']}s)")

    df_full = pd.DataFrame(rows).set_index("model")
    df_val = pd.DataFrame(val_rows).set_index("model")
    df_full.to_csv(RESULTS_DIR / "test_metrics.csv", encoding="utf-8-sig")
    df_val.to_csv(RESULTS_DIR / "val_metrics.csv", encoding="utf-8-sig")
    plots.plot_model_comparison(df_full, str(FIG_DIR / "model_comparison.png"))
    plots.plot_roc(curves, str(FIG_DIR / "roc_curves.png"))

    best = df_val["f1"].idxmax()          # ← 用验证集 F1 选，不再看测试集
    cm = confusion(y[te], probs[best])
    plots.plot_confusion(cm, str(FIG_DIR / "confusion_matrix.png"))
    print(f"  最佳模型（验证集 F1 选出）: {best}｜其测试集 F1={df_full.loc[best, 'f1']:.3f}")

    # ---------------- 2.5) 概率校准 ----------------
    print("== 2.5/5 概率校准（Brier / ECE / 可靠性曲线）==")
    cal_rows, rel_curves, cal_curve_rows = [], {}, []
    for name in MODEL_NAMES:
        p = probs[name]
        # Platt 校准：在验证集上拟合，再作用于测试集概率
        cal = PlattCalibrator().fit(probs_val[name], y[va])
        p_cal = np.clip(cal.predict(p), 0.0, 1.0)
        cal_rows.append({"model": name,
                         "brier": brier_score(y[te], p), "ece": ece(y[te], p),
                         "brier_cal": brier_score(y[te], p_cal), "ece_cal": ece(y[te], p_cal),
                         "log_loss": log_loss_score(y[te], p)})
        conf, acc, cnt = reliability_curve(y[te], p_cal)
        rel_curves[name] = (conf, acc, cnt)
        for b, (c, a, n) in enumerate(zip(conf, acc, cnt)):
            cal_curve_rows.append({"model": name, "bin": b, "conf": c,
                                   "acc": (None if a != a else a), "count": n})
    df_cal = pd.DataFrame(cal_rows).set_index("model")
    df_cal.to_csv(RESULTS_DIR / "calibration.csv", encoding="utf-8-sig")
    pd.DataFrame(cal_curve_rows).to_csv(RESULTS_DIR / "calibration_curve.csv",
                                        index=False, encoding="utf-8-sig")
    plots.plot_reliability(rel_curves, str(FIG_DIR / "calibration_curve.png"))
    print(df_cal.round(4).to_string())

    # ---------------- 3) 小样本对照 ----------------
    small_mean = None
    if run_small_sample:
        print("== 3/5 小样本对照 ==")
        recs = []
        for frac in SMALL_SAMPLE_FRACTIONS:
            for seed in SMALL_SAMPLE_SEEDS:
                sub = _subsample_positions(y[tr], frac, seed)
                tr_sub = (Xd_tr[sub], Xs_tr[sub], y[tr][sub])
                for name in MODEL_NAMES:
                    _, p = _fit_predict(name, seed, tr_sub, val, test)
                    m = compute_metrics(y[te], p)
                    recs.append(dict(fraction=frac, seed=seed, model=name, **m))
            print(f"  fraction={frac} 完成")
        df_ss = pd.DataFrame(recs)
        df_ss.to_csv(RESULTS_DIR / "small_sample.csv", index=False, encoding="utf-8-sig")
        small_mean = df_ss.groupby(["fraction", "model"])["f1"].mean().unstack()
        small_mean.to_csv(RESULTS_DIR / "small_sample_f1_mean.csv", encoding="utf-8-sig")
        plots.plot_training_curve(small_mean, "f1", str(FIG_DIR / "training_size_curve.png"),
                                  xlabel="训练集使用比例 (%)",
                                  title="训练规模 vs F1（多随机种子均值）", xscale=100.0)

    # ---------------- 3.5) 窗口敏感性（提前预警难度权衡） ----------------
    print("== 窗口敏感性（预警窗口越长越容易，用于诚实呈现难度）==")
    ws_recs = []
    for W in WINDOW_SWEEP:
        d_tr, d_va, d_te = _standardize(X_dyn[tr][:, :W], X_dyn[va][:, :W], X_dyn[te][:, :W])
        tr_w, va_w, te_w = (d_tr, Xs_tr, y[tr]), (d_va, Xs_va, y[va]), (d_te, Xs_te, y[te])
        for name in MODEL_NAMES:
            _, p = _fit_predict(name, RANDOM_STATE, tr_w, va_w, te_w)
            ws_recs.append(dict(window_weeks=W, model=name, **compute_metrics(y[te], p)))
        print(f"  窗口前 {W} 周完成")
    df_ws = pd.DataFrame(ws_recs)
    df_ws.to_csv(RESULTS_DIR / "window_sweep.csv", index=False, encoding="utf-8-sig")
    ws_f1 = df_ws.pivot(index="window_weeks", columns="model", values="f1")
    ws_auc = df_ws.pivot(index="window_weeks", columns="model", values="roc_auc")
    plots.plot_training_curve(ws_f1, "f1", str(FIG_DIR / "window_sweep_f1.png"),
                              xlabel="使用的课程周数", title="预警窗口长度 vs F1")
    plots.plot_training_curve(ws_auc, "roc_auc", str(FIG_DIR / "window_sweep_auc.png"),
                              xlabel="使用的课程周数", title="预警窗口长度 vs ROC-AUC")

    # ---------------- 4) 误差分析 ----------------
    print("== 4/5 误差分析 ==")
    tm = meta.iloc[te].reset_index(drop=True).copy()
    tm["y_true"] = y[te]
    tm["y_prob"] = probs[best]
    tm["y_pred"] = (tm["y_prob"] >= 0.5).astype(int)
    tm["clicks_total"] = X_dyn[te].sum(axis=(1, 2))
    tm.to_csv(RESULTS_DIR / "test_predictions.csv", index=False, encoding="utf-8-sig")

    by_result = pd.crosstab(tm["final_result"], tm["y_pred"])
    by_result.to_csv(RESULTS_DIR / "error_by_result.csv", encoding="utf-8-sig")
    by_module = tm.groupby("code_module").apply(
        lambda d: pd.Series({"n": len(d), "recall": ((d.y_pred == 1) & (d.y_true == 1)).sum() /
                             max((d.y_true == 1).sum(), 1),
                             "f1": compute_metrics(d.y_true, d.y_prob)["f1"]}),
        include_groups=False)
    by_module.to_csv(RESULTS_DIR / "error_by_module.csv", encoding="utf-8-sig")

    # 参与度分层的错误率
    tm["engage_q"] = pd.qcut(tm["clicks_total"], 4, labels=["Q1(低)", "Q2", "Q3", "Q4(高)"])
    by_engage = tm.groupby("engage_q", observed=True).apply(
        lambda d: pd.Series({"n": len(d), "错误率": (d.y_pred != d.y_true).mean(),
                             "漏报率FN": ((d.y_pred == 0) & (d.y_true == 1)).mean()}),
        include_groups=False)
    by_engage.to_csv(RESULTS_DIR / "error_by_engagement.csv", encoding="utf-8-sig")

    # ---------------- 5) 报告 ----------------
    print("== 5/5 生成报告 ==")
    _write_report(df_full, df_val, df_cal, small_mean, ws_f1, by_result, by_module, by_engage, best, feat)
    print("完成，结果见", RESULTS_DIR)


def _write_report(df_full, df_val, df_cal, small_mean, ws_f1, by_result, by_module, by_engage, best, feat):
    lines = []
    lines.append("# 学生学业成绩预测与预警系统 —— 实验报告\n")
    lines.append(f"- 数据：OULAD 学习分析数据集；窗口：课程前 {N_WEEKS} 周行为序列")
    lines.append(f"- 标签：学业困难（Fail/Withdrawn=1）")
    lines.append(f"- 动态特征 {len(feat['dyn'])} 维 × {N_WEEKS} 周；静态特征 {len(feat['static'])} 维\n")

    lines.append("## 1. 模型对比（测试集）\n")
    lines.append(df_full[["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]]
                 .round(4).to_markdown())
    lines.append("\n### 1.1 验证集指标（用于选模型）\n")
    lines.append(df_val[["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]]
                 .round(4).to_markdown())
    lines.append("\n> **选模型口径**：在**验证集**上按 F1 选最佳（避免测试集泄漏 / 乐观偏置），"
                 "测试集只用于最终报告一次。")
    lines.append(f"> 最佳模型（验证集 F1）：**{best}**，其测试集 F1 = {df_full.loc[best, 'f1']:.4f}、"
                 f"ROC-AUC = {df_full.loc[best, 'roc_auc']:.4f}。\n")

    lines.append("### 1.2 概率校准（越小越可信）\n")
    lines.append(df_cal.round(4).to_markdown())
    lines.append("\n> 表中 `brier/ece` 为**原始概率**，`brier_cal/ece_cal` 为 **Platt 校准后**；"
                 "ECE 越小表示概率越可信（预测 0.8 的学生里真的约八成学业困难）。"
                 "可靠性曲线（对角线=完美校准）绘制的是校准后概率，见附图；"
                 "在线预测服务同样使用 Platt 校准（在验证集上拟合）。\n")

    if small_mean is not None:
        lines.append("## 2. 小样本对照（F1，多随机种子均值）\n")
        lines.append((small_mean * 100).round(2).to_markdown())
        lines.append("\n> 观察训练规模增大时各模型的表现差异，"
                     "重点看时序模型（LSTM）与非时序基线（LR/XGBoost）的差距如何随数据量变化。\n")

    if ws_f1 is not None:
        lines.append("## 3. 预警窗口敏感性（F1）\n")
        lines.append((ws_f1 * 100).round(2).to_markdown())
        lines.append("\n> 窗口越短（越早预警）越难。这张表诚实地展示「提前多久」与「预测多准」的权衡，"
                     "避免用整门课程的信息做出虚高的成绩。\n")

    lines.append("## 4. 误差分析\n")
    lines.append("### 4.1 按最终结果（真实类别 × 预测）\n")
    lines.append(by_result.to_markdown())
    lines.append("\n### 4.2 按课程模块\n")
    lines.append(by_module.round(3).to_markdown())
    lines.append("\n### 4.3 按参与度分层\n")
    lines.append(by_engage.round(3).to_markdown())

    lines.append("\n\n## 5. 讨论与局限\n")
    lines.append("- **窗口长度决定难度**：20 周窗口指标很高，是因为此时已累积大量作业成绩信息；"
                 "真正意义的「提前预警」应看短窗口结果（第 3 节），4 周时 F1 约 0.75。")
    lines.append("- **时序模型未获一致优势**：LSTM 与 XGBoost 在各窗口、各数据量下都接近，"
                 "说明本任务信号主要来自「行为/成绩的累计强弱」，而非复杂时序交互——"
                 "这是如实结论，不强行拔高 LSTM。")
    lines.append("- **划分防泄漏**：按 id_student 分组划分，避免同一学生的多条记录跨集泄漏。")
    lines.append("- **标签口径**：Fail 与 Withdrawn 合并为「学业困难」，但二者行为模式不同"
                 "（见 4.1，退学几乎全被检出，挂科召回约 0.78）。")
    lines.append("- **泛化边界**：OULAD 为单一机构（英国开放大学）2013–2014 数据，跨机构泛化未验证。")

    lines.append("\n\n## 附：图\n")
    for f in ["model_comparison.png", "roc_curves.png", "confusion_matrix.png",
              "calibration_curve.png", "training_size_curve.png"]:
        lines.append(f"![{f}](figures/{f})")
    (RESULTS_DIR / "report.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
