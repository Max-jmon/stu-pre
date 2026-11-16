"""评估指标：分类指标 + 概率校准指标（Brier / ECE / 可靠性曲线）。"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score,
    log_loss, precision_score, recall_score, roc_auc_score, roc_curve,
)


def compute_metrics(y_true, y_prob, threshold: float = 0.5) -> dict:
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_prob),
        "pr_auc": average_precision_score(y_true, y_prob),
    }


def confusion(y_true, y_prob, threshold: float = 0.5):
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    return confusion_matrix(y_true, y_pred)


def roc_points(y_true, y_prob):
    return roc_curve(y_true, y_prob)[:2]


# --------------------------------------------------------------------------- #
# 概率校准
# --------------------------------------------------------------------------- #
def brier_score(y_true, y_prob) -> float:
    """Brier 分数：越小越好（概率与真实标签的均方误差）。"""
    return float(np.mean((np.asarray(y_prob) - np.asarray(y_true)) ** 2))


def log_loss_score(y_true, y_prob) -> float:
    return float(log_loss(y_true, np.clip(y_prob, 1e-6, 1 - 1e-6)))


def ece(y_true, y_prob, n_bins: int = 10) -> float:
    """期望校准误差 ECE：预测概率与实际正类频率的加权平均偏差，越小越可信。"""
    y_true = np.asarray(y_true)
    p = np.asarray(y_prob)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.digitize(p, edges[1:-1])
    total = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.sum() == 0:
            continue
        total += m.mean() * abs(p[m].mean() - y_true[m].mean())
    return float(total)


def reliability_curve(y_true, y_prob, n_bins: int = 10):
    """可靠性曲线：返回 (每个分箱的平均预测概率, 实际正类比例, 样本数)。"""
    y_true = np.asarray(y_true)
    p = np.asarray(y_prob)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.digitize(p, edges[1:-1])
    conf, acc, cnt = [], [], []
    for b in range(n_bins):
        m = idx == b
        conf.append(float(p[m].mean()) if m.sum() else float((edges[b] + edges[b + 1]) / 2))
        acc.append(float(y_true[m].mean()) if m.sum() else np.nan)
        cnt.append(int(m.sum()))
    return conf, acc, cnt
