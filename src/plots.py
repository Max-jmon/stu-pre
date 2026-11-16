"""可视化：模型对比、训练规模曲线、ROC、混淆矩阵。"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

PALETTE = "Set2"


def plot_model_comparison(df: pd.DataFrame, out: str,
                          metrics=("f1", "roc_auc", "recall", "precision")):
    """df: index=model, columns=metrics（测试集）。"""
    fig, axes = plt.subplots(1, len(metrics), figsize=(4 * len(metrics), 4))
    for ax, m in zip(np.atleast_1d(axes), metrics):
        sns.barplot(x=df.index, y=df[m], ax=ax, palette=PALETTE, hue=df.index, legend=False)
        ax.set_ylim(0, 1)
        ax.set_title(m)
        ax.tick_params(axis="x", rotation=25)
        for i, v in enumerate(df[m]):
            ax.text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=9)
    fig.suptitle("测试集模型性能对比")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_training_curve(df: pd.DataFrame, metric: str, out: str,
                        xlabel: str = "训练集使用比例 (%)", title: str | None = None,
                        xscale: float = 1.0):
    """df: index=x, columns=model，值=metric（多 seed 均值）。"""
    fig, ax = plt.subplots(figsize=(7, 5))
    for col in df.columns:
        ax.plot(np.asarray(df.index) * xscale, df[col], marker="o", label=col)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(metric)
    ax.set_title(title or f"{xlabel} vs {metric}")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_roc(curves: dict, out: str):
    """curves: {model: (fpr, tpr, auc)}"""
    fig, ax = plt.subplots(figsize=(6, 6))
    for name, (fpr, tpr, auc) in curves.items():
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.6)
    ax.set_xlabel("假阳性率 FPR")
    ax.set_ylabel("真阳性率 TPR")
    ax.set_title("ROC 曲线（测试集）")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_confusion(cm, out: str, labels=("正常", "学业困难")):
    fig, ax = plt.subplots(figsize=(4.5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_xlabel("预测")
    ax.set_ylabel("真实")
    ax.set_title("混淆矩阵（测试集）")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_reliability(curves: dict, out: str):
    """可靠性曲线（校准图）：curves = {model: (conf, acc, counts)}。对角线=完美校准。"""
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "k--", alpha=0.6, label="完美校准")
    for name, (conf, acc, _cnt) in curves.items():
        ax.plot(conf, acc, marker="o", label=name)
    ax.set_xlabel("预测概率（分箱均值）")
    ax.set_ylabel("实际正类比例")
    ax.set_title("可靠性曲线 / 校准图（测试集）")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
