#!/usr/bin/env python
"""训练并保存「在线预测」用的模型包（models/bundle/）。

口径（避免测试集泄漏）：
- 模型在**训练集**上训练
- **概率校准器在验证集上拟合**（Isotonic Regression）
- 测试集只用于报告最终指标

产物：bundle.json / xgb.pkl / lstm.pt / calibrators.pkl
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import LSTM_PARAMS, N_WEEKS, RANDOM_STATE  # noqa: E402
from src.data import STATIC_CAT, _static_and_label, build_dataset, load_raw  # noqa: E402
from src.experiment import _split  # noqa: E402
from src.metrics import brier_score, compute_metrics, ece  # noqa: E402
from src.models import build_model  # noqa: E402
from src.serving import ModelBundle, PlattCalibrator, apply_std, standardize_fit  # noqa: E402

OUT = ROOT / "models" / "bundle"


def main():
    X_dyn, X_static, y, meta, feat = build_dataset()
    groups = meta["id_student"].to_numpy()
    tr, va, te = _split(y, groups)
    print(f"训练 {len(tr)}｜校准(验证) {len(va)}｜测试 {len(te)}")

    dyn_mean, dyn_std = standardize_fit(X_dyn[tr])
    sta_mean, sta_std = standardize_fit(X_static[tr])

    def prep(idx):
        return (apply_std(X_dyn[idx], dyn_mean, dyn_std),
                apply_std(X_static[idx], sta_mean, sta_std))

    d_tr, s_tr = prep(tr)
    d_va, s_va = prep(va)
    d_te, s_te = prep(te)

    bundle = ModelBundle({
        "n_weeks": N_WEEKS,
        "dyn_features": feat["dyn"],
        "static_features": feat["static"],
        "cat_cols": STATIC_CAT,
        "dyn_mean": dyn_mean.tolist(), "dyn_std": dyn_std.tolist(),
        "static_mean": sta_mean.tolist(), "static_std": sta_std.tolist(),
        "lstm_params": LSTM_PARAMS,
    })
    static_df = _static_and_label(load_raw())
    bundle.meta["cat_values"] = {c: sorted(static_df[c].astype(str).unique().tolist()) for c in STATIC_CAT}

    metrics = {}
    for name, key in [("XGBoost", "xgboost"), ("LSTM", "lstm")]:
        m = build_model(name, seed=RANDOM_STATE, cfg=LSTM_PARAMS)
        m.fit(d_tr, s_tr, y[tr])

        # 概率校准：在验证集上拟合 Platt scaling（平滑、不会饱和到 0/1）
        p_va = m.predict_proba(d_va, s_va)
        cal = PlattCalibrator().fit(p_va, y[va])
        bundle.calibrators[key] = cal
        bundle.models[key] = m if key == "lstm" else m.model

        p_te = np.clip(cal.predict(m.predict_proba(d_te, s_te)), 0.0, 1.0)
        met = compute_metrics(y[te], p_te)
        met.update(brier=brier_score(y[te], p_te), ece=ece(y[te], p_te))
        metrics[key] = met
        print(f"{name:8s} 校准后 测试F1={met['f1']:.4f} AUC={met['roc_auc']:.4f} "
              f"Brier={met['brier']:.4f} ECE={met['ece']:.4f}")

    bundle.meta["test_metrics"] = metrics
    bundle.meta["calibration"] = "Platt scaling（在验证集上拟合）"
    bundle.save(OUT)
    print("完成。")


if __name__ == "__main__":
    main()
