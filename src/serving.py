"""模型服务化：保存/加载模型、标准化与校准参数、单样本预测与「影响因素」解释。

由 `scripts/train_for_serving.py` 产出 `models/bundle/`，后端 `backend/` 加载它做在线预测。
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np

from .config import N_WEEKS
from .data import STATIC_CAT, STATIC_NUM

# --------------------------------------------------------------------------- #
# 特征中文名（用于「影响因素」解释）
# --------------------------------------------------------------------------- #
DYN_FEATURE_CN = {
    "clicks_total": "周点击量", "active_days": "周活跃天数", "distinct_sites": "周访问资源数",
    "n_due_cum": "累计应做作业数", "n_submitted_cum": "累计已交作业数",
    "n_missing_cum": "累计缺交作业数", "avg_score_cum": "累计平均成绩",
}
DYN_ACTIVITY_CN = {
    "clicks_oucontent": "课程内容点击", "clicks_forumng": "论坛互动点击", "clicks_quiz": "测验点击",
    "clicks_resource": "资源点击", "clicks_homepage": "主页点击", "clicks_subpage": "子页点击",
    "clicks_url": "外链点击", "clicks_glossary": "词汇表点击", "clicks_folder": "文件夹点击",
    "clicks_questionnaire": "问卷点击", "clicks_dualpane": "双栏点击", "clicks_htmlactivity": "互动活动点击",
    "clicks_oucollaborate": "协作点击", "clicks_ouelluminate": "直播点击", "clicks_ouwiki": "Wiki 点击",
    "clicks_externalquiz": "外部测验点击", "clicks_page": "页面点击", "clicks_repeatactivity": "重复活动点击",
    "clicks_dataplus": "数据工具点击", "clicks_sharedsubpage": "共享页点击",
}
STATIC_NUM_CN = {
    "num_of_prev_attempts": "既往重修次数", "studied_credits": "本轮修读学分",
    "date_registration": "注册时间（距开课）",
}
CAT_LABEL = {
    "gender": "性别", "region": "生源地区", "highest_education": "入学学历",
    "imd_band": "地区发展指数", "age_band": "年龄段", "disability": "是否残障",
}


def _dyn_label(name: str) -> str:
    return DYN_FEATURE_CN.get(name) or DYN_ACTIVITY_CN.get(name) or name


# --------------------------------------------------------------------------- #
def standardize_fit(X: np.ndarray):
    flat = X.reshape(-1, X.shape[-1])
    return flat.mean(0).astype(np.float32), (flat.std(0) + 1e-8).astype(np.float32)


def apply_std(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((X - mean) / std).astype(np.float32)


class PlattCalibrator:
    """Platt scaling：在 logit 空间做一维逻辑回归，输出平滑概率（不会出现整 0/1）。"""

    def __init__(self):
        self.model = None

    @staticmethod
    def _logit(p):
        p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))

    def fit(self, prob, y):
        from sklearn.linear_model import LogisticRegression
        self.model = LogisticRegression(C=1.0, max_iter=1000).fit(
            self._logit(prob).reshape(-1, 1), y)
        return self

    def predict(self, prob):
        return self.model.predict_proba(self._logit(prob).reshape(-1, 1))[:, 1]


# --------------------------------------------------------------------------- #
class ModelBundle:
    """封装「XGBoost + LSTM」两个模型、预处理参数、概率校准器与解释能力。"""

    def __init__(self, meta: dict):
        self.meta = meta
        self.dyn_features: list = meta["dyn_features"]
        self.static_features: list = meta["static_features"]
        self.n_weeks: int = meta.get("n_weeks", N_WEEKS)
        self.cat_values: dict = meta.get("cat_values", {})
        self.num_cols = STATIC_NUM
        self.cat_cols = STATIC_CAT
        self.dyn_mean = np.array(meta["dyn_mean"], dtype=np.float32)
        self.dyn_std = np.array(meta["dyn_std"], dtype=np.float32)
        self.static_mean = np.array(meta["static_mean"], dtype=np.float32)
        self.static_std = np.array(meta["static_std"], dtype=np.float32)
        self.models: dict = {}
        self.calibrators: dict = {}          # {model: IsotonicRegression}

    # ---------------- 特征拼装 ----------------
    def build_static(self, attrs: dict) -> np.ndarray:
        vec = np.zeros(len(self.static_features), dtype=np.float32)
        idx = {name: i for i, name in enumerate(self.static_features)}
        for c in self.num_cols:
            if c in idx:
                vec[idx[c]] = float(attrs.get(c, 0) or 0)
        for c in self.cat_cols:
            name = f"dummy_{attrs.get(c)}"
            if name in idx:
                vec[idx[name]] = 1.0
        return vec

    def build_dyn(self, weekly: list[dict]) -> np.ndarray:
        seq = np.zeros((self.n_weeks, len(self.dyn_features)), dtype=np.float32)
        for w in range(min(self.n_weeks, len(weekly))):
            row = weekly[w]
            for j, f in enumerate(self.dyn_features):
                seq[w, j] = float(row.get(f, 0) or 0)
        return seq

    def _prep(self, dyn_raw: np.ndarray, static_raw: np.ndarray):
        dyn = np.asarray(dyn_raw, dtype=np.float32)
        if dyn.ndim == 2:                       # 单样本 (T, F) -> (1, T, F)
            dyn = dyn[None, :, :]
        sta = np.asarray(static_raw, dtype=np.float32)
        if sta.ndim == 1:                       # 单样本 (F,) -> (1, F)
            sta = sta[None, :]
        dyn = apply_std(dyn, self.dyn_mean, self.dyn_std)
        sta = apply_std(sta, self.static_mean, self.static_std)
        return dyn, sta

    # ---------------- 预测（含校准） ----------------
    def _raw_prob(self, model: str, dyn: np.ndarray, sta: np.ndarray) -> np.ndarray:
        if model == "xgboost":
            from .models import flatten
            return np.asarray(self.models["xgboost"].predict_proba(flatten(dyn, sta)))[:, 1]
        return np.asarray(self.models["lstm"].predict_proba(dyn, sta)).ravel()

    def _calibrate(self, model: str, prob: np.ndarray) -> np.ndarray:
        cal = self.calibrators.get(model)
        if cal is None:
            return prob
        return np.clip(cal.predict(prob), 0.0, 1.0)

    def predict_one(self, dyn_raw, static_raw, model: str = "xgboost") -> float:
        dyn, sta = self._prep(dyn_raw, static_raw)
        return float(self._calibrate(model, self._raw_prob(model, dyn, sta))[0])

    def predict_batch(self, dyn_raw, static_raw, model: str = "xgboost") -> np.ndarray:
        dyn, sta = self._prep(dyn_raw, static_raw)
        return self._calibrate(model, self._raw_prob(model, dyn, sta))

    # ---------------- 影响因素解释（XGBoost 原生贡献值 = SHAP 值） ----------------
    def static_label(self, name: str) -> str:
        if name in STATIC_NUM_CN:
            return STATIC_NUM_CN[name]
        if name.startswith("dummy_"):
            v = name[len("dummy_"):]
            for col, vals in self.cat_values.items():
                if v in vals:
                    return f"{CAT_LABEL.get(col, col)}（{v}）"
            return v
        return name

    def explain_one(self, dyn_raw, static_raw, top_k: int = 8) -> dict:
        """返回对单个学生影响最大的若干因素（正=提高风险，负=降低风险）。"""
        if "xgboost" not in self.models:
            return {"available": False, "factors": []}
        dyn, sta = self._prep(dyn_raw, static_raw)
        from .models import flatten
        X = flatten(dyn, sta)
        contribs = np.asarray(
            self.models["xgboost"].get_booster().predict(
                _dmatrix(X), pred_contribs=True))[0][:-1]   # 去掉 bias 项

        n_dyn = len(self.dyn_features)
        items = []
        for i, c in enumerate(contribs):
            if i < n_dyn * self.n_weeks:
                w, j = divmod(i, n_dyn)
                items.append({"label": f"第 {w + 1} 周 · {_dyn_label(self.dyn_features[j])}",
                              "contribution": float(c)})
            else:
                items.append({"label": self.static_label(self.static_features[i - n_dyn * self.n_weeks]),
                              "contribution": float(c)})
        items.sort(key=lambda x: -abs(x["contribution"]))
        top = items[:top_k]

        base = float(np.asarray(self.models["xgboost"].get_booster().predict(_dmatrix(X), output_margin=True))[0])
        return {"available": True, "base_value": base, "raw_prob": float(self._raw_prob("xgboost", dyn, sta)[0]),
                "factors": [{"label": t["label"], "contribution": round(t["contribution"], 4),
                             "direction": "提高风险" if t["contribution"] > 0 else "降低风险"} for t in top]}

    # ---------------- 持久化 ----------------
    def save(self, out_dir: Path):
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        meta = dict(self.meta)
        meta.update({
            "dyn_mean": self.dyn_mean.tolist(), "dyn_std": self.dyn_std.tolist(),
            "static_mean": self.static_mean.tolist(), "static_std": self.static_std.tolist(),
        })
        (out_dir / "bundle.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        joblib.dump(self.models["xgboost"], out_dir / "xgb.pkl")
        joblib.dump(self.calibrators, out_dir / "calibrators.pkl")
        import torch
        torch.save(self.models["lstm"].net.state_dict(), out_dir / "lstm.pt")
        print("已保存模型包 ->", out_dir)

    @classmethod
    def load(cls, in_dir: Path) -> "ModelBundle":
        in_dir = Path(in_dir)
        meta = json.loads((in_dir / "bundle.json").read_text(encoding="utf-8"))
        b = cls(meta)

        b.models["xgboost"] = joblib.load(in_dir / "xgb.pkl")      # 原生 sklearn XGBClassifier

        import torch
        from .models import SeqNet, TorchSeqModel
        p = meta["lstm_params"]
        net = SeqNet(len(meta["dyn_features"]), len(meta["static_features"]),
                     p["hidden_dim"], p["num_layers"], p["dropout"], "lstm")
        net.load_state_dict(torch.load(in_dir / "lstm.pt", map_location="cpu"))
        tm = TorchSeqModel(name="LSTM", seed=0, **p)
        tm.net, tm.device = net, "cpu"
        b.models["lstm"] = tm

        cal_path = in_dir / "calibrators.pkl"
        if cal_path.exists():
            b.calibrators = joblib.load(cal_path)
        return b


def _dmatrix(X: np.ndarray):
    import xgboost as xgb
    return xgb.DMatrix(np.nan_to_num(X))
