"""模型：LSTM 时序模型 + 三个非时序基线。

统一接口：
    model.fit(X_dyn, X_static, y)            -> self
    model.predict_proba(X_dyn, X_static)     -> P(学业困难)
其中 X_dyn: (n, T, F_dyn)，X_static: (n, F_static)。
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier


def flatten(X_dyn: np.ndarray, X_static: np.ndarray) -> np.ndarray:
    """把时间序列展平，供非时序基线使用。"""
    return np.concatenate([X_dyn.reshape(len(X_dyn), -1), X_static], axis=1)


# --------------------------------------------------------------------------- #
# 非时序基线
# --------------------------------------------------------------------------- #
class SklearnModel:
    def __init__(self, name: str, seed: int = 0):
        self.name = name
        if name == "LogisticRegression":
            self.model = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed)
        elif name == "RandomForest":
            self.model = RandomForestClassifier(
                n_estimators=300, min_samples_leaf=2, class_weight="balanced",
                n_jobs=-1, random_state=seed)
        elif name == "XGBoost":
            self.model = XGBClassifier(
                n_estimators=400, max_depth=5, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8, eval_metric="logloss",
                n_jobs=-1, random_state=seed)
        else:
            raise ValueError(f"未知模型: {name}")

    def fit(self, X_dyn, X_static, y):
        self.model.fit(flatten(X_dyn, X_static), y)
        return self

    def predict_proba(self, X_dyn, X_static):
        return self.model.predict_proba(flatten(X_dyn, X_static))[:, 1]


# --------------------------------------------------------------------------- #
# LSTM / GRU 时序模型（序列编码 + 静态特征拼接）
# --------------------------------------------------------------------------- #
class SeqNet(nn.Module):
    def __init__(self, f_dyn, f_static, hidden=64, num_layers=1, dropout=0.3, cell="lstm"):
        super().__init__()
        rnn_cls = nn.LSTM if cell == "lstm" else nn.GRU
        self.rnn = rnn_cls(f_dyn, hidden, num_layers=num_layers, batch_first=True,
                           dropout=dropout if num_layers > 1 else 0.0)
        self.head = nn.Sequential(
            nn.Linear(hidden + f_static, hidden), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, x_dyn, x_static):
        out, _ = self.rnn(x_dyn)
        z = torch.cat([out[:, -1, :], x_static], dim=1)
        return self.head(z).squeeze(-1)


class TorchSeqModel:
    def __init__(self, name="LSTM", hidden_dim=64, num_layers=1, dropout=0.3,
                 lr=1e-3, epochs=30, batch_size=128, weight_decay=1e-4,
                 seed=0, device=None):
        self.name = name
        self.cell = "lstm" if name == "LSTM" else "gru"
        self.hidden_dim, self.num_layers, self.dropout = hidden_dim, num_layers, dropout
        self.lr, self.epochs, self.batch_size = lr, epochs, batch_size
        self.weight_decay, self.seed = weight_decay, seed
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.net = None

    def fit(self, X_dyn, X_static, y, X_val=None, S_val=None, y_val=None):
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        xd = torch.tensor(np.nan_to_num(X_dyn), dtype=torch.float32)
        xs = torch.tensor(np.nan_to_num(X_static), dtype=torch.float32)
        yt = torch.tensor(y, dtype=torch.float32)

        self.net = SeqNet(X_dyn.shape[2], X_static.shape[1], self.hidden_dim,
                          self.num_layers, self.dropout, self.cell).to(self.device)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        lossf = nn.BCEWithLogitsLoss()

        best_state, best_auc = None, -np.inf
        n = len(xd)
        for _ in range(self.epochs):
            self.net.train()
            perm = np.random.permutation(n)
            for i in range(0, n, self.batch_size):
                idx = perm[i:i + self.batch_size]
                opt.zero_grad()
                logit = self.net(xd[idx].to(self.device), xs[idx].to(self.device))
                loss = lossf(logit, yt[idx].to(self.device))
                loss.backward()
                opt.step()
            if X_val is not None and y_val is not None:
                p = self.predict_proba(X_val, S_val)
                auc = roc_auc_score(y_val, p)
                if auc > best_auc:
                    best_auc = auc
                    best_state = {k: v.detach().clone() for k, v in self.net.state_dict().items()}
        if best_state is not None:
            self.net.load_state_dict(best_state)
        return self

    @torch.no_grad()
    def predict_proba(self, X_dyn, X_static):
        self.net.eval()
        xd = torch.tensor(np.nan_to_num(X_dyn), dtype=torch.float32).to(self.device)
        xs = torch.tensor(np.nan_to_num(X_static), dtype=torch.float32).to(self.device)
        return torch.sigmoid(self.net(xd, xs)).cpu().numpy()


def build_model(name: str, seed: int, cfg: dict):
    """按名称构造模型（cfg 为 LSTM_PARAMS）。"""
    if name in ("LogisticRegression", "RandomForest", "XGBoost"):
        return SklearnModel(name, seed=seed)
    if name in ("LSTM", "GRU"):
        return TorchSeqModel(name=name, seed=seed, **cfg)
    raise ValueError(name)
