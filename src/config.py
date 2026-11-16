"""全局配置：路径、数据窗口、模型超参、随机种子。

对齐简历项目「学生学业成绩预测与预警系统」：
- 以 OULAD 学习行为点击流构造“周级多变量序列”做时序建模（LSTM）
- 以 LR / XGBoost / RandomForest 作为非时序基线对照
- 做训练规模（小样本）对照实验 + 误差分析
"""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "oulad"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"

# ---------------- 数据处理 ----------------
N_WEEKS = 20            # 用课程前 N 周的行为序列做“提前预警”
INCLUDE_PRE_START = False  # 是否把开课前（date<0）的行为并入第 0 周
VAL_SIZE = 0.15
TEST_SIZE = 0.15
RANDOM_STATE = 42
GROUP_BY_STUDENT = True  # 按 id_student 分组划分，避免同一学生跨集泄漏

# ---------------- 标签 ----------------
AT_RISK_RESULTS = {"Fail", "Withdrawn"}   # 学业困难（1）；Pass/Distinction 为 0

# ---------------- 模型 ----------------
LSTM_PARAMS = dict(hidden_dim=64, num_layers=1, dropout=0.3, lr=1e-3,
                   epochs=30, batch_size=128, weight_decay=1e-4)

# 小样本对照实验
SMALL_SAMPLE_FRACTIONS = [0.1, 0.25, 0.5, 1.0]
SMALL_SAMPLE_SEEDS = [42, 2024, 7]

MODEL_NAMES = ["LogisticRegression", "RandomForest", "XGBoost", "LSTM"]

# 窗口敏感性：只截取前 W 周（特征本身逐周累计，可直接切片）
WINDOW_SWEEP = [4, 8, 12, 20]
