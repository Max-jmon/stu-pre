#!/usr/bin/env python
"""一键运行：构建数据 -> 模型对比 -> 小样本对照 -> 窗口敏感性 -> 误差分析 -> 生成报告。

用法（在项目根目录）：
    python scripts/run_all.py                # 完整流程
    python scripts/run_all.py --rebuild       # 强制重建特征数据集
    python scripts/run_all.py --no-small-sample
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.experiment import main  # noqa: E402


def cli():
    ap = argparse.ArgumentParser(description="学生学业成绩预测与预警系统")
    ap.add_argument("--rebuild", action="store_true", help="强制重建特征数据集")
    ap.add_argument("--no-small-sample", action="store_true", help="跳过小样本对照实验")
    a = ap.parse_args()
    main(build=a.rebuild, run_small_sample=not a.no_small_sample)


if __name__ == "__main__":
    cli()
