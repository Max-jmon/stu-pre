#!/usr/bin/env python
"""一键启动：检查依赖与产物 → 起服务 → 打开浏览器。

用法（项目根目录）：
    py -3.14 run.py                 # 默认 8000 端口并自动开浏览器
    py -3.14 run.py --port 8080     # 换端口
    py -3.14 run.py --no-browser    # 不开浏览器

注意：本机默认 `python`（3.13）可能缺 fastapi/joblib，请用装了依赖的解释器运行本脚本。
"""
from __future__ import annotations

import argparse
import socket
import sys
import threading
import time
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

try:                                    # Windows 控制台默认 GBK，避免中文报错
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

# 模块名 -> pip 包名
REQUIRED = {
    "fastapi": "fastapi", "uvicorn": "uvicorn[standard]", "sqlalchemy": "sqlalchemy",
    "jwt": "pyjwt", "bcrypt": "bcrypt", "numpy": "numpy", "pandas": "pandas",
    "sklearn": "scikit-learn", "xgboost": "xgboost", "torch": "torch", "joblib": "joblib",
}

# 运行必需产物：路径 -> 缺失时怎么办
ARTIFACTS = {
    "models/bundle/bundle.json": "python scripts/train_for_serving.py",
    "models/bundle/xgb.pkl": "python scripts/train_for_serving.py",
    "models/bundle/lstm.pt": "python scripts/train_for_serving.py",
    "backend/app.db": "python backend/seed_db.py",
    "frontend/dist/index.html": "cd frontend && npm install && npm run build",
    "results/test_metrics.csv": "python scripts/run_all.py",
}


def check_python() -> bool:
    if sys.version_info < (3, 10):
        print(f"[X] Python 版本过低：{sys.version.split()[0]}，需要 ≥ 3.10")
        return False
    return True


def check_deps() -> bool:
    missing = []
    for mod, pkg in REQUIRED.items():
        try:
            __import__(mod)
        except ImportError:
            missing.append(pkg)
    if missing:
        print(f"[X] 当前解释器 {sys.executable} 缺少依赖：{', '.join(missing)}")
        print(f"    安装：{Path(sys.executable).name} -m pip install -r requirements.txt -r backend/requirements.txt")
        print("    或改用已装好依赖的解释器，例如：py -3.14 run.py")
        return False
    return True


def check_artifacts() -> bool:
    missing = {p: hint for p, hint in ARTIFACTS.items() if not (ROOT / p).exists()}
    if missing:
        print("[X] 缺少运行产物：")
        for p, hint in missing.items():
            print(f"    {p:<34} -> 先运行：{hint}")
        return False
    return True


def port_available(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


def open_browser_later(url: str, delay: float = 2.5) -> None:
    def _open():
        time.sleep(delay)
        webbrowser.open(url)
    threading.Thread(target=_open, daemon=True).start()


def main() -> int:
    ap = argparse.ArgumentParser(description="学生学业预警系统 · 一键启动")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()

    print("=" * 56)
    print(" 学生学业成绩预测与预警系统")
    print("=" * 56)

    for ok in (check_python(), check_deps(), check_artifacts()):
        if not ok:
            return 1

    if not port_available(args.port):
        print(f"[X] 端口 {args.port} 已被占用。可能已有一个实例在跑：")
        print(f"    打开 http://{args.host}:{args.port} 看看；或换端口：--port 8080")
        return 1

    import uvicorn

    url = f"http://{args.host}:{args.port}"
    print(f"[OK] 依赖与产物齐全")
    print(f"[OK] 服务地址 {url}")
    print("[..] 演示账号：admin/admin123 · teacher/teacher123 · student/student123")
    print("[..] Ctrl+C 停止")
    print("=" * 56)

    if not args.no_browser:
        open_browser_later(url)

    uvicorn.run("backend.app.main:app", host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
