"""后端配置：进程环境变量 > 项目根目录 `.env` > 代码内演示默认值。

`.env` 用手写解析（约 10 行），不额外引入 python-dotenv；
生产必须覆盖 APP_SECRET_KEY 与 APP_CORS_ORIGINS。
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]          # 项目根目录


def _load_dotenv(path: Path) -> None:
    """把 `.env` 里的键值读进 os.environ（不覆盖已存在的变量）。"""
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        os.environ.setdefault(key.strip(), val.strip().strip('"').strip("'"))


_load_dotenv(ROOT / ".env")


def _env_int(key: str, default: int) -> int:
    try:
        return int(os.getenv(key, default))
    except (TypeError, ValueError):
        return default


def _env_float(key: str, default: float) -> float:
    try:
        return float(os.getenv(key, default))
    except (TypeError, ValueError):
        return default


def _env_list(key: str, default: list[str]) -> list[str]:
    raw = os.getenv(key, "")
    items = [x.strip() for x in raw.split(",") if x.strip()]
    return items or default


ENV = os.getenv("APP_ENV", "dev")                    # dev / prod，仅用于日志与文档提示

DB_PATH = Path(os.getenv("APP_DB_PATH", str(ROOT / "backend" / "app.db")))
MODEL_DIR = Path(os.getenv("APP_MODEL_DIR", str(ROOT / "models" / "bundle")))
RESULTS_DIR = Path(os.getenv("APP_RESULTS_DIR", str(ROOT / "results")))
FRONTEND_DIST = Path(os.getenv("APP_FRONTEND_DIST", str(ROOT / "frontend" / "dist")))

# 生产环境必须通过 APP_SECRET_KEY 覆盖；默认值仅用于本地演示
SECRET_KEY = os.getenv("APP_SECRET_KEY", "dev-only-insecure-secret-override-in-production")
ALGORITHM = "HS256"
TOKEN_EXPIRE_MINUTES = _env_int("APP_TOKEN_EXPIRE_MINUTES", 60 * 24)

# 跨域白名单：默认放开是给独立前端联调用的；两条正式运行路径（Vite 代理 / 同源静态托管）
# 都不产生跨域，生产请收窄为具体域名。
CORS_ORIGINS = _env_list("APP_CORS_ORIGINS", ["*"])

# 日志：text 便于本地看，json 便于日志采集（ELK / Loki）
LOG_LEVEL = os.getenv("APP_LOG_LEVEL", "INFO").upper()
LOG_FORMAT = os.getenv("APP_LOG_FORMAT", "text").lower()

# 批量预测保留策略：>0 时每轮批量完成后自动只保留最近 N 批（0=不自动清理，用接口手动清理）
BATCH_RETENTION = _env_int("APP_BATCH_RETENTION", 0)

# 异步批量任务：单进程内存注册表容量（超出后淘汰最旧的已完成任务）
JOB_KEEP = _env_int("APP_JOB_KEEP", 50)

# LLM 预警解读（智谱 GLM，OpenAI 兼容协议，换 base_url 即可切厂商）；不配置 Key 时自动降级为规则模板
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://open.bigmodel.cn/api/paas/v4")
LLM_MODEL = os.getenv("LLM_MODEL", "glm-4-flash")
LLM_TIMEOUT = _env_float("LLM_TIMEOUT", 30)
