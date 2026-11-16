"""FastAPI 应用入口。

启动（在项目根目录）：
    uvicorn backend.app.main:app --reload --port 8000
若已构建前端（frontend/dist），根路径 "/" 会直接托管前端页面。

启动顺序：初始化日志 → 建表/迁移（幂等）→ 挂中间件 → 注册路由 → 托管前端
→ 后台线程预热模型包（torch 冷加载约 8s，不预热就会算进第一个用户的请求）。
"""
import logging
import threading
from contextlib import asynccontextmanager
from datetime import datetime

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from .config import CORS_ORIGINS, ENV, FRONTEND_DIST
from .db import Base, engine
from .logging_conf import setup_logging
from .middleware import RequestContextMiddleware
from .migrations import ensure_schema
from .routers import analytics, auth, predict, students

log = logging.getLogger("app.startup")

setup_logging()
STARTED_AT = datetime.utcnow()
ensure_schema(engine, Base.metadata)      # 建缺失的表 + 应用增量迁移（重复启动安全）


def _warmup_model() -> None:
    """后台预热模型包：首次 batch 从 9s 级降到亚秒级。失败不影响服务启动。"""
    try:
        from .ml_service import get_bundle

        bundle = get_bundle()
        log.info("模型包预热完成：%d 周 × %d 维动态特征，校准=%s", bundle.n_weeks,
                 len(bundle.dyn_features), bundle.meta.get("calibration", "无"))
    except Exception:                     # noqa: BLE001 —— 预热失败只降级，不阻塞启动
        log.exception("模型包预热失败（首个预测请求会变慢）")


@asynccontextmanager
async def lifespan(_: FastAPI):
    threading.Thread(target=_warmup_model, name="model-warmup", daemon=True).start()
    yield


app = FastAPI(title="学生学业成绩预测与预警系统 API", version="1.1.0",
              description="OULAD 学习行为 → LSTM/XGBoost → 学业困难风险预警",
              lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS, allow_credentials=True,
    allow_methods=["*"], allow_headers=["*"], expose_headers=["X-Request-ID"],
)
app.add_middleware(RequestContextMiddleware)   # 最后添加 = 最外层，先拿到 request_id

app.include_router(auth.router)
app.include_router(students.router)
app.include_router(predict.router)
app.include_router(analytics.router)


@app.get("/api/health")
def health():
    return {"status": "ok", "env": ENV,
            "uptime_seconds": round((datetime.utcnow() - STARTED_AT).total_seconds(), 1)}


# 前端构建产物托管（放在最后，避免抢占 /api）
if FRONTEND_DIST.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIST), html=True), name="frontend")
