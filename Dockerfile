# syntax=docker/dockerfile:1
# 学生学业预警系统：多阶段构建（前端打成静态产物 → 塞进 Python 运行镜像）
#
# 构建：docker build -t student-risk-warning:1.1.0 .
# 运行：docker run -p 8000:8000 student-risk-warning:1.1.0
#
# 设计取舍：
# - 前端在镜像里构建，运行镜像不含 node，最终镜像只有 Python 运行时 + 静态产物；
# - torch 走 PyTorch 官方 CPU 索引，避免拉 CUDA 版（镜像从 ~2.5GB 降到 ~1GB）；
# - 镜像内自带演示库 backend/app.db（约 1MB，400 名学生 + 批次历史），起容器即可演示；
#   要重建数据：docker compose run --rm app python backend/seed_db.py

# ---------- 阶段 1：前端构建 ----------
FROM node:20-alpine AS frontend
WORKDIR /build
COPY frontend/package*.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

# ---------- 阶段 2：运行时 ----------
FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    APP_ENV=prod \
    APP_LOG_FORMAT=json

WORKDIR /app

# 先装依赖再拷代码，利用镜像层缓存：只改业务代码时不会重装依赖
COPY requirements.txt backend/requirements.txt ./
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch \
    && pip install -r backend/requirements.txt

# 业务代码与运行产物
COPY backend/ ./backend/
COPY src/ ./src/
COPY scripts/ ./scripts/
COPY results/ ./results/
COPY models/ ./models/
COPY tests/ ./tests/
COPY --from=frontend /build/dist ./frontend/dist

EXPOSE 8000

# 容器自检：不装 curl，直接用标准库发请求
HEALTHCHECK --interval=30s --timeout=3s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request,sys; \
sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=2).status==200 else 1)"

# 单 worker：异步批量任务的状态存在进程内存里（见 backend/app/jobs.py 的已知边界）
CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
