"""请求上下文中间件：生成/透传 request_id，记录耗时与状态码。

客户端可自带 `X-Request-ID`（便于前后端联调对日志），没有则服务端生成；
响应头一定回写 `X-Request-ID`，前端报错时把它粘给后端就能直接定位这条请求的日志。
"""
from __future__ import annotations

import logging
import time
import uuid

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request

from .logging_conf import reset_request_id, set_request_id

log = logging.getLogger("app.request")


class RequestContextMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        rid = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        token = set_request_id(rid)
        start = time.perf_counter()
        path = request.url.path
        try:
            response = await call_next(request)
        except Exception:
            cost = (time.perf_counter() - start) * 1000
            log.exception("%s %s -> 未捕获异常（%.1fms）", request.method, path, cost)
            raise
        else:
            cost = (time.perf_counter() - start) * 1000
            response.headers["X-Request-ID"] = rid
            # 静态资源不刷屏，只记 API
            if path.startswith("/api"):
                log.info("%s %s -> %s（%.1fms）", request.method, path,
                         response.status_code, cost)
            return response
        finally:
            reset_request_id(token)
