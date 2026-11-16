"""结构化日志：每个请求带 request_id，可切 JSON 行格式。

- 文本格式（默认，便于本地演示）：`2026-11-16 10:00:00 INFO [req=ab12cd34] ...`
- JSON 格式（APP_LOG_FORMAT=json，便于 Loki / ELK 采集）：
  `{"ts": "...", "level": "INFO", "logger": "...", "request_id": "ab12cd34", "msg": "..."}`

request_id 通过 contextvars 传递，业务代码无需层层传参即可在日志里带上它。
"""
from __future__ import annotations

import json
import logging
import sys
from contextvars import ContextVar

from .config import LOG_FORMAT, LOG_LEVEL

_request_id: ContextVar[str] = ContextVar("request_id", default="-")


def set_request_id(rid: str):
    return _request_id.set(rid)


def reset_request_id(token) -> None:
    try:
        _request_id.reset(token)
    except ValueError:          # 跨线程/异步上下文复位时可能抛错，忽略即可
        pass


def current_request_id() -> str:
    return _request_id.get()


class RequestIdFilter(logging.Filter):
    """把当前上下文的 request_id 注入每条日志记录。"""

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = _request_id.get()
        return True


class TextFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        base = super().format(record)
        return f"{base} [req={getattr(record, 'request_id', '-')}]"


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname,
            "logger": record.name,
            "request_id": getattr(record, "request_id", "-"),
            "msg": record.getMessage(),
        }
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def setup_logging(level: str | None = None, fmt: str | None = None) -> None:
    """初始化根 logger（幂等，重复调用不会叠加 handler）。"""
    # Windows 控制台默认 GBK，中文日志重定向到文件会花屏；统一按 utf-8 输出
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:                     # 非 tty / 已被包装时忽略
        pass
    handler = logging.StreamHandler(sys.stdout)
    handler.addFilter(RequestIdFilter())
    if (fmt or LOG_FORMAT) == "json":
        handler.setFormatter(JsonFormatter())
    else:
        handler.setFormatter(TextFormatter(
            "%(asctime)s %(levelname)-7s %(name)s | %(message)s", "%Y-%m-%d %H:%M:%S"))

    root = logging.getLogger()
    for h in list(root.handlers):
        if getattr(h, "_app_handler", False):
            root.removeHandler(h)
    handler._app_handler = True  # type: ignore[attr-defined]
    root.addHandler(handler)
    root.setLevel((level or LOG_LEVEL).upper())

    # uvicorn 的 access log 与我们的请求日志重复，关掉避免一行请求打两遍
    logging.getLogger("uvicorn.access").disabled = True
