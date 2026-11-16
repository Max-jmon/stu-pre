"""轻量版本化迁移（SQLite）：建表 + 老库增量补列。

为什么不用 Alembic：本项目演示库是单文件 SQLite、只有一条运行路径，
引入 Alembic 会带来 env.py / 版本目录 / 依赖三处成本；这里用约 60 行实现
「版本表 + 按序执行 + 幂等」三件事，够用且可测试。
切换到 PostgreSQL 的生产环境应直接用 Alembic（见 README「已知局限」）。

约定：
- 每个迁移只做一件事，迁移函数自己保证幂等（先查再改）；
- 已执行版本记在 `_schema_migrations`，重复启动不会重跑；
- `ensure_schema()` 同时负责建新表（create_all）与补列，启动时调用一次即可。
"""
from __future__ import annotations

import logging
from datetime import datetime

from sqlalchemy import text
from sqlalchemy.engine import Engine

log = logging.getLogger("app.migrate")

_HISTORY_DDL = """
CREATE TABLE IF NOT EXISTS _schema_migrations (
    version     INTEGER PRIMARY KEY,
    description TEXT NOT NULL,
    applied_at  TEXT NOT NULL
)
"""


def _applied_versions(conn) -> set[int]:
    conn.execute(text(_HISTORY_DDL))
    return {row[0] for row in conn.execute(text("SELECT version FROM _schema_migrations"))}


def _columns(conn, table: str) -> set[str]:
    rows = conn.execute(text(f"PRAGMA table_info({table})")).fetchall()
    return {r[1] for r in rows}


def _tables(conn) -> set[str]:
    rows = conn.execute(text("SELECT name FROM sqlite_master WHERE type='table'")).fetchall()
    return {r[0] for r in rows}


def _m001_predictions_batch_id(conn) -> str:
    """predictions 增加 batch_id：把『一堆散落的预测记录』变成可追溯的批次。

    历史数据按写入秒回填同一批次（同一次批量写库通常落在同一秒），
    回填后批次列表才有意义，不至于全部堆在 NULL 里。
    """
    if "predictions" not in _tables(conn):
        return "表不存在，跳过（等待 create_all 建表）"
    if "batch_id" not in _columns(conn, "predictions"):
        conn.execute(text("ALTER TABLE predictions ADD COLUMN batch_id VARCHAR(32)"))
    conn.execute(text(
        "CREATE INDEX IF NOT EXISTS ix_predictions_batch_id ON predictions (batch_id)"))
    cur = conn.execute(text(
        "UPDATE predictions SET batch_id = 'B' || strftime('%Y%m%d%H%M%S', created_at) "
        "WHERE batch_id IS NULL AND created_at IS NOT NULL"))
    return f"补列 + 索引，回填历史 {cur.rowcount} 行"


def _m002_interventions(conn) -> str:
    """干预记录表由 create_all 建；这里只补索引，保证老库也有查询索引。"""
    if "interventions" not in _tables(conn):
        return "表不存在，跳过（等待 create_all 建表）"
    conn.execute(text(
        "CREATE INDEX IF NOT EXISTS ix_interventions_student_id ON interventions (student_id)"))
    conn.execute(text(
        "CREATE INDEX IF NOT EXISTS ix_interventions_created_at ON interventions (created_at)"))
    return "干预记录索引"


# (版本号, 描述, 执行函数)
MIGRATIONS = [
    (1, "predictions.batch_id", _m001_predictions_batch_id),
    (2, "interventions.indexes", _m002_interventions),
]


def ensure_schema(engine: Engine, metadata=None) -> list[str]:
    """建缺失的表 → 按序执行未应用的迁移。返回本次实际做了什么的说明列表。"""
    if metadata is not None:
        metadata.create_all(bind=engine)      # 只建缺失的表，不动已有表结构

    done: list[str] = []
    with engine.begin() as conn:
        applied = _applied_versions(conn)
        for version, desc, fn in MIGRATIONS:
            if version in applied:
                continue
            note = fn(conn)
            conn.execute(
                text("INSERT INTO _schema_migrations (version, description, applied_at) "
                     "VALUES (:v, :d, :t)"),
                {"v": version, "d": desc, "t": datetime.utcnow().isoformat(timespec="seconds")})
            done.append(f"[{version}] {desc}：{note}")
            log.info("迁移已应用 [%s] %s：%s", version, desc, note)
    return done
