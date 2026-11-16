"""LLM 预警解读质量评测：分层抽样学生跑完整解读链路，统计 GLM 命中率 / 忠实度 / 时延。

用法：
    set LLM_API_KEY=你的智谱Key      # https://open.bigmodel.cn（glm-4-flash 免费）
    python scripts/eval_llm_interpret.py

无 Key 时也能运行（全程模板兜底，用于验证降级链路）。结果写入 results/llm_eval.md。
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app import llm_service as L          # noqa: E402
from backend.app import ml_service as M           # noqa: E402
from backend.app.db import SessionLocal           # noqa: E402
from backend.app.models import Student, WeeklyRecord  # noqa: E402

N_PER_BAND = 5  # 高 / 中 / 低 风险各抽几人


def pick_students(db):
    students = db.query(Student).all()
    probs = M.predict_many(db, students, "xgboost")
    ordered = sorted(zip(students, probs), key=lambda x: -x[1])
    high = [x for x in ordered if x[1] >= 0.7][:N_PER_BAND]
    mid = [x for x in ordered if 0.4 <= x[1] < 0.7][:N_PER_BAND]
    low = [x for x in ordered if x[1] < 0.4][:N_PER_BAND]
    return high + mid + low


def main():
    db = SessionLocal()
    rows = []
    try:
        for s, prob in pick_students(db):
            factors = M.explain_student(db, s, top_k=5)["factors"]
            weekly = (db.query(WeeklyRecord).filter(WeeklyRecord.student_id == s.id)
                        .order_by(WeeklyRecord.week).all())
            t0 = time.time()
            out = L.interpret_student(s, prob, M.risk_level(prob), factors, weekly)
            ms = round((time.time() - t0) * 1000)
            # 对最终输出再跑一次忠实度校验（GLM 输出在服务内已校验，这里独立复核）
            faithful = L.check_faithful(json.dumps(out, ensure_ascii=False),
                                        L._evidence_pack(s, prob, M.risk_level(prob),
                                                         factors, weekly))
            rows.append({"student": s.student_code, "prob": round(prob, 3),
                         "source": out["source"], "faithful": faithful, "ms": ms,
                         "summary": out["summary"]})
    finally:
        db.close()

    glm = [r for r in rows if r["source"] == "glm"]
    report = [
        "# LLM 预警解读评测",
        "",
        f"- 模型：`{L.LLM_MODEL}`（{L.LLM_BASE_URL}）",
        f"- 样本：{len(rows)} 人（高/中/低风险各 {N_PER_BAND}）",
        f"- GLM 成功率：{len(glm)}/{len(rows)}（其余自动降级为规则模板）",
        f"- 数字忠实率：{sum(r['faithful'] for r in rows)}/{len(rows)}"
        f"（生成文本中的数字均可在输入证据中找到）",
        f"- GLM 平均时延：{round(sum(r['ms'] for r in glm) / len(glm))} ms" if glm else "- 无 GLM 样本",
        "",
        "| 学生 | 风险概率 | 来源 | 数字忠实 | 时延(ms) | 摘要 |",
        "|---|---|---|---|---|---|",
    ]
    report += [f"| {r['student']} | {r['prob']} | {r['source']} | "
               f"{'✓' if r['faithful'] else '✗'} | {r['ms']} | {r['summary'][:40]}… |"
               for r in rows]
    text = "\n".join(report) + "\n"
    out_path = ROOT / "results" / "llm_eval.md"
    out_path.write_text(text, encoding="utf-8")
    print(text)
    print(f"已写入 {out_path}")


if __name__ == "__main__":
    main()
