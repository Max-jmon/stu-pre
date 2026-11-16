"""LLM 预警解读：调用智谱 GLM（OpenAI 兼容接口），把模型结果翻译成教师可执行的建议。

可靠性设计：
- 结构化输出：``response_format={"type": "json_object"}``，解析失败即降级；
- 防幻觉：生成文本中的数字必须能在输入证据包中找到，否则带更强约束重试一次，
  仍失败则降级为规则模板；
- 兜底：未配置 Key / 网络异常 / 校验不过 → 规则模板，接口永远可用。

配置（环境变量）：
- ``LLM_API_KEY``：智谱开放平台 Key（https://open.bigmodel.cn），为空则全程模板模式
- ``LLM_BASE_URL``：默认 ``https://open.bigmodel.cn/api/paas/v4``（OpenAI 兼容，可换厂商）
- ``LLM_MODEL``：默认 ``glm-4-flash``（免费）
- ``LLM_TIMEOUT``：默认 30 秒
"""
from __future__ import annotations

import json
import re

from .config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL, LLM_TIMEOUT

SYSTEM_PROMPT = (
    "你是高校学业预警系统的解读助手。根据给定的学生预警证据（JSON），"
    "为任课教师生成简明、可执行的解读。严格要求："
    "1) 只可使用证据中出现的事实与数字，不得编造、不得外推；"
    "2) 用中文、教师口吻，不使用术语缩写；"
    "3) 输出 JSON：{\"summary\": 80字内总评, "
    "\"risk_drivers\": 最多3条主要风险因素, \"suggestions\": 最多3条可执行干预建议}。"
)

_NUM = re.compile(r"\d+(?:\.\d+)?")


def _evidence_pack(student, prob: float, level: str, factors: list, weekly: list) -> dict:
    """把模型输出整理成「证据包」：Prompt 只给这些，忠实度校验也只认这些。"""
    last = weekly[-1] if weekly else None
    due = round((last.n_due_cum if last else 0) or 0)
    submitted = round((last.n_submitted_cum if last else 0) or 0)
    return {
        "student": student.student_code,
        "course": student.code_module,
        "risk_prob": round(prob, 4),
        "risk_pct": round(prob * 100, 1),
        "risk_level": level,
        "total_clicks": round(sum(r.clicks_total or 0 for r in weekly)),
        "active_weeks": sum(1 for r in weekly if (r.clicks_total or 0) > 0),
        "assignments_due": due,
        "submitted": submitted,
        "missing": round((last.n_missing_cum if last else 0) or 0),
        "submit_rate_pct": round(100 * submitted / due, 1) if due else None,
        "avg_score": round((last.avg_score_cum if last else 0) or 0, 1),
        "top_factors": [
            {"label": f["label"], "contribution": round(f["contribution"], 3)}
            for f in factors[:5]
        ],
    }


def _allowed_numbers(ev: dict) -> list[float]:
    nums = [float(v) for v in ev.values() if isinstance(v, (int, float))]
    for f in ev.get("top_factors", []):
        c = f["contribution"]
        nums += [round(c, 3), round(c, 2), round(c, 1)]
    return nums


def check_faithful(text: str, ev: dict) -> bool:
    """生成文本中的数字必须能在证据中找到（容差 0.05）；≤30 的整数视为周次/条数豁免。"""
    allowed = _allowed_numbers(ev)
    for k in ("student", "course"):  # 学号/课程名是标识符，不参与数字校验
        v = ev.get(k)
        if v:
            text = text.replace(str(v), "")
    for tok in _NUM.findall(text):
        x = float(tok)
        if x == int(x) and 0 <= x <= 30:
            continue
        if any(abs(x - a) <= 0.05 for a in allowed):
            continue
        return False
    return True


def _call_glm(messages: list[dict]) -> str:
    import httpx  # 延迟导入：无 Key 的模板模式不依赖 httpx
    r = httpx.post(
        f"{LLM_BASE_URL.rstrip('/')}/chat/completions",
        headers={"Authorization": f"Bearer {LLM_API_KEY}"},
        json={"model": LLM_MODEL, "messages": messages, "temperature": 0.3,
              "response_format": {"type": "json_object"}},
        timeout=LLM_TIMEOUT,
    )
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


def _parse(text: str) -> dict | None:
    try:
        d = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        m = re.search(r"\{.*\}", text, re.S)  # 模型偶尔包一层废话，兜底抽取
        if not m:
            return None
        try:
            d = json.loads(m.group(0))
        except json.JSONDecodeError:
            return None
    if not isinstance(d, dict) or not isinstance(d.get("summary"), str):
        return None
    out = {
        "summary": d["summary"].strip(),
        "risk_drivers": [str(x).strip() for x in d.get("risk_drivers") or [] if str(x).strip()][:3],
        "suggestions": [str(x).strip() for x in d.get("suggestions") or [] if str(x).strip()][:3],
    }
    return out if out["summary"] else None


def _template(ev: dict) -> dict:
    """规则模板兜底：与 LLM 输出同构，前端无感。"""
    suggestions = []
    if ev["missing"]:
        suggestions.append(f"优先跟进作业缺交（已缺交 {ev['missing']} 次），与学生约定补交计划")
    if ev["active_weeks"] < 15:
        suggestions.append("平台活跃周数偏低，建议面谈了解学习障碍或外部原因")
    suggestions.append("加入重点关注名单，两周后复评风险趋势")
    return {
        "summary": (f"该生学业困难风险为 {ev['risk_pct']}%（{ev['risk_level']}风险）。"
                    f"共 {ev['active_weeks']} 周有学习行为，累计点击 {ev['total_clicks']} 次；"
                    f"作业应交 {ev['assignments_due']} 次、缺交 {ev['missing']} 次，"
                    f"当前平均分 {ev['avg_score']}。"),
        "risk_drivers": [f["label"] for f in ev["top_factors"][:3]],
        "suggestions": suggestions[:3],
    }


def interpret_student(student, prob: float, level: str, factors: list, weekly: list) -> dict:
    """生成「预警解读 + 干预建议」。返回同构 dict，``source`` 标记 glm / template。"""
    ev = _evidence_pack(student, prob, level, factors, weekly)
    if not LLM_API_KEY:
        return {**_template(ev), "source": "template", "reason": "未配置 LLM_API_KEY"}

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "预警证据 JSON：\n" + json.dumps(ev, ensure_ascii=False)},
    ]
    for _ in range(2):  # 首次 + 一次带更强约束的重试
        try:
            text = _call_glm(messages)
        except Exception:
            break  # 网络/鉴权/限流等一律降级，不重试
        out = _parse(text)
        if out and check_faithful(text, ev):
            return {**out, "source": "glm", "model": LLM_MODEL}
        messages.append({"role": "assistant", "content": text})
        messages.append({"role": "user", "content":
                         "上一条输出包含证据之外的数字或格式不符。只使用证据 JSON 中的数字，重新输出 JSON。"})
    return {**_template(ev), "source": "template", "reason": "LLM 调用或校验失败，已降级"}
