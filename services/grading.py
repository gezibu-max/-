"""DeepSeek grading service: segment + grade an entire paper in one shot."""
from __future__ import annotations

import asyncio
import json
import logging
import re
from dataclasses import dataclass, field
from typing import List, Optional

import httpx
from tenacity import AsyncRetrying, retry_if_exception_type, stop_after_attempt, wait_exponential

from config import get_settings

log = logging.getLogger(__name__)

_client: Optional[httpx.AsyncClient] = None
_client_lock = asyncio.Lock()
_llm_sem: Optional[asyncio.Semaphore] = None
_JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)


def _build_system_prompt(subject: str) -> str:
    return f"""
你是一名专业的中小学{subject}老师，正在批改学生的整张作业。
输入是 OCR 识别出来的整页文字，可能混有多道题、可能含 OCR 错别字。
你需要先把题目切开，再逐题批改。每题给一个合理的满分（选择/填空 5 分；计算/解答 10 分；作图/简答 8 分；按学科常识自行判断），并按 0 ~ full_score 的整数打分。

只能输出严格合法的 JSON，不要输出 JSON 以外的任何字符。结构必须是：
{{
  "questions": [
    {{
      "index": 1,
      "question": "题干原文",
      "student_answer": "OCR 中提取的学生作答",
      "correct_answer": "参考答案或关键步骤",
      "is_correct": true,
      "score": 0,
      "full_score": 10,
      "errors": ["错误点1", "错误点2"],
      "comments": "一两句中文点评"
    }}
  ]
}}

要求：
1. index 从 1 开始，按出现顺序排列。
2. 如果 OCR 完全没题目可切，questions 留空数组。
3. errors 在答案正确时给空数组。
4. score 必须是 0 到 full_score 之间的整数。
""".strip()


def _build_user_prompt(full_text: str, subject: str) -> str:
    return f"以下是 OCR 识别出来的整张作业（学科：{subject}），请按要求切题并逐题批改：\n\n{full_text}"


@dataclass
class GradeResult:
    index: int = 0
    question: str = ""
    student_answer: str = ""
    correct_answer: str = ""
    is_correct: bool = False
    score: int = 0
    full_score: int = 10
    errors: List[str] = field(default_factory=list)
    comments: str = ""
    raw: str = ""

    def to_dict(self) -> dict:
        return {
            "index": self.index,
            "question": self.question,
            "student_answer": self.student_answer,
            "correct_answer": self.correct_answer,
            "is_correct": self.is_correct,
            "score": self.score,
            "full_score": self.full_score,
            "errors": self.errors,
            "comments": self.comments,
        }


async def _get_client() -> httpx.AsyncClient:
    global _client
    if _client is not None:
        return _client

    async with _client_lock:
        if _client is None:
            settings = get_settings()
            if not settings.deepseek_api_key and not settings.mock_mode:
                raise RuntimeError("DEEPSEEK_API_KEY 未配置，请在 .env 中填写批改模型的 API Key。")

            limits = httpx.Limits(
                max_connections=max(64, settings.max_concurrent_llm * 2),
                max_keepalive_connections=max(32, settings.max_concurrent_llm),
            )
            _client = httpx.AsyncClient(
                base_url=settings.deepseek_base_url.rstrip("/") + "/",
                headers={"Authorization": f"Bearer {settings.deepseek_api_key}"},
                timeout=settings.http_timeout,
                limits=limits,
            )
    return _client


def _get_sem() -> asyncio.Semaphore:
    global _llm_sem
    if _llm_sem is None:
        _llm_sem = asyncio.Semaphore(get_settings().max_concurrent_llm)
    return _llm_sem


async def aclose() -> None:
    global _client
    if _client is not None:
        await _client.aclose()
        _client = None


def _parse_json(text: str) -> dict:
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    match = _JSON_OBJECT_RE.search(text)
    if not match:
        raise ValueError(f"模型未返回 JSON: {text[:200]}")
    return json.loads(match.group(0))


def _to_result(data: dict, raw: str) -> GradeResult:
    errors = data.get("errors") or []
    if isinstance(errors, str):
        errors = [errors]

    try:
        full_score = max(1, int(data.get("full_score", 10)))
    except (ValueError, TypeError):
        full_score = 10

    try:
        score = max(0, min(full_score, int(data.get("score", 0))))
    except (ValueError, TypeError):
        score = 0

    try:
        index = int(data.get("index", 0))
    except (ValueError, TypeError):
        index = 0

    return GradeResult(
        index=index,
        question=str(data.get("question", "")),
        student_answer=str(data.get("student_answer", "")),
        correct_answer=str(data.get("correct_answer", "")),
        is_correct=bool(data.get("is_correct", False)),
        score=score,
        full_score=full_score,
        errors=[str(item) for item in errors],
        comments=str(data.get("comments", "")),
        raw=raw,
    )


async def grade_paper(full_text: str, subject: str = "通用") -> List[GradeResult]:
    """Segment the OCR text into questions and grade each one in a single call."""

    if not full_text.strip():
        return []

    if get_settings().mock_mode:
        return _mock_grade(full_text)

    settings = get_settings()
    payload = {
        "model": settings.deepseek_model,
        "messages": [
            {"role": "system", "content": _build_system_prompt(subject)},
            {"role": "user", "content": _build_user_prompt(full_text, subject)},
        ],
        "temperature": 0.2,
        "response_format": {"type": "json_object"},
        "max_tokens": 12000,
    }

    client = await _get_client()
    sem = _get_sem()
    async with sem:
        async for attempt in AsyncRetrying(
            stop=stop_after_attempt(3),
            wait=wait_exponential(multiplier=0.5, min=0.5, max=4),
            retry=retry_if_exception_type((httpx.HTTPError, ValueError)),
            reraise=True,
        ):
            with attempt:
                response = await client.post("v1/chat/completions", json=payload)
                if response.status_code >= 500:
                    raise httpx.HTTPStatusError(
                        "server error", request=response.request, response=response
                    )
                response.raise_for_status()
                body = response.json()
                content = body["choices"][0]["message"]["content"]
                data = _parse_json(content)
                items = data.get("questions") or []
                results: List[GradeResult] = []
                for i, item in enumerate(items, start=1):
                    if not isinstance(item, dict):
                        continue
                    result = _to_result(item, content)
                    if result.index <= 0:
                        result.index = i
                    results.append(result)
                return results

    return []


def _mock_grade(full_text: str) -> List[GradeResult]:
    blocks = [b.strip() for b in re.split(r"\n\s*\n", full_text) if b.strip()]
    out: List[GradeResult] = []
    for i, block in enumerate(blocks, start=1):
        lower = block.lower()
        if "0.54kg" in block and "5.4n" in lower:
            out.append(
                GradeResult(
                    index=i,
                    question=block.split("\n", 1)[0],
                    student_answer="不能，因为 G=5.4N>5N",
                    correct_answer="不能。G=mg=0.54×10=5.4N>5N，超出量程。",
                    is_correct=True,
                    score=10,
                    full_score=10,
                    errors=[],
                    comments="思路清楚，结论正确。",
                    raw="mock",
                )
            )
        elif "石块" in block:
            out.append(
                GradeResult(
                    index=i,
                    question=block.split("\n", 1)[0],
                    student_answer="28N",
                    correct_answer="m=ρV=2.8kg，G=mg=28N",
                    is_correct=True,
                    score=10,
                    full_score=10,
                    errors=[],
                    comments="解题完整，答案正确。",
                    raw="mock",
                )
            )
        elif "液体" in block or "容器" in block:
            out.append(
                GradeResult(
                    index=i,
                    question=block.split("\n", 1)[0],
                    student_answer="800kg/m³",
                    correct_answer="ρ=(G/g - m容)/V=800kg/m³",
                    is_correct=True,
                    score=10,
                    full_score=10,
                    errors=[],
                    comments="步骤完整，单位正确。",
                    raw="mock",
                )
            )
        elif "however" in lower:
            out.append(
                GradeResult(
                    index=i,
                    question="用 however 造句。",
                    student_answer="I am tired, however I will finish it.",
                    correct_answer="however 表示转折，常配合逗号或分号使用。",
                    is_correct=True,
                    score=7,
                    full_score=8,
                    errors=[],
                    comments="句子基本自然，however 后再加一个逗号会更规范。",
                    raw="mock",
                )
            )
        else:
            out.append(
                GradeResult(
                    index=i,
                    question=block.split("\n", 1)[0],
                    student_answer=block[:30],
                    correct_answer="参考答案略",
                    is_correct=True,
                    score=8,
                    full_score=10,
                    errors=[],
                    comments="作答基本完整，可以继续保持。",
                    raw="mock",
                )
            )
    return out
