"""OCR service: full-page transcription via Volcengine Ark (Doubao vision)."""
from __future__ import annotations

import asyncio
import base64
import logging
from typing import List, Optional

import numpy as np
from tenacity import AsyncRetrying, retry_if_exception_type, stop_after_attempt, wait_exponential
from volcenginesdkarkruntime import AsyncArk

from config import get_settings
from utils.image_utils import ndarray_to_bytes

log = logging.getLogger(__name__)

_OCR_SYSTEM_PROMPT = (
    "你是一个严谨的作业 OCR 助手。"
    "请只输出图片中所有题目和学生作答的原始文字，"
    "保留原始换行和题号，不要解释、补全、推测或翻译。"
    "数学/物理表达式按线性文本输出（例如 G=mg=0.54kg×10N/kg=5.4N）。"
    "不同题目之间用空行隔开，方便后续切题。"
)

_USER_PROMPT = "请把这张作业图片中所有题目和学生的作答原文逐字识别出来。"

_client: Optional[AsyncArk] = None
_client_lock = asyncio.Lock()
_ocr_sem: Optional[asyncio.Semaphore] = None


async def _get_client() -> AsyncArk:
    global _client
    if _client is not None:
        return _client

    async with _client_lock:
        if _client is None:
            settings = get_settings()
            if not settings.ark_api_key and not settings.mock_mode:
                raise RuntimeError("ARK_API_KEY 未配置，请在 .env 中填写火山方舟 API Key。")
            if not settings.ark_endpoint_id and not settings.mock_mode:
                raise RuntimeError("ARK_ENDPOINT_ID 未配置，请在 .env 中填写方舟推理接入点 ID。")

            _client = AsyncArk(
                api_key=settings.ark_api_key,
                base_url=settings.ark_base_url,
                timeout=settings.http_timeout,
            )
    return _client


def _get_sem() -> asyncio.Semaphore:
    global _ocr_sem
    if _ocr_sem is None:
        _ocr_sem = asyncio.Semaphore(get_settings().max_concurrent_ocr)
    return _ocr_sem


async def aclose() -> None:
    global _client
    if _client is not None:
        await _client.close()
        _client = None


async def ocr_paper(image: np.ndarray, subject: str = "通用") -> str:
    """Send the whole paper image to Doubao and return the raw transcription."""

    if get_settings().mock_mode:
        return _mock_ocr(image, subject)

    payload = ndarray_to_bytes(image, ".jpg", quality=92)
    image_b64 = base64.b64encode(payload).decode("ascii")
    settings = get_settings()

    client = await _get_client()
    sem = _get_sem()
    async with sem:
        async for attempt in AsyncRetrying(
            stop=stop_after_attempt(3),
            wait=wait_exponential(multiplier=0.5, min=0.5, max=4),
            retry=retry_if_exception_type((Exception,)),
            reraise=True,
        ):
            with attempt:
                response = await client.chat.completions.create(
                    model=settings.ark_endpoint_id,
                    messages=[
                        {"role": "system", "content": _OCR_SYSTEM_PROMPT},
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": _USER_PROMPT},
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": f"data:image/jpeg;base64,{image_b64}"
                                    },
                                },
                            ],
                        },
                    ],
                    temperature=0.1,
                    max_tokens=8000,
                )
                text = (response.choices[0].message.content or "").strip()
                if not text:
                    raise ValueError("豆包视觉模型返回空文本。")
                return text

    raise RuntimeError("OCR 调用异常结束。")


_MOCK_TEXT_PHYSICS = """1. 有一块实心铝块，用托盘天平称得其质量为0.54kg。能否用测量范围是5N的弹簧测力计测量其铝块重力大小。
解：不能。理由如下：
G=mg=0.54kg×10N/kg=5.4N
∵5.4N>5N
∴无法用测量范围为5N的弹簧测力计测量铝块重力。

2. 某石块体积为1×10⁻³m³，密度为2.8×10³kg/m³。则此石块受到的重力是多少？
解：m石=ρV=1×10⁻³m³×2.8×10³kg/m³=2.8kg
G石=m石g=2.8kg×10N/kg=28N
综上所述：石块受到的重力为28N

3. 质量为1kg的容器，内盛10dm³液体，现将该容器挂在弹簧测力计下测其重力为90N，求该液体的密度是多少？
解：m=G/g=90N/10N/kg=9kg
m液=m-m容=9kg-1kg=8kg
ρ液=m液/V液=8kg/(10×10⁻³m³)=800kg/m³
综上所述：该液体密度为 800kg/m³
"""

_MOCK_TEXT_MATH = """1. 计算：(2x+3)(x-1) 的展开结果。
解：(2x+3)(x-1) = 2x² - 2x + 3x - 3 = 2x² + x - 3

2. 已知函数 f(x)=x²-4x+5，求 f(x) 的最小值。
解：f(x) = (x-2)² + 1
当 x=2 时，f(x) 取最小值 1。

3. 解方程：2x + 5 = 13
解：2x = 13 - 5 = 8
x = 4

4. 在直角三角形中，两条直角边长分别为 3 和 4，求斜边长。
解：c = √(3² + 4²) = √25 = 5
"""

_MOCK_TEXT_ENGLISH = """1. 用 however 造句。
学生答：I am tired, however I will finish it.

2. Translate: 他每天早上六点起床。
学生答：He get up at six o'clock every morning.

3. 用所给词的正确形式填空：She ____ (go) to school by bus every day.
学生答：goes

4. 改错：I have went to Beijing last year.
学生答：I have went → I went
"""

_MOCK_TEXT_CHINESE = """1. 默写：千门万户曈曈日，______。
学生答：总把新桃换旧符。

2. 解释加点字"不亦说乎"中"说"的含义。
学生答：通"悦"，高兴。

3. 用"波澜壮阔"造句。
学生答：长江波澜壮阔，奔流不息。

4. 概括《背影》一文的中心思想。
学生答：本文通过描写父亲为儿子买橘子时的背影，表现了父子之间深沉的爱。
"""

_MOCK_TEXTS = {
    "物理": _MOCK_TEXT_PHYSICS,
    "数学": _MOCK_TEXT_MATH,
    "英语": _MOCK_TEXT_ENGLISH,
    "语文": _MOCK_TEXT_CHINESE,
}


def _mock_ocr(image: np.ndarray, subject: str = "通用") -> str:
    return _MOCK_TEXTS.get(subject, _MOCK_TEXT_PHYSICS)
