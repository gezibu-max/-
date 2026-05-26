"""Compose original page + per-question grading details into one image."""
from __future__ import annotations

import logging
import os
from typing import List

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from services.grading import GradeResult
from utils.image_utils import cv2_to_pil, pil_to_cv2

log = logging.getLogger(__name__)

_FONT_CANDIDATES = [
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/simhei.ttf",
    "C:/Windows/Fonts/simsun.ttc",
    "/System/Library/Fonts/PingFang.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
]


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in _FONT_CANDIDATES:
        if not os.path.exists(path):
            continue
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue

    log.warning("未找到中文字体，回退到默认字体，中文可能显示为方块。")
    return ImageFont.load_default()


def _text_width(font: ImageFont.ImageFont, text: str) -> float:
    if hasattr(font, "getlength"):
        return font.getlength(text)
    return font.getsize(text)[0]  # type: ignore[attr-defined]


def _wrap_text(text: str, font: ImageFont.ImageFont, max_width: int) -> List[str]:
    if not text:
        return []
    lines: List[str] = []
    for paragraph in text.split("\n"):
        if not paragraph:
            lines.append("")
            continue
        current = ""
        for ch in paragraph:
            candidate = current + ch
            if _text_width(font, candidate) <= max_width:
                current = candidate
            else:
                if current:
                    lines.append(current)
                current = ch
        if current:
            lines.append(current)
    return lines


def _build_detail_lines(result: GradeResult) -> List[str]:
    flag = "✓ 正确" if result.is_correct else "✗ 错误"
    head = f"第 {result.index} 题  {result.score}/{result.full_score}  {flag}"
    lines = [head]
    if result.question:
        lines.append(f"题目: {result.question}")
    if result.student_answer:
        lines.append(f"学生作答: {result.student_answer}")
    if result.correct_answer:
        lines.append(f"正解: {result.correct_answer}")
    if not result.is_correct and result.errors:
        lines.append("错误: " + "; ".join(result.errors))
    if result.comments:
        lines.append(f"批语: {result.comments}")
    return lines


def annotate(image: np.ndarray, results: List[GradeResult]) -> np.ndarray:
    pil_image = cv2_to_pil(image).convert("RGB")
    width, height = pil_image.size

    header_font = _load_font(28)
    detail_font = _load_font(22)

    line_h = 28
    pad_x = 20
    pad_y = 16
    max_text_width = width - pad_x * 2

    total_score = sum(r.score for r in results)
    full_score = sum(r.full_score for r in results)

    detail_blocks: List[tuple[GradeResult, List[str]]] = []
    detail_total_lines = 0
    for result in results:
        wrapped: List[str] = []
        for line in _build_detail_lines(result):
            wrapped.extend(_wrap_text(line, detail_font, max_text_width) or [""])
        wrapped.append("")
        detail_blocks.append((result, wrapped))
        detail_total_lines += len(wrapped)

    header_h = 64
    detail_h = pad_y * 2 + detail_total_lines * line_h if detail_total_lines else 0

    canvas = Image.new("RGB", (width, height + header_h + detail_h), (250, 250, 250))
    canvas.paste(pil_image, (0, header_h))
    draw = ImageDraw.Draw(canvas)

    summary = f"总分: {total_score} / {full_score}    共 {len(results)} 题"
    draw.text((20, 18), summary, fill=(20, 20, 20), font=header_font)

    if detail_h:
        y_cursor = header_h + height + pad_y
        for result, wrapped in detail_blocks:
            color = (34, 139, 34) if result.is_correct else (220, 20, 60)
            for i, line in enumerate(wrapped):
                fill = color if i == 0 else (40, 40, 40)
                draw.text((pad_x, y_cursor), line, fill=fill, font=detail_font)
                y_cursor += line_h

    return pil_to_cv2(canvas)
