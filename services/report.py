"""Plain-text grading report generator."""
from __future__ import annotations

from datetime import datetime
from typing import Iterable, List


def build_report(details: Iterable[dict], total_score: int, full_score: int, subject: str = "通用") -> str:
    detail_list: List[dict] = list(details)
    lines: List[str] = []
    lines.append("=" * 60)
    lines.append(f"作业批改报告  生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"学科: {subject}    题数: {len(detail_list)}    总分: {total_score} / {full_score}")
    lines.append("=" * 60)
    lines.append("")

    for item in detail_list:
        index = item.get("index", "?")
        is_correct = bool(item.get("is_correct", False))
        score = int(item.get("score", 0))
        item_full = int(item.get("full_score", 10))
        question = (item.get("question") or "").strip()
        student = (item.get("student_answer") or "").strip()
        correct = (item.get("correct_answer") or "").strip()
        comments = (item.get("comments") or "").strip()
        errors = item.get("errors") or []
        if isinstance(errors, str):
            errors = [errors]

        lines.append(f"第 {index} 题  {'✓ 正确' if is_correct else '✗ 错误'}  得分: {score}/{item_full}")
        lines.append("-" * 60)
        if question:
            lines.append("题目:")
            for sub in question.splitlines():
                lines.append(f"  {sub}")
        if student:
            lines.append(f"学生作答: {student}")
        if correct:
            lines.append(f"参考答案: {correct}")
        if errors:
            lines.append("错误点:")
            for err in errors:
                lines.append(f"  - {err}")
        if comments:
            lines.append(f"老师批语: {comments}")
        lines.append("")

    lines.append("=" * 60)
    lines.append(f"合计: {total_score} / {full_score}")
    return "\n".join(lines) + "\n"
