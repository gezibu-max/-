"""FastAPI entrypoint for homework grading."""
from __future__ import annotations

import asyncio
import logging
import re
import traceback
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

import cv2
import numpy as np

from config import get_settings
from services import grading, ocr_doubao
from services.annotation import annotate
from services.grading import GradeResult, grade_paper
from services.ocr_doubao import ocr_paper
from services.preprocess import preprocess
from services.report import build_report
from utils.image_utils import bytes_to_ndarray, ndarray_to_base64, ndarray_to_bytes

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
log = logging.getLogger("homework-grading")

_request_sem: Optional[asyncio.Semaphore] = None


def _get_request_sem() -> asyncio.Semaphore:
    global _request_sem
    if _request_sem is None:
        _request_sem = asyncio.Semaphore(get_settings().max_concurrent_requests)
    return _request_sem


@asynccontextmanager
async def lifespan(app: FastAPI):
    _get_request_sem()
    settings = get_settings()
    log.info(
        "startup complete max_concurrent_requests=%d ark_key_loaded=%s ark_endpoint=%s deepseek_key_loaded=%s mock_mode=%s",
        settings.max_concurrent_requests,
        bool(settings.ark_api_key),
        settings.ark_endpoint_id or "(none)",
        bool(settings.deepseek_api_key),
        settings.mock_mode,
    )
    yield
    await grading.aclose()
    await ocr_doubao.aclose()


app = FastAPI(title="中小学作业批改系统", version="2.0.0", lifespan=lifespan)

_STATIC_DIR = Path(__file__).resolve().parent / "static"
if _STATIC_DIR.is_dir():
    app.mount("/ui", StaticFiles(directory=str(_STATIC_DIR), html=True), name="ui")


@app.get("/")
async def root():
    return RedirectResponse(url="/ui/")


_RESULTS_DIR = Path(__file__).resolve().parent / "results"
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9_.-]+")


def _safe_stem(name: str) -> str:
    stem = Path(name or "").stem or "image"
    return _SAFE_NAME_RE.sub("_", stem)[:60] or "image"


def _save_outputs(stem: str, annotated, report_text: str) -> dict:
    _RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    base = f"{stem}_{ts}"
    image_path = _RESULTS_DIR / f"{base}_annotated.jpg"
    report_path = _RESULTS_DIR / f"{base}_report.txt"
    image_path.write_bytes(ndarray_to_bytes(annotated, ".jpg", quality=92))
    report_path.write_text(report_text, encoding="utf-8")
    return {"annotated_image_path": str(image_path), "report_path": str(report_path)}


def _merge_pages(images: List[np.ndarray], gap: int = 10) -> np.ndarray:
    """Stack multiple page images vertically, padding to the max width."""
    if len(images) == 1:
        return images[0]

    max_w = max(img.shape[1] for img in images)
    resized = []
    for img in images:
        h, w = img.shape[:2]
        if w != max_w:
            scale = max_w / w
            img = cv2.resize(img, (max_w, int(h * scale)), interpolation=cv2.INTER_AREA)
        resized.append(img)

    separator = np.full((gap, max_w, 3), 255, dtype=np.uint8)
    stacked: List[np.ndarray] = []
    for i, img in enumerate(resized):
        if i > 0:
            stacked.append(separator)
        stacked.append(img)
    return np.vstack(stacked)


@app.exception_handler(Exception)
async def all_exception_handler(request: Request, exc: Exception):
    tb = traceback.format_exc()
    log.error("unhandled exception: %s\n%s", exc, tb)
    return JSONResponse(
        status_code=500,
        content={"error": type(exc).__name__, "detail": str(exc), "traceback": tb.splitlines()[-15:]},
    )


@app.get("/health")
async def health():
    settings = get_settings()
    return {
        "status": "ok",
        "mock_mode": settings.mock_mode,
        "ocr_endpoint": settings.ark_endpoint_id,
        "grading_model": settings.deepseek_model,
    }


@app.post("/grade")
async def grade_endpoint(
    images: List[UploadFile] = File(..., description="一张或多张作业图（多页按顺序上传）"),
    subject: str = Form("通用"),
):
    if not images:
        raise HTTPException(status_code=400, detail="未上传任何图片")

    image_arrays = []
    first_name = ""
    for idx, image in enumerate(images):
        raw = await image.read()
        if not raw:
            raise HTTPException(status_code=400, detail=f"第 {idx + 1} 张图片为空")
        try:
            image_arrays.append(bytes_to_ndarray(raw))
        except ValueError as exc:
            raise HTTPException(
                status_code=400, detail=f"第 {idx + 1} 张图片解码失败: {exc}"
            ) from exc
        if idx == 0:
            first_name = image.filename or ""

    sem = _get_request_sem()
    async with sem:
        return await _process(image_arrays, subject, _safe_stem(first_name))


async def _process(images, subject: str, stem: str = "image"):
    preprocessed = [preprocess(img) for img in images]

    try:
        ocr_texts = await asyncio.gather(
            *(ocr_paper(img, subject) for img in preprocessed)
        )
        ocr_text = "\n\n".join(
            f"=== 第 {i + 1} 页 ===\n{t}" if len(ocr_texts) > 1 else t
            for i, t in enumerate(ocr_texts)
        )
    except Exception as exc:
        log.error("整页 OCR 失败: %s", exc)
        empty_report = build_report([], 0, 0, subject)
        merged = _merge_pages(preprocessed)
        saved = _save_outputs(stem, merged, empty_report)
        return JSONResponse(
            status_code=502,
            content={
                "total_score": 0,
                "full_score": 0,
                "details": [],
                "annotated_image": ndarray_to_base64(merged),
                "report": empty_report,
                **saved,
                "warning": f"OCR 失败: {exc}",
            },
        )

    try:
        results: List[GradeResult] = await grade_paper(ocr_text, subject)
    except Exception as exc:
        log.error("整卷批改失败: %s", exc)
        empty_report = build_report([], 0, 0, subject)
        merged = _merge_pages(preprocessed)
        saved = _save_outputs(stem, merged, empty_report)
        return JSONResponse(
            status_code=502,
            content={
                "total_score": 0,
                "full_score": 0,
                "details": [],
                "annotated_image": ndarray_to_base64(merged),
                "report": empty_report,
                "ocr_text": ocr_text,
                **saved,
                "warning": f"批改失败: {exc}",
            },
        )

    merged = _merge_pages(preprocessed)

    if not results:
        empty_report = build_report([], 0, 0, subject)
        saved = _save_outputs(stem, merged, empty_report)
        return JSONResponse(
            status_code=200,
            content={
                "total_score": 0,
                "full_score": 0,
                "details": [],
                "annotated_image": ndarray_to_base64(merged),
                "report": empty_report,
                "ocr_text": ocr_text,
                **saved,
                "warning": "未识别出可批改的题目，请确认图片清晰度或学科是否匹配。",
            },
        )

    total_score = sum(r.score for r in results)
    full_score = sum(r.full_score for r in results)
    details = [r.to_dict() for r in results]

    annotated = annotate(merged, results)
    report_text = build_report(details, total_score, full_score, subject)
    saved = _save_outputs(stem, annotated, report_text)
    log.info("已保存批注图: %s; 报告: %s", saved["annotated_image_path"], saved["report_path"])
    return {
        "total_score": total_score,
        "full_score": full_score,
        "details": details,
        "annotated_image": ndarray_to_base64(annotated),
        "report": report_text,
        "ocr_text": ocr_text,
        **saved,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, workers=1)
