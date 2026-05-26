"""Shared image conversion helpers."""
from __future__ import annotations

import base64
from typing import Tuple

import cv2
import numpy as np
from PIL import Image


def bytes_to_ndarray(data: bytes) -> np.ndarray:
    array = np.frombuffer(data, np.uint8)
    image = cv2.imdecode(array, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("无法解码图像，请确认上传文件是合法的 jpg/png/bmp。")
    return image


def ndarray_to_bytes(image: np.ndarray, ext: str = ".jpg", quality: int = 92) -> bytes:
    if ext.lower() in (".jpg", ".jpeg"):
        ok, buf = cv2.imencode(ext, image, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    else:
        ok, buf = cv2.imencode(ext, image)
    if not ok:
        raise RuntimeError("cv2.imencode 失败")
    return buf.tobytes()


def ndarray_to_base64(image: np.ndarray, ext: str = ".jpg") -> str:
    return base64.b64encode(ndarray_to_bytes(image, ext)).decode("ascii")


def base64_to_ndarray(b64: str) -> np.ndarray:
    return bytes_to_ndarray(base64.b64decode(b64))


def crop_bbox(image: np.ndarray, bbox: Tuple[int, int, int, int], pad: int = 4) -> np.ndarray:
    h_img, w_img = image.shape[:2]
    x, y, w, h = bbox
    x1 = max(0, int(x) - pad)
    y1 = max(0, int(y) - pad)
    x2 = min(w_img, int(x + w) + pad)
    y2 = min(h_img, int(y + h) + pad)
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"非法 bbox: {bbox}")
    return image[y1:y2, x1:x2].copy()


def cv2_to_pil(image: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))


def pil_to_cv2(image: Image.Image) -> np.ndarray:
    return cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2BGR)
