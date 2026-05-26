"""Capture homework images from camera or file and send to the grading API."""
from __future__ import annotations

import argparse
import base64
import sys
import time
from pathlib import Path

import cv2
import httpx


def _save(frame, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"capture_{int(time.time() * 1000)}.jpg"
    cv2.imwrite(str(path), frame)
    print(f"已保存: {path}")
    return path


def capture_loop(source, out_dir: Path):
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"无法打开视频源: {source}", file=sys.stderr)
        sys.exit(1)
    print("SPACE 拍照，q 退出")
    while True:
        ok, frame = cap.read()
        if not ok:
            print("读取帧失败")
            break
        cv2.imshow("homework capture (SPACE=save, q=quit)", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord(" "):
            _save(frame, out_dir)
    cap.release()
    cv2.destroyAllWindows()


def post_grade(api: str, file: Path, subject: str) -> None:
    with file.open("rb") as f:
        files = {"image": (file.name, f, "image/jpeg")}
        data = {"subject": subject}
        with httpx.Client(timeout=120) as client:
            response = client.post(api, files=files, data=data)
    response.raise_for_status()
    body = response.json()
    print(f"总分: {body.get('total_score')} / {body.get('full_score')}")
    for detail in body.get("details", []):
        flag = "✔" if detail["is_correct"] else "✘"
        print(f"  题{detail['index']} {flag} {detail['score']}/10 - {detail['comments']}")
    if "annotated_image" in body:
        out = file.with_name(file.stem + "_annotated.jpg")
        out.write_bytes(base64.b64decode(body["annotated_image"]))
        print(f"批注图: {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, help="本机摄像头索引，例如 0")
    ap.add_argument("--url", type=str, help="手机/IP 摄像头视频地址，例如 http://x.x.x.x:8080/video")
    ap.add_argument("--file", type=str, help="跳过拍摄，直接对该文件批改")
    ap.add_argument("--out", type=str, default="captures", help="保存目录")
    ap.add_argument("--api", type=str, default="http://localhost:8000/grade")
    ap.add_argument("--subject", type=str, default="通用")
    args = ap.parse_args()

    out = Path(args.out)
    if args.file:
        post_grade(args.api, Path(args.file), args.subject)
        return
    if args.url:
        capture_loop(args.url, out)
    elif args.camera is not None:
        capture_loop(args.camera, out)
    else:
        ap.error("必须指定 --camera / --url / --file 之一")


if __name__ == "__main__":
    main()
