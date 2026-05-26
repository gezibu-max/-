"""Local batch test and simple load test."""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import statistics
import sys
import time
from pathlib import Path
from typing import List

import httpx

SAMPLE_DIR = Path(__file__).parent / "samples"
RESULT_DIR = Path(__file__).parent / "results"


async def grade_once(client: httpx.AsyncClient, api: str, file: Path, subject: str) -> dict:
    t0 = time.perf_counter()
    files = {"image": (file.name, file.read_bytes(), "image/jpeg")}
    data = {"subject": subject}
    try:
        response = await client.post(api, files=files, data=data, timeout=180)
        response.raise_for_status()
        body = response.json()
        ok = True
        err = ""
    except Exception as exc:
        body, ok, err = {}, False, str(exc)
    return {
        "file": file.name,
        "ok": ok,
        "elapsed": time.perf_counter() - t0,
        "total_score": body.get("total_score") if ok else None,
        "full_score": body.get("full_score") if ok else None,
        "n_questions": len(body.get("details", [])) if ok else 0,
        "error": err,
        "_body": body,
    }


async def run(args):
    samples = sorted([p for p in SAMPLE_DIR.glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp")])
    if not samples:
        print(f"目录 {SAMPLE_DIR} 内没有图像样本，请放入若干作业图片", file=sys.stderr)
        sys.exit(1)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    tasks: List = []
    sem = asyncio.Semaphore(args.concurrency)

    async with httpx.AsyncClient() as client:
        async def one(file: Path):
            async with sem:
                return await grade_once(client, args.api, file, args.subject)

        for f in samples:
            for _ in range(args.repeat):
                tasks.append(asyncio.create_task(one(f)))

        t0 = time.perf_counter()
        results = await asyncio.gather(*tasks)
        wall = time.perf_counter() - t0

    ok_results = [r for r in results if r["ok"]]
    fail = len(results) - len(ok_results)
    elapsed = [r["elapsed"] for r in ok_results]

    saved = set()
    for r in ok_results:
        if r["file"] in saved:
            continue
        body = r["_body"]
        stem = Path(r["file"]).stem
        if body.get("annotated_image"):
            (RESULT_DIR / f"{stem}_annotated.jpg").write_bytes(base64.b64decode(body["annotated_image"]))
        if body.get("report"):
            (RESULT_DIR / f"{stem}_report.txt").write_text(body["report"], encoding="utf-8")
        saved.add(r["file"])

    print("=" * 60)
    print(f"样本数: {len(samples)}    每样本重复: {args.repeat}    总请求: {len(results)}")
    print(f"并发度: {args.concurrency}    成功: {len(ok_results)}    失败: {fail}")
    print(f"墙钟耗时: {wall:.2f}s    吞吐: {len(ok_results) / wall:.2f} req/s")
    if elapsed:
        print(
            f"单请求耗时: avg={statistics.mean(elapsed):.2f}s  "
            f"p50={statistics.median(elapsed):.2f}s  "
            f"p95={sorted(elapsed)[int(0.95 * len(elapsed)) - 1]:.2f}s  "
            f"max={max(elapsed):.2f}s"
        )
    print("-" * 60)
    for r in results[: min(20, len(results))]:
        if r["ok"]:
            print(
                f"  {r['file']}  题数={r['n_questions']:>2}  "
                f"分数={r['total_score']}/{r['full_score']}  耗时={r['elapsed']:.2f}s"
            )
        else:
            print(f"  {r['file']}  FAIL  {r['error']}")
    print("=" * 60)

    summary_path = RESULT_DIR / "summary.json"
    summary_path.write_text(
        json.dumps([{k: v for k, v in r.items() if k != "_body"} for r in results], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"明细已写入: {summary_path}; 批注图已写入: {RESULT_DIR}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="http://localhost:8000/grade")
    ap.add_argument("--subject", default="通用")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--repeat", type=int, default=1, help="每张样本重复请求次数（用于压测）")
    args = ap.parse_args()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
