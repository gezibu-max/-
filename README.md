# 中小学作业批改系统

基于火山方舟豆包视觉模型 + DeepSeek 的端到端作业批改：拍照 -> 校正 -> 整页 OCR -> LLM 切题+批改 -> 拼图输出。

## 流程

1. `services/preprocess.py`：透视校正、去噪、缩放。
2. `services/ocr_doubao.ocr_paper()`：把整张图喂给豆包视觉模型，一次拿全文。
3. `services/grading.grade_paper()`：把 OCR 全文交给 DeepSeek，一次切题 + 逐题批改。
4. `services/annotation.annotate()`：把原图和批改详情拼成一张长图。

## 配置

复制 `.env.example` 到 `.env`，至少填写：

```bash
ARK_API_KEY=ark-...
ARK_ENDPOINT_ID=ep-...
DEEPSEEK_API_KEY=...
```

`ARK_ENDPOINT_ID` 是你在火山方舟控制台「在线推理」里建好的接入点 ID（指向豆包视觉模型）。

## 启动

```bash
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000
```

## 说明

- 不再做本地切题，版面理解全交给豆包；切题边界由 DeepSeek 在文本上判断。
- 每题满分由 DeepSeek 自行判断（选择/填空 5 分、解答 10 分等），总分按各题求和。
- `MOCK_MODE=true` 时可离线跑通整条流程，便于联调前端。
