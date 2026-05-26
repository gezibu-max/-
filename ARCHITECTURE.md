# 项目架构

## 结构

- `main.py`：FastAPI 入口，`POST /grade`
- `config.py`：环境变量
- `services/preprocess.py`：预处理（透视校正、去噪、缩放）
- `services/ocr_doubao.py`：火山方舟豆包视觉模型，整页 OCR
- `services/grading.py`：DeepSeek 切题 + 批改（一次调用）
- `services/annotation.py`：原图 + 批改详情拼图
- `services/report.py`：纯文本批改报告
- `utils/image_utils.py`：图像工具

## 数据流

`image -> preprocess -> ocr_paper -> grade_paper -> annotate`

之前那套 OpenCV 切题 + 单题 OCR 的流程已废弃：它在多题密排和手写场景下不可靠，现在统一让大模型来理解版面。

## 并发

- 外层：整张作业请求级并发（`MAX_CONCURRENT_REQUESTS`）
- OCR：一张图一次调用，`MAX_CONCURRENT_OCR` 控制方舟侧并发
- 批改：一张图一次调用，`MAX_CONCURRENT_LLM` 控制 DeepSeek 侧并发
