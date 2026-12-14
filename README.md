<div align="center">

# 安全帽检测

工地场景的 helmet / no_helmet / person 三分类检测，从训练一直做到容器化 HTTP 服务。

模型 10.17 MB，CPU 单张推理 27.9 ms，服务镜像 479 MB。

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-1.32-005CED)
![FastAPI](https://img.shields.io/badge/FastAPI-0.165-009688?logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-479MB-2496ED?logo=docker&logoColor=white)

</div>

<p align="center">
  <img src="assets/demo_01.jpg" width="49%">
  <img src="assets/demo_03.jpg" width="49%">
</p>

<p align="center"><sub>左：近景，未佩戴安全帽被红框标出　|　右：远景，货架间 10 余人同时检出</sub></p>

## 亮点

- **完整链路**：训练 → ONNX 导出 → 精度对齐 → INT8 量化 → FastAPI 服务 → Docker 交付，每一环都有可复现脚本和实测数据。
- **量化做了对照实验**：FP32 / INT8-QDQ / INT8-QOperator 三组同环境对比，并给出本机不提速的硬件层原因。
- **服务镜像不含训练依赖**：只装 6 个推理包，479 MB。若把 `requirements.txt` 整套装进去约 3–4 GB。
- **badcase 做了定量归因**：507 个真值逐目标四态分类，按尺寸分档统计召回，定位到漏检集中在等效边长 20 px 以下。

## 结果

| 指标 | 值 |
|---|---|
| mAP50 / mAP50-95（test, ONNX） | 0.823 / 0.615 |
| 单张前向（Ryzen 5 6600H, CPU） | 27.9 ms（空载） |
| 端到端单张（含前后处理） | 32.2 ms ≈ 31 FPS |

> 测速口径：batch=1，640×640，PyTorch 与 ONNX Runtime 都固定 4 线程，预热 10 次后取 50 次中位数。同一台机器上连续三次测量，单张前向落在 26–33 ms、端到端 34–41 ms；机器有后台负载时会升到约 36 ms。ONNX 相对 PyTorch 的加速比稳定在 1.9–2.0，`results/benchmark.csv` 记录的是最近一次运行的原始输出。
| ONNX 模型体积 | 10.17 MB |
| Docker 镜像体积 | 479 MB |

PyTorch 与 ONNX Runtime 在同一测试集上 mAP50 相差 0.008，来源是 `scale_boxes` 的浮点取整差异（1 px 偏差经 padding 放大回原图后为 2–3 px），非实现错误。

## 快速开始

**本地启动**

```bash
pip install -r requirements-serve.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

**容器启动**

```bash
docker build -t hardhat-detector:v1 .
docker run -d --name hardhat -p 8000:8000 hardhat-detector:v1
```

**调用**

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -F "file=@samples/source-5a67f7bc0dd29deee4039b7c839d6663.jpg"
```

```json
{
  "count": 9,
  "detections": [
    {"cls": "helmet", "conf": 0.8454, "bbox": [531.1, 455.2, 588.4, 502.2]},
    {"cls": "person", "conf": 0.9051, "bbox": [831.5, 475.1, 935.0, 759.1]}
  ]
}
```

`bbox` 为原图像素坐标 `[x1, y1, x2, y2]`。浏览器打开 `/docs` 可交互测试。

## 量化对比

| 精度 | 体积 | mAP50 | mAP50-95 | 前向 |
|---|---|---|---|---|
| FP32 | 10.17 MB | 0.8229 | 0.6152 | 27.94 ms |
| INT8 QDQ | 4.29 MB | 0.8168 | 0.5879 | 29.68 ms |
| INT8 QOperator | 4.13 MB | 0.8196 | 0.5884 | 27.42 ms |

体积降到 40%，速度没有提升。AMD Zen3 缺少 AVX-VNNI，INT8 矩阵乘退化为浮点模拟；换到支持 VNNI 的 Intel Xeon 才应出现 2–3 倍加速。**本机结论不能外推为「量化无效」**。

量化时检测头（`/model.23`）整体保留 FP32——该分支的 DFL 运算对量化敏感，实测只排除输出节点时 mAP50 掉 8 点。

## 数据

3 类：`helmet` / `no_helmet` / `person`。train / val / test = 792 / 100 / 100 张。训练集实例数 helmet 1282、no_helmet 634、person 1962。

## 项目结构

```
app/                    FastAPI 服务
├── detector.py         推理封装（session 单次创建，复用）
└── main.py             /health 与 /predict
scripts/                训练、导出、评估、量化、benchmark、ORT 推理
tools/                  一次性诊断脚本（ONNX 节点检查、量化核对、精度对账、标注校验）
models/best.onnx        部署权重
results/                指标 JSON、badcase 明细、测速结果
assets/                 README 效果图
samples/                测试图
Dockerfile              服务镜像
requirements-serve.txt  推理依赖（6 个，不含 torch）
```

## 复现流程

```bash
python scripts/prepare_data.py    # 数据检查与划分
python scripts/train.py           # YOLO11n 训练
python scripts/export_onnx.py     # 导出 ONNX
python scripts/eval_onnx.py       # 与 PyTorch 对齐精度
python scripts/quantize_int8.py   # 静态量化（QDQ / QOperator）
python scripts/benchmark.py       # 三段拆分测速 + 引擎对比（PT vs ORT）
```

各脚本参数见 `--help`。

## 已知局限

- `no_helmet` 召回偏低（test 0.59）。该类目标尺寸小，漏检目标等效边长中位数 17.4 px，检出目标为 133.6 px。
- 尺寸 <32 px 的目标召回仅 39.4%，≥128 px 达 96.5%，小目标仍是主要瓶颈。
- 类内 NMS 阈值 0.45 会放过部分嵌套框（同一目标出现高分大框与低分小框并存），可按类别调整阈值。
- 单进程单模型，未做批处理与多 worker；并发能力未压测。