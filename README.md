# 工地安全帽检测 · 端到端部署

3 类目标检测（`helmet` / `no_helmet` / `person`），走通从训练到 HTTP 服务的完整链路：

```
数据 → 训练 → 评估 → 导出 ONNX → ORT 推理 → 精度对齐 → 测速 → INT8 量化 → badcase 归因 → FastAPI 服务
```

这个仓库想说明的不是「我训了个 YOLO」——那谁都会。它想说明的是：
**我能把模型真的跑到端上，并且知道这一路上每一步损了多少、损在哪。**

![近景单人](assets/demo_01.jpg)
![远景多人](assets/demo_03.jpg)

---

## 核心结果

| 指标 | 数值 | 说明 |
|---|---|---|
| 检测精度（test，ultralytics 口径） | mAP50 **0.8113** / mAP50-95 **0.6004** | 100 张测试图，3 类平均 |
| 导出损失 | mAP50 **−0.0038** | PyTorch → ONNX，可视为无损 |
| 推理速度 | **27.1 ms**（网络前向） / **32.2 ms**（端到端 ≈ 31 FPS） | CPU，4 线程，中位数 |
| 相对 PyTorch 提速 | **2.08 倍** | 逐次交替测量，比值四分位 1.70–2.32 |
| 模型体积 | 10.17 MB → **4.13 MB** | INT8 QOperator，压缩 2.46 倍 |
| 量化代价 | mAP50 **−0.0033** | 体积换精度的汇率 |
| test 集召回（部署阈值） | **79.1%** | 三类合计，507 个真值 |

---

## 快速开始

### 1. 环境

已验证环境：

| 项目 | 版本 |
|---|---|
| 系统 | Windows 11 |
| Python | 3.14.2 |
| CPU | AMD Ryzen 5 6600H（12 线程，Zen3，无 AVX-VNNI） |
| GPU | RTX 3050 Laptop 4GB |
| onnxruntime | 1.32.0（CPUExecutionProvider） |

> 无 NVIDIA 显卡也能跑完整链路，训练会慢，导出与推理不受影响。

### 2. 安装

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

只跑推理服务可以只装服务依赖（体积小一个数量级）：

```bash
pip install -r requirements-serve.txt
```

### 3. 数据

数据集不进仓库。按下面的结构放：

```
datasets/ppe-3cls/
├── data.yaml
├── images/{train,val,test}/    # 792 / 100 / 100 张
└── labels/{train,val,test}/    # YOLO 格式 txt
```

`data.yaml` 里 `path` 指向数据集绝对路径，3 个类别顺序必须是
`0: helmet`、`1: no_helmet`、`2: person` —— 顺序错了推理结果全错。

### 4. 训练

```bash
python scripts/train.py
```

YOLO11n，100 轮，imgsz 640，batch 4，AdamW，seed 0。
训练完权重在 `results/runs/baseline_yolo11n/weights/best.pt`。

验证集结果：mAP50 **0.85253**，mAP50-95 **0.62961**。

### 5. 导出 ONNX

```bash
python scripts/export_onnx.py
```

输出 `best.onnx`，10.17 MB，opset 12，输入 `[1,3,640,640]`，输出 `[1,7,8400]`。

> 为什么用 opset 12 导出：兼容性最好。但做 per-channel 量化时，`DequantizeLinear` 的
> `axis` 属性要求 opset ≥ 13，`quantize_int8.py` 会在量化前自动把图升到 13（临时文件，不改原模型）。
> 这是链路里的一处妥协，详见 `docs/deployment.md`。

### 6. 评估

```bash
python scripts/eval.py            # PyTorch，产出 results/metrics_pt.json
python scripts/eval_onnx.py       # ONNX，产出 results/metrics_onnx.json
```

评测口径（与 ultralytics `val` 对齐，不要随意改）：
`imgsz=640`、`conf=0.001`、`iou=0.6`、`max_det=300`、`clip_boxes=False`、`multi_label=True`、101 点插值 AP。

### 7. 量化

```bash
python scripts/quantize_int8.py --format qdq
python scripts/quantize_int8.py --format qoperator
```

校准集从 **训练集** 等间隔抽 100 张，**绝不用 test 集**——用考卷当练习题，指标会虚高。
检测头（`/model.23/`）整段保留浮点，只量化主干与颈部。

量化后重新评估：

```bash
python scripts/eval_onnx.py `
  --onnx results/runs/baseline_yolo11n/weights/best_int8_qoperator.onnx `
  --out  results/metrics_int8_qoperator.json
```

### 8. 命令行推理

```bash
python scripts/ort_infer.py
```

读 `samples/` 下的图，结果写到 `results/ort_output/`，终端打印每张的类别计数和耗时。

### 9. 起服务

```bash
python app/main.py
# 或
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

接口文档：<http://127.0.0.1:8000/docs>

### 10. 调接口

```bash
curl -X POST http://127.0.0.1:8000/predict -F "file=@assets/demo_01.jpg"
```

```powershell
# PowerShell 7
Invoke-RestMethod -Uri http://127.0.0.1:8000/predict -Method Post -Form @{ file = Get-Item assets/demo_01.jpg }
```

返回：

实际返回（`assets/demo_01.jpg`，2048×1536，真实输出未做修改）：

```json
{
  "image_size": [2048, 1536],
  "counts": { "helmet": 0, "no_helmet": 2, "person": 1 },
  "detections": [
    { "class_id": 2, "class_name": "person",    "conf": 0.9529, "bbox": [731.55, 409.86, 1123.0, 1434.66] },
    { "class_id": 1, "class_name": "no_helmet", "conf": 0.5067, "bbox": [842.32, 420.04, 960.74, 593.15] },
    { "class_id": 1, "class_name": "no_helmet", "conf": 0.3631, "bbox": [842.65, 417.43, 957.77, 498.94] }
  ],
  "timing": { "preprocess_ms": 8.18, "infer_ms": 32.8, "postprocess_ms": 12.83, "total_ms": 53.81 }
}
```

> 上面的 `timing` 是**首次请求**的数值，含模型预热与内存分配开销。稳定后约 32 ms（见上方核心结果表）。
> 另外注意 `detections` 里出现了两个重叠的 `no_helmet` 框——这是真实存在的重复框问题，见「已知问题」第 4 条。

---

## 结果明细

### 精度（test 集，ultralytics `val` 口径）

| 模型 | mAP50 | mAP50-95 |
|---|---|---|
| PyTorch `best.pt` | 0.8151 | 0.6009 |
| ONNX `best.onnx` | 0.8113 | 0.6004 |
| **差值** | **−0.0038** | **−0.0005** |

导出可以视为无损。

### 量化对比（同脚本同口径，可与上表差 0.0116，原因见下）

| 模型 | mAP50 | mAP50-95 | 体积 | 推理耗时 |
|---|---|---|---|---|
| ONNX FP32 | 0.8229 | 0.6152 | 10.17 MB | 27.94 ms |
| INT8 QDQ | 0.8168 | 0.5879 | 4.29 MB | 29.68 ms |
| **INT8 QOperator** | **0.8196** | **0.5884** | **4.13 MB** | **27.42 ms** |

**QOperator 全面优于 QDQ**：精度更高、体积更小、速度略快。原因是量化折进了算子，省掉 QDQ 的显式转换节点。

**但这台机器上 INT8 不提速**，如实记录原因：

1. 检测头保留浮点，量化主干与头之间有量化/反量化开销；
2. Ryzen 5 6600H 是 Zen3，**没有 AVX-VNNI / AVX512-VNNI**，ORT 只能走 AVX2 模拟路径，理论加速上限本就有限。

所以在本机上，**INT8 的价值是体积压到 1/2.5，不是提速**。要看到明显加速需要 VNNI 架构或 GPU 侧方案。

### 精度口径差异说明

「ultralytics val 口径」和「手写 ORT 口径」差 0.0116，不是实现有错：

逐框比对过（`tools/debug_compare_boxes.py`），框数、类别、置信度完全一致（6 位小数相同），
仅坐标偏差 0.9~2.8 px。根因是 ultralytics `scale_boxes` 用浮点解析式
`pad = (640 − w×gain)/2` 反算，与其自身整数像素填充最多差 1 px，除以 gain（≈0.33）
放大回原图即 2~3 px。对 40×40 的小目标 IoU 影响最大，正好解释 mAP50-95 的 0.0176 差。

**结论：不是 bug，是库的解析式与自身像素操作不一致，手写实现更贴近真实映射。**

---

## 已知问题

基于 `tools/make_badcases.py` 对 test 集的四态归因（TP / LOW_CONF / MISS / NO_BOX），详见 `docs/badcase-analysis.md`。

**1. 漏检主因是远景小目标，不是类别混淆**

507 个真值，部署阈值下召回 79.1%。60 个漏检里 **43 个（71.7%）等效边长 < 32 px**。
漏掉的目标尺寸中位数 **20.8 px**，检出的中位数 **133 px**——差了约 7 倍。

**2. no_helmet 是最大短板**

| 类别 | GT | 召回率 |
|---|---|---|
| helmet | 147 | 81.6% |
| **no_helmet** | 103 | **60.2%** |
| person | 257 | 85.2% |

一顶黄色安全帽在 50 米外仍是明显的色块，一颗光秃秃的头几乎和背景融在一起——**这个类别天生更难**。
另有 15% 属于「框对了但分数低于 0.15」，降阈值可直接救回一部分。

**3. person 的误检集中在竖长结构**

30 个 FP 主要落在机械立柱、栏杆、成堆管材上——**竖长条、金属反光、人形尺度**的物体。

**4. 同类框有少量重复**

`no_helmet` 会出现同一颗头被框两次：一个框住整个头，一个只框住上半部分，
两者 IoU 约 **0.44**，恰好低于 NMS 阈值 0.45 而未被压掉（见上面接口返回里的两个
`no_helmet` 框）。业务上表现为「一个人被报两次违规」。

根因是「整个头」和「头部上半」这类**包含关系**的框，IoU 天然偏低，标准 NMS 压不住。
彻底解决要靠调低 NMS 的 IoU 阈值、改 Soft-NMS，或在业务层做同类框合并，本次未做。

未实施的改进方案（按性价比）列在 `docs/badcase-analysis.md` 第 6 节，第一优先是提分辨率到 960。

---

## 目录结构

```
hardhat-detection-deploy/
├── README.md
├── requirements.txt           # 训练/导出/量化全量依赖
├── requirements-serve.txt     # 仅推理服务依赖
├── .gitignore
├── scripts/                   # 链路脚本（按执行顺序）
│   ├── prepare_data.py        # 数据检查与转换
│   ├── train.py               # 训练
│   ├── eval.py                # PyTorch 评估
│   ├── export_onnx.py         # 导出 ONNX
│   ├── eval_onnx.py           # ONNX 评估（手写前后处理 + mAP）
│   ├── quantize_int8.py       # PTQ 静态量化（qdq / qoperator）
│   ├── benchmark.py           # 分段计时
│   └── ort_infer.py           # 命令行推理（前后处理参考实现）
├── app/                       # HTTP 服务
│   ├── main.py                # FastAPI，lifespan 单次加载模型
│   └── schemas.py             # 接口数据结构
├── tools/                     # 诊断工具，不是链路必需
│   ├── README.md
│   ├── bench_core.py          # A/B 交替测速（2.08 倍的来源）
│   ├── check_gt.py            # 真值对账
│   ├── debug_compare_boxes.py # 逐框比对
│   ├── eval_onnx_ultra.py     # 用 ultralytics 直接跑 onnx
│   ├── inspect_quant.py       # 量化前后输出对比
│   ├── list_onnx_nodes.py     # 打印图节点名
│   └── make_badcases.py       # badcase 四态归因
├── docs/
│   ├── deployment.md          # 部署与性能报告（全部实测数据 + 踩坑）
│   └── badcase-analysis.md    # 漏检/误检归因
├── assets/                    # README 效果图
└── results/                   # 指标 JSON、benchmark、badcase 图（不进仓库）
```

---

## 复现全部结果

```bash
python scripts/prepare_data.py        # 检查数据
python scripts/train.py               # 100 轮训练
python scripts/eval.py                # → metrics_pt.json
python scripts/export_onnx.py         # → best.onnx
python scripts/eval_onnx.py           # → metrics_onnx.json
python scripts/quantize_int8.py --format qdq
python scripts/quantize_int8.py --format qoperator
python scripts/eval_onnx.py --onnx results/runs/baseline_yolo11n/weights/best_int8_qoperator.onnx --out results/metrics_int8_qoperator.json
python scripts/benchmark.py           # 分段计时
python tools/bench_core.py            # A/B 交替测速
python tools/make_badcases.py         # badcase 归因
```

权重与 ONNX 不进仓库（`.gitignore` 已排除），需要自己训练生成，或从 Release 下载。

---

## 局限与未做

- **未做**：Docker 镜像、视频流推理、TensorRT / CUDA EP 对比、参数配置化到 yaml
- **未做**：剪枝、蒸馏、结构改进——这些属于算法研究范畴，与本项目的「部署落地」定位不符
- **样本量**：test 集仅 100 张，单类别漏检数在 10~30 量级，比例结论有波动
- **硬件绑定**：速度结论仅对 Zen3 + ORT CPU EP 成立，换 CPU 架构数值会变
- **单图场景**：未测并发、批处理吞吐、视频流下的稳定性

---

## 说明

这个仓库的每一处「没做」都写清了理由，而不是装作不存在。
**在部署类岗位的面试里，「我知道这里有问题，但评估后决定不做」比「我的模型很准」可信得多。**