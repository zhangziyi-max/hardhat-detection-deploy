# -*- coding: utf-8 -*-
"""
benchmark.py —— 三段拆分计时 + 多后端精度/速度对比

为什么要重写：
  1. 原版拿 model.predict() 对 sess.run() 比，一边含前后处理一边是纯网络，不公平
  2. 同一段推理代码两次跑出 147.8ms 和 27.9ms，单次测量完全不可信

现在的做法：
  - 把推理拆成 预处理 / 网络 / 后处理 三段，分别计时
  - 预热 10 次后正式测 50 次，用中位数和 P90，不用平均值（会被偶发抖动拉偏）
  - 固定 ORT 线程数，把线程数和环境一起写进结果，保证可比可复现
"""

# ============================================================
# 模块一：导入
# ============================================================
import csv                          # 写结果表
import os                           # 拿 CPU 核数
import platform                     # 拿 CPU 型号
import time                         # 计时
import cv2                          # 读图
import numpy as np                  # 统计
import onnxruntime as ort           # ONNX 推理
import torch                        # PyTorch 推理与 GPU 同步
from pathlib import Path            # 路径
from ultralytics import YOLO        # 加载 pt

# 复用部署链路里的前后处理，保证测的就是真实部署代码
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ort_infer as R


# ============================================================
# 模块二：配置
# ============================================================
ROOT = Path(__file__).resolve().parent.parent
BEST_PT = ROOT / "results" / "runs" / "baseline_yolo11n" / "weights" / "best.pt"
BEST_ONNX = ROOT / "results" / "runs" / "baseline_yolo11n" / "weights" / "best.onnx"
SAMPLE_DIR = ROOT / "samples"
OUT_CSV = ROOT / "results" / "benchmark.csv"

IMG_SIZE = 640
WARMUP = 10            # 预热次数：不计入统计，用来摊掉初始化/内存分配/CUDA 上下文
REPEAT = 50            # 正式测量次数
INTRA_THREADS = 4      # 固定 ORT 线程数，不固定结果没法复现


# ============================================================
# 模块三：统计工具
# ============================================================
def stats(times):
    """输入每次耗时（ms），返回 中位数 / P90 / 均值"""
    a = np.array(times, dtype=np.float64)
    return float(np.median(a)), float(np.percentile(a, 90)), float(a.mean())


# ============================================================
# 模块四：PyTorch —— 纯网络前向
# ============================================================
# ============================================================
# 模块四：PyTorch —— 纯网络前向
# ============================================================
def bench_pt_network(device):
    """
    只测网络前向，不含任何前后处理，用来和 sess.run 公平对比
    device: 0 表示 GPU，"cpu" 表示 CPU

    关键：必须 fuse()。
    ultralytics 在 predict() 内部会把 Conv+BN 合并（导出的 onnx 也是融合过的），
    不融合的话测的是另一个模型，对比毫无意义。
    """
    net = YOLO(str(BEST_PT)).model.eval()
    net = net.fuse()                       # Conv+BN 融合，与 predict / export 一致
    net = net.to(device)

    x = torch.rand(1, 3, IMG_SIZE, IMG_SIZE, device=device)
    use_gpu = device != "cpu"

    with torch.no_grad():
        for _ in range(WARMUP):
            net(x)
        if use_gpu:
            torch.cuda.synchronize()

        times = []
        for _ in range(REPEAT):
            if use_gpu:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            net(x)
            if use_gpu:
                torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000)

    return stats(times)


# ============================================================
# 模块五：PyTorch —— 端到端（库自带前后处理）
# ============================================================
def bench_pt_end2end(img, device):
    """整条 predict 链路，含 letterbox + NMS，用于看真实使用成本"""
    model = YOLO(str(BEST_PT))
    for _ in range(3):
        model.predict(img, imgsz=IMG_SIZE, device=device, verbose=False)

    times = []
    for _ in range(REPEAT):
        t0 = time.perf_counter()
        model.predict(img, imgsz=IMG_SIZE, device=device, verbose=False)
        times.append((time.perf_counter() - t0) * 1000)
    return stats(times)


# ============================================================
# 模块六：ONNX Runtime —— 三段拆分
# ============================================================
def bench_ort(img):
    """
    分别计时：预处理 / 网络 / 后处理
    用的就是 ort_infer.py 里的函数，测的是真实部署代码
    """
    so = ort.SessionOptions()
    so.intra_op_num_threads = INTRA_THREADS          # 固定线程数，保证可复现
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    sess = ort.InferenceSession(str(BEST_ONNX), sess_options=so,
                                providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name

    pre_t, inf_t, post_t, total_t = [], [], [], []

    for i in range(WARMUP + REPEAT):
        t0 = time.perf_counter()
        x, ratio, pad = R.preprocess(img)
        t1 = time.perf_counter()

        out = sess.run(None, {name: x})[0]
        t2 = time.perf_counter()

        R.postprocess(out, ratio, pad, img.shape[:2])
        t3 = time.perf_counter()

        if i >= WARMUP:                              # 前 WARMUP 次丢掉
            pre_t.append((t1 - t0) * 1000)
            inf_t.append((t2 - t1) * 1000)
            post_t.append((t3 - t2) * 1000)
            total_t.append((t3 - t0) * 1000)

    return stats(pre_t), stats(inf_t), stats(post_t), stats(total_t)


# ============================================================
# 模块七：主函数
# ============================================================
def main():
    if not BEST_PT.exists() or not BEST_ONNX.exists():
        raise FileNotFoundError("缺少 best.pt 或 best.onnx，先跑训练和导出")

    # 用一张真实图片测，比随机噪声更接近实际
    imgs = sorted(SAMPLE_DIR.glob("*.jpg"))
    if not imgs:
        raise FileNotFoundError(f"{SAMPLE_DIR} 下没有示例图")
    img = cv2.imread(str(imgs[0]))

    print(f"CPU        : {platform.processor() or 'unknown'}  ({os.cpu_count()} 线程)")
    print(f"ONNX RT    : {ort.__version__}  ({', '.join(ort.get_available_providers())})")
    print(f"PyTorch    : {torch.__version__}  CUDA={torch.cuda.is_available()}")
    print(f"测量方式   : 预热 {WARMUP} 次 + 正式 {REPEAT} 次，取中位数")
    print(f"输入       : {IMG_SIZE}x{IMG_SIZE}  batch=1")
    print("=" * 78)

    rows = []

    # ---------- ONNX Runtime ----------
    (pre_m, pre_p90, _), (inf_m, inf_p90, _), (post_m, post_p90, _), (tot_m, tot_p90, _) = bench_ort(img)
    rows.append({
        "backend": "ONNXRuntime", "device": "CPU", "precision": "FP32",
        "preprocess_ms": round(pre_m, 2), "infer_ms": round(inf_m, 2),
        "postprocess_ms": round(post_m, 2), "total_ms": round(tot_m, 2),
        "infer_p90_ms": round(inf_p90, 2), "fps": round(1000 / tot_m, 1),
        "intra_threads": INTRA_THREADS,
    })
    print(f"[ONNXRuntime CPU FP32]")
    print(f"  预处理 {pre_m:6.2f} ms | 网络 {inf_m:6.2f} ms (P90 {inf_p90:.2f}) | "
          f"后处理 {post_m:6.2f} ms | 合计 {tot_m:6.2f} ms → {1000/tot_m:.1f} FPS")

    # ---------- PyTorch CPU ----------
    m, p90, _ = bench_pt_network("cpu")
    e2e_m, _, _ = bench_pt_end2end(img, "cpu")
    rows.append({
        "backend": "PyTorch", "device": "CPU", "precision": "FP32",
        "preprocess_ms": "", "infer_ms": round(m, 2),
        "postprocess_ms": "", "total_ms": round(e2e_m, 2),
        "infer_p90_ms": round(p90, 2), "fps": round(1000 / e2e_m, 1),
        "intra_threads": "",
    })
    print(f"[PyTorch CPU FP32]")
    print(f"  纯网络 {m:6.2f} ms (P90 {p90:.2f}) | 端到端 predict {e2e_m:6.2f} ms")

    # ---------- PyTorch GPU ----------
    if torch.cuda.is_available():
        m, p90, _ = bench_pt_network(0)
        e2e_m, _, _ = bench_pt_end2end(img, 0)
        rows.append({
            "backend": "PyTorch", "device": "GPU", "precision": "FP32",
            "preprocess_ms": "", "infer_ms": round(m, 2),
            "postprocess_ms": "", "total_ms": round(e2e_m, 2),
            "infer_p90_ms": round(p90, 2), "fps": round(1000 / e2e_m, 1),
            "intra_threads": "",
        })
        print(f"[PyTorch GPU FP32]")
        print(f"  纯网络 {m:6.2f} ms (P90 {p90:.2f}) | 端到端 predict {e2e_m:6.2f} ms")
    else:
        print("[PyTorch GPU] 跳过：当前环境无 CUDA")

    # ---------- 结论 ----------
    print("=" * 78)
    onnx_infer = rows[0]["infer_ms"]
    pt_cpu_infer = rows[1]["infer_ms"]
    print(f"纯网络对比（同 CPU）：ORT {onnx_infer:.2f} ms  vs  PyTorch {pt_cpu_infer:.2f} ms"
          f"  →  {pt_cpu_infer / onnx_infer:.2f} 倍")
    print(f"ORT 内部占比：预处理 {pre_m/tot_m*100:.1f}%  "
          f"网络 {inf_m/tot_m*100:.1f}%  后处理 {post_m/tot_m*100:.1f}%")

    # ---------- 落盘 ----------
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"已写入：{OUT_CSV}")


# ============================================================
# 模块八：入口
# ============================================================
if __name__ == "__main__":
    main()
