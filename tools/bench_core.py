# -*- coding: utf-8 -*-
"""
bench_core.py —— 只回答一个问题：网络前向，ORT 和 PyTorch 到底谁快、差多少

为什么要单独做这个：
  1. benchmark.py 里"纯网络"和"端到端"两行自相矛盾（纯网络比端到端还慢），说明测法有问题
  2. 同一段代码在不同时段能差 2 倍（预处理 5.39ms → 11.99ms），说明机器状态在漂移

做法：A/B 交替。
  每一次迭代内先跑 torch、紧接着跑 ort，而不是先测完一边再测另一边。
  机器变快或变慢时两边同等受影响，逐次比值的中位数才是可靠的。
  这是测速对比的标准做法，能抵消时间漂移。
"""

# ============================================================
# 模块一：导入
# ============================================================
import os
import time
import numpy as np
import onnxruntime as ort
import torch
from pathlib import Path
from ultralytics import YOLO


# ============================================================
# 模块二：配置
# ============================================================
ROOT = Path(__file__).resolve().parent.parent
BEST_PT = ROOT / "results" / "runs" / "baseline_yolo11n" / "weights" / "best.pt"
BEST_ONNX = ROOT / "results" / "runs" / "baseline_yolo11n" / "weights" / "best.onnx"

IMG_SIZE = 640
WARMUP = 10
REPEAT = 50
INTRA_THREADS = 4
TORCH_THREADS = 4        # 和 ORT 对齐，否则比的不是引擎而是线程数


# ============================================================
# 模块三：主函数
# ============================================================
def main():
    # 固定 PyTorch 线程数，和 ORT 的 intra_op_num_threads 对齐
    torch.set_num_threads(TORCH_THREADS)

    # ---- PyTorch：融合后的模型，与 predict / export 同一状态 ----
    net = YOLO(str(BEST_PT)).model.eval()
    net = net.fuse()
    net = net.to("cpu")

    # ---- ONNX Runtime ----
    so = ort.SessionOptions()
    so.intra_op_num_threads = INTRA_THREADS
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(BEST_ONNX), sess_options=so,
                                providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name

    # 两边用完全相同的数据（同一批数值），避免输入分布不同带来干扰
    arr = np.random.rand(1, 3, IMG_SIZE, IMG_SIZE).astype(np.float32)
    x_torch = torch.from_numpy(arr)

    print(f"线程：torch={TORCH_THREADS}  ort={INTRA_THREADS}")
    print(f"预热 {WARMUP} 次，正式交替测量 {REPEAT} 次")
    print("=" * 62)

    # ---- 预热 ----
    with torch.inference_mode():
        for _ in range(WARMUP):
            net(x_torch)
    for _ in range(WARMUP):
        sess.run(None, {name: arr})

    # ---- 交替测量：一次迭代内先 torch 后 ort ----
    t_torch, t_ort = [], []
    with torch.inference_mode():
        for i in range(REPEAT):
            t0 = time.perf_counter()
            net(x_torch)
            t1 = time.perf_counter()

            t2 = time.perf_counter()
            sess.run(None, {name: arr})
            t3 = time.perf_counter()

            t_torch.append((t1 - t0) * 1000)
            t_ort.append((t3 - t2) * 1000)

            if i < 5:                    # 前几次打出来看漂移
                print(f"  第{i+1}次  torch {t_torch[-1]:6.2f} ms   ort {t_ort[-1]:6.2f} ms")

    # ---- 统计 ----
    tt = np.array(t_torch)
    to = np.array(t_ort)
    ratio = tt / np.maximum(to, 1e-9)

    print("-" * 62)
    print(f"PyTorch 中位数 {np.median(tt):6.2f} ms   P90 {np.percentile(tt, 90):6.2f}")
    print(f"ORT     中位数 {np.median(to):6.2f} ms   P90 {np.percentile(to, 90):6.2f}")
    print(f"逐次比值中位数 {np.median(ratio):.2f} 倍  "
          f"（四分位 {np.percentile(ratio, 25):.2f} ~ {np.percentile(ratio, 75):.2f}）")
    print("-" * 62)

    # 用中位数比值判断，而不是两个中位数相除（后者受漂移影响更大）
    r = np.median(ratio)
    if r > 1.05:
        print(f"结论：ORT 快 {r:.2f} 倍")
    elif r < 0.95:
        print(f"结论：ORT 慢 {1/r:.2f} 倍")
    else:
        print("结论：两者基本持平（差异在噪声范围内）")


# ============================================================
# 模块四：入口
# ============================================================
if __name__ == "__main__":
    main()
