# -*- coding: utf-8 -*-
"""
inspect_quant.py —— 看 INT8 模型的输出到底变成了什么样

背景：INT8 模型能加载、能推理，但 mAP 全是 0。
这通常不是模型坏了，而是输出张量被量化压塌了。

为什么要单独查：
YOLO 的输出 (1, 7, 8400) 里，前 4 通道是框坐标（范围 0~640），
后 3 通道是类别分数（范围 0~1，sigmoid 之后）。
如果这两部分共用一套量化参数，坐标的 640 会把刻度撑得极大，
分数的刻度变成 640/255 ≈ 2.5，于是所有 0.x 的分数全部被压成 0。

本脚本直接打印两边的输出统计，用来证实或排除这个猜测。
"""

# ============================================================
# 模块一：导入
# ============================================================
import sys
import cv2
import numpy as np
import onnxruntime as ort
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import ort_infer as R


# ============================================================
# 模块二：路径
# ============================================================
ROOT = Path(__file__).resolve().parent.parent
W = ROOT / "results" / "runs" / "baseline_yolo11n" / "weights"
FP32 = W / "best.onnx"
INT8 = W / "best_int8_qdq.onnx"


# ============================================================
# 模块三：跑一张图，打印输出统计
# ============================================================
def probe(path, img):
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    x, _, _ = R.preprocess(img)
    out = sess.run(None, {name: x})[0]          # (1, 7, 8400)

    boxes = out[0, :4, :]                       # 框坐标
    scores = out[0, 4:, :]                      # 类别分数

    print(f"--- {path.name} ---")
    print(f"  输出形状 {out.shape}  dtype={out.dtype}")
    print(f"  框坐标   min={boxes.min():8.3f}  max={boxes.max():8.3f}  均值={boxes.mean():8.3f}")
    print(f"  类别分数 min={scores.min():8.6f}  max={scores.max():8.6f} 均值={scores.mean():8.6f}")
    print(f"  分数 > 0.001 的个数：{(scores > 0.001).sum()}")
    print(f"  NaN 个数：{int(np.isnan(out).sum())}")


# ============================================================
# 模块四：主函数
# ============================================================
def main():
    cfg_img = ROOT / "samples"
    imgs = sorted(cfg_img.glob("*.jpg"))
    if not imgs:
        raise FileNotFoundError("samples 下没有图片")
    img = cv2.imread(str(imgs[0]))

    for p in (FP32, INT8):
        if not p.exists():
            print(f"跳过（不存在）：{p}")
            continue
        probe(p, img)


# ============================================================
# 模块五：入口
# ============================================================
if __name__ == "__main__":
    main()