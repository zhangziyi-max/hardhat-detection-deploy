# -*- coding: utf-8 -*-
"""
debug_compare_boxes.py —— 直接比对"库的检测框"和"我的检测框"

mAP 差 0.01，看聚合数字是推不出原因的。
把某一层的中间结果摊开逐框对比，才能定位到底差在哪。

做法：同一张图、同一个 onnx、同样的 conf/iou/max_det，
库走 YOLO.predict()，我走 eval_onnx 里的 preprocess + postprocess，
比对两边的框数、坐标、分数、类别。

注意：predict 内部用的是 multi_label=False，
所以这里把 E.MULTI_LABEL 也设成 False，保证是同一口径的比较。
"""

# ============================================================
# 模块一：导入
# ============================================================
import sys
import cv2
import numpy as np
from pathlib import Path

# 本文件在 tools/ 下，要往上跳一级再进 scripts/，才能 import 主线的 eval_onnx
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import eval_onnx as E                       # 复用我写的前处理/后处理

import yaml
import onnxruntime as ort
from ultralytics import YOLO


# ============================================================
# 模块二：路径与参数
# ============================================================
ROOT = Path(__file__).resolve().parent.parent
DATA_CFG = ROOT / "datasets" / "ppe-3cls" / "data.yaml"
ONNX_PATH = ROOT / "results" / "runs" / "baseline_yolo11n" / "weights" / "best.onnx"

N_IMAGES = 3            # 只看前几张，够定位问题
CONF = 0.001
IOU = 0.6
MAX_DET = 300


# ============================================================
# 模块三：两条取框路径
# ============================================================
def boxes_by_library(model, path):
    """走 ultralytics 的 predict，内部含它自己的前后处理"""
    r = model.predict(str(path), imgsz=640, conf=CONF, iou=IOU,
                      max_det=MAX_DET, device="cpu", verbose=False)[0]
    return (r.boxes.xyxy.cpu().numpy(),
            r.boxes.conf.cpu().numpy(),
            r.boxes.cls.cpu().numpy().astype(int))


def boxes_by_mine(sess, input_name, path):
    """走我手写的 preprocess + postprocess"""
    img = cv2.imread(str(path))
    x, ratio, pad = E.preprocess(img)
    out = sess.run(None, {input_name: x})[0]
    return E.postprocess(out, ratio, pad, img.shape[:2])


# ============================================================
# 模块四：两批框的配对比较
# ============================================================
def compare(a, b, names):
    """a、b 都是 (boxes, scores, cls)，按 IoU>0.9 且同类配成对"""
    ab, asc, acl = a
    bb, bsc, bcl = b

    print(f"  库：{len(ab):3d} 框 | "
          + "  ".join(f"{n}={int((acl == i).sum())}" for i, n in enumerate(names)))
    print(f"  我：{len(bb):3d} 框 | "
          + "  ".join(f"{n}={int((bcl == i).sum())}" for i, n in enumerate(names)))

    if len(ab) == 0 or len(bb) == 0:
        print("  有一边是空的，无法配对")
        return

    ious = E.box_iou(ab, bb)                    # (库, 我) 的 IoU 矩阵
    used_b = set()
    pairs = 0
    max_dbox, max_dsc = 0.0, 0.0
    for i in range(len(ab)):
        j = int(np.argmax(ious[i]))
        if ious[i, j] > 0.9 and acl[i] == bcl[j] and j not in used_b:
            used_b.add(j)
            pairs += 1
            max_dbox = max(max_dbox, float(np.abs(ab[i] - bb[j]).max()))
            max_dsc = max(max_dsc, abs(float(asc[i] - bsc[j])))

    print(f"  配对成功：{pairs} 对   仅库有：{len(ab) - pairs}   仅我有：{len(bb) - pairs}")
    if pairs:
        print(f"  最大坐标偏差：{max_dbox:.4f} px    最大分数偏差：{max_dsc:.6f}")


# ============================================================
# 模块五：主函数
# ============================================================
def main():
    # 与 predict 保持同一口径：单标签
    E.MULTI_LABEL = False
    E.MAX_DET = MAX_DET
    E.CONF = CONF
    E.IOU = IOU

    cfg = yaml.safe_load(DATA_CFG.read_text(encoding="utf-8"))
    names = [cfg["names"][i] for i in range(len(cfg["names"]))]
    img_dir = Path(cfg["path"]) / cfg["test"]
    images = sorted([p for p in img_dir.iterdir()
                     if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])[:N_IMAGES]

    model = YOLO(str(ONNX_PATH), task="detect")
    sess = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name

    for p in images:
        print("=" * 60)
        print(p.name)
        compare(boxes_by_library(model, p),
                boxes_by_mine(sess, input_name, p), names)
    print("=" * 60)


# ============================================================
# 模块六：入口
# ============================================================
if __name__ == "__main__":
    main()
