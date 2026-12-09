# -*- coding: utf-8 -*-
"""
eval_onnx_ultra.py —— 用 ultralytics 自己的 val 管线评估 onnx 模型

目的只有一个：分离差异来源。四个格子填三个就能定位问题：
    ultralytics + pt   → 0.8151  （已有）
    我的实现    + onnx → 0.8187  （已有）
    ultralytics + onnx → ？
若结果 ≈0.8151，说明模型完全没变，是我的实现比 val 宽松；
若结果 ≈0.8187，说明是模型文件层面的数值差异，与我的实现无关。
"""

# ============================================================
# 模块一：导入
# ============================================================
import json
from pathlib import Path
from ultralytics import YOLO


# ============================================================
# 模块二：路径
# ============================================================
ROOT = Path(__file__).resolve().parent.parent
DATA_CFG = ROOT / "datasets" / "ppe-3cls" / "data.yaml"
BEST_ONNX = ROOT / "results" / "runs" / "baseline_yolo11n" / "weights" / "best.onnx"
PT_JSON = ROOT / "results" / "metrics_pt.json"


# ============================================================
# 模块三：主函数
# ============================================================
def main():
    # 关键是 task="detect"，否则 ultralytics 不知道这个 onnx 是检测模型
    model = YOLO(str(BEST_ONNX), task="detect")

    metrics = model.val(
        data=str(DATA_CFG),
        split="test",
        imgsz=640,
        batch=1,          # 静态图必须 1，否则形状对不上
        device="cpu",     # 当前环境没有 GPU 版 provider
        workers=0,
        conf=0.001,       # 与前面两次完全一致
        iou=0.6,          # 与前面两次完全一致
        plots=False,
        project=str(ROOT / "results" / "runs"),
        name="eval_onnx_ultra",
        exist_ok=True,
    )

    map50, map5095 = float(metrics.box.map50), float(metrics.box.map)

    print("=" * 62)
    print(f"ultralytics + onnx : mAP50={map50:.4f}  mAP50-95={map5095:.4f}")
    if PT_JSON.exists():
        pt = json.loads(PT_JSON.read_text(encoding="utf-8"))
        print(f"ultralytics + pt   : mAP50={pt['mAP50']:.4f}  mAP50-95={pt['mAP50_95']:.4f}")
        print(f"模型层面差异        : {map50 - pt['mAP50']:+.4f} / {map5095 - pt['mAP50_95']:+.4f}")
    print("我的实现   + onnx   : mAP50=0.8187  mAP50-95=0.6180")
    print("=" * 62)


# ============================================================
# 模块四：入口
# ============================================================
if __name__ == "__main__":
    main()
