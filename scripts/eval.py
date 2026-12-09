# -*- coding: utf-8 -*-
"""
eval.py —— 在 test 集上评估训练好的 best.pt，并把结果落盘成 JSON

为什么一定要落盘：
后面 ONNX、INT8 都要拿同一份基线做对比，靠肉眼看终端输出没法比。
"""

# ============================================================
# 模块一：导入依赖
# ============================================================
import json                       # 写 JSON
from pathlib import Path          # 路径工具
from ultralytics import YOLO      # 加载权重并评估


# ============================================================
# 模块二：路径与评测口径常量
# 口径（conf / iou / imgsz）一旦定下就不许改，否则不同后端没法比
# ============================================================
ROOT = Path(__file__).resolve().parent.parent
DATA_CFG = ROOT / "datasets" / "ppe-3cls" / "data.yaml"
BEST_PT = ROOT / "results" / "runs" / "baseline_yolo11n" / "weights" / "best.pt"
OUT_JSON = ROOT / "results" / "metrics_pt.json"

IMGSZ = 640        # 输入尺寸
CONF = 0.001       # 评估专用极低阈值：要算完整 PR 曲线，不能提前砍掉低分框
IOU = 0.6          # NMS 的 IoU 阈值


# ============================================================
# 模块三：评估主函数
# ============================================================
def main():
    if not BEST_PT.exists():
        raise FileNotFoundError(f"找不到权重文件：{BEST_PT}\n请先把 train.py 跑完")

    model = YOLO(str(BEST_PT))

    # 在 test 子集上评估，参数与 ONNX 侧必须完全一致
    metrics = model.val(
        data=str(DATA_CFG),
        split="test",
        imgsz=IMGSZ,
        batch=4,
        device=0,
        workers=0,
        conf=CONF,
        iou=IOU,
        plots=True,                                  # PR 曲线、混淆矩阵
        project=str(ROOT / "results" / "runs"),
        name="eval_test",
        exist_ok=True,
    )

    # ========================================================
    # 组装结果字典：字段名与 eval_onnx.py 保持一一对应
    # ========================================================
    result = {
        "backend": "pytorch",
        "weights": str(BEST_PT.relative_to(ROOT)).replace("\\", "/"),
        "split": "test",
        "imgsz": IMGSZ,
        "conf": CONF,
        "iou": IOU,
        "mAP50": round(float(metrics.box.map50), 4),
        "mAP50_95": round(float(metrics.box.map), 4),
        "per_class": {},
    }

    for i, name in model.names.items():
        result["per_class"][name] = {
            "P": round(float(metrics.box.p[i]), 4),
            "R": round(float(metrics.box.r[i]), 4),
            "AP50": round(float(metrics.box.ap50[i]), 4),
            "AP50_95": round(float(metrics.box.ap[i]), 4),
        }

    # 写盘
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    # 终端也打一份，方便当场看
    print("=" * 62)
    print(f"整体 mAP50    : {result['mAP50']:.4f}")
    print(f"整体 mAP50-95 : {result['mAP50_95']:.4f}")
    print("-" * 62)
    for name, m in result["per_class"].items():
        print(f"{name:10s}  P={m['P']:.4f}  R={m['R']:.4f}  "
              f"AP50={m['AP50']:.4f}  AP50-95={m['AP50_95']:.4f}")
    print("=" * 62)
    print(f"已写入：{OUT_JSON}")


# ============================================================
# 模块四：程序入口
# ============================================================
if __name__ == "__main__":
    main()
