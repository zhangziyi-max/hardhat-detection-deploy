# -*- coding: utf-8 -*-
"""
eval_onnx.py —— 用 ONNX Runtime 在 test 集上算 mAP，并与 PyTorch 结果对比

这是"导出前后一致性验证"的正式脚本。
评测口径必须与 eval.py / ultralytics val 完全一致，否则算出来的差异无法解释。

三个口径开关（默认值 = 对齐 ultralytics，不要随意改）：
    CLIP_BOXES  True  → 把框裁回图内坐标。这是我最初的写法，
                        会让边缘目标在高 IoU 段偏乐观，是 +0.0176 差异的主因。
                False → 与 val 一致，不回裁。
    MAX_DET     int   → 每图最多保留多少个框，ultralytics 默认 300。
    MULTI_LABEL True  → 一个框可同时计入多个类别（val 的 multi_label=True）。
                False → 只取分数最高的那个类。
"""

# ============================================================
# 模块一：导入依赖
# ============================================================
import argparse                   # 命令行参数（量化后换路径重跑）
import json                       # 读写 JSON
import time                       # 计时
import cv2                        # 图像读写
import numpy as np                # 数组运算
import onnxruntime as ort         # ONNX 推理
import yaml                       # 读 data.yaml
from pathlib import Path          # 路径工具


# ============================================================
# 模块二：路径与评测口径
# ============================================================
ROOT = Path(__file__).resolve().parent.parent
DATA_CFG = ROOT / "datasets" / "ppe-3cls" / "data.yaml"
ONNX_PATH = ROOT / "results" / "runs" / "baseline_yolo11n" / "weights" / "best.onnx"
PT_JSON = ROOT / "results" / "metrics_pt.json"
OUT_JSON = ROOT / "results" / "metrics_onnx.json"

IMGSZ = 640
CONF = 0.001                      # 与 eval.py 一致：算完整 PR 曲线
IOU = 0.6                         # 与 eval.py 一致
IOU_THRESHOLDS = np.linspace(0.5, 0.95, 10)

# ---- 三个口径开关，默认对齐 ultralytics ----
CLIP_BOXES = False
MAX_DET = 300
MULTI_LABEL = True

# numpy 2.x 删掉了 trapz，只能先判断再取
if hasattr(np, "trapezoid"):
    _trapz = np.trapezoid
else:
    _trapz = np.trapz


# ============================================================
# 模块三：前处理（与 ultralytics 逐参数对齐）
# ============================================================
def letterbox(img, new_size=IMGSZ, color=(114, 114, 114)):
    """等比缩放 + 灰边填充。两个 0.1 不能省，浮点取整会让 pad 差 1 像素"""
    h, w = img.shape[:2]
    r = min(new_size / h, new_size / w)
    new_w, new_h = int(round(w * r)), int(round(h * r))
    dw, dh = (new_size - new_w) / 2, (new_size - new_h) / 2

    img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right,
                             cv2.BORDER_CONSTANT, value=color)
    return img, r, (left, top)


def preprocess(img):
    """letterbox → BGR转RGB → /255 → HWC转CHW → 加 batch 维"""
    padded, r, pad = letterbox(img)
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    x = rgb.astype(np.float32) / 255.0
    x = np.transpose(x, (2, 0, 1))
    x = np.expand_dims(x, 0)
    return np.ascontiguousarray(x), r, pad


# ============================================================
# 模块四：后处理
# ============================================================
def xywh2xyxy(b):
    """中心点+宽高 → 左上角+右下角"""
    out = np.empty_like(b)
    out[:, 0] = b[:, 0] - b[:, 2] / 2
    out[:, 1] = b[:, 1] - b[:, 3] / 2
    out[:, 2] = b[:, 0] + b[:, 2] / 2
    out[:, 3] = b[:, 1] + b[:, 3] / 2
    return out


def nms(boxes, scores, iou_thres):
    """类内 NMS，返回保留下标"""
    if len(boxes) == 0:
        return np.array([], dtype=int)
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        order = order[np.where(iou <= iou_thres)[0] + 1]
    return np.array(keep, dtype=int)


def postprocess(output, ratio, pad, orig_shape):
    """
    (1, 7, 8400) → 原图坐标下的框
    返回 boxes(n,4) xyxy、scores(n,)、cls(n,)
    """
    pred = output[0].transpose(1, 0)            # (8400, 7)
    raw_xywh = pred[:, :4]                      # 输入图（640）像素坐标
    cls_scores = pred[:, 4:]                    # 3 类的 sigmoid 概率

    # ---- 取候选框：两种口径 ----
    if MULTI_LABEL:
        # 与 val 一致：每个超过阈值的类别分数都算一条独立检测
        anchor_idx, class_ids = np.where(cls_scores > CONF)
        boxes_xywh = raw_xywh[anchor_idx]
        scores = cls_scores[anchor_idx, class_ids]
    else:
        # 只取每行分数最高的那一类
        class_ids = np.argmax(cls_scores, axis=1)
        scores = cls_scores[np.arange(len(cls_scores)), class_ids]
        m = scores > CONF
        boxes_xywh, scores, class_ids = raw_xywh[m], scores[m], class_ids[m]

    if len(boxes_xywh) == 0:
        return np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=int)

    # ---- 还原到原图坐标：先减 padding，再除以缩放比 ----
    boxes = xywh2xyxy(boxes_xywh)
    boxes[:, [0, 2]] -= pad[0]
    boxes[:, [1, 3]] -= pad[1]
    boxes /= ratio

    # 是否裁回图内：val 不裁，裁了会抬高边缘目标的高 IoU 匹配率
    if CLIP_BOXES:
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, orig_shape[1])
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, orig_shape[0])

    # ---- 类内 NMS ----
    final = []
    for c in np.unique(class_ids):
        idx = np.where(class_ids == c)[0]
        final.extend(idx[nms(boxes[idx], scores[idx], IOU)].tolist())
    final = np.array(final, dtype=int)
    boxes, scores, class_ids = boxes[final], scores[final], class_ids[final]

    # ---- 全局保留分数最高的前 MAX_DET 个（与 val 一致）----
    if MAX_DET and len(boxes) > MAX_DET:
        top = np.argsort(-scores)[:MAX_DET]
        boxes, scores, class_ids = boxes[top], scores[top], class_ids[top]

    return boxes, scores, class_ids


# ============================================================
# 模块五：真值读取与匹配
# ============================================================
def load_gt(label_path, w, h):
    """YOLO 格式标签 → xyxy 像素坐标"""
    if not label_path.exists():
        return np.zeros((0, 4)), np.zeros(0, dtype=int)
    try:
        arr = np.loadtxt(label_path, ndmin=2)
    except Exception:
        return np.zeros((0, 4)), np.zeros(0, dtype=int)
    if arr.size == 0:
        return np.zeros((0, 4)), np.zeros(0, dtype=int)

    cls = arr[:, 0].astype(int)
    cx, cy, bw, bh = arr[:, 1] * w, arr[:, 2] * h, arr[:, 3] * w, arr[:, 4] * h
    boxes = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], axis=1)
    return boxes, cls


def box_iou(a, b):
    """(n,4) 与 (m,4) 的 IoU 矩阵"""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(rb - lt, 0, None)
    inter = wh[..., 0] * wh[..., 1]
    area_a = np.clip(a[:, 2] - a[:, 0], 0, None) * np.clip(a[:, 3] - a[:, 1], 0, None)
    area_b = np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def match_one_image(pred_boxes, pred_scores, gt_boxes, iou_thr):
    """单图单类：按分数降序贪心匹配，返回 tp 数组（已按分数排序）"""
    order = np.argsort(-pred_scores)
    pb = pred_boxes[order]
    tp = np.zeros(len(pb), dtype=bool)
    if len(gt_boxes) == 0:
        return tp, pred_scores[order]

    ious = box_iou(pb, gt_boxes)
    matched = np.zeros(len(gt_boxes), dtype=bool)
    for i in range(len(pb)):
        j = int(np.argmax(ious[i]))
        if ious[i, j] >= iou_thr and not matched[j]:
            tp[i] = True
            matched[j] = True
    return tp, pred_scores[order]


def compute_ap(recall, precision):
    """101 点插值求 AP，与 COCO / ultralytics 算法一致"""
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    return float(_trapz(np.interp(x, mrec, mpre), x))


def class_ap(records, cls_id, iou_thr):
    """跨图汇总某一类，返回 (AP, P, R)，P/R 取 F1 最大处"""
    n_gt = 0
    tps, confs = [], []
    for rec in records:
        sel_p = rec["cls"] == cls_id
        sel_g = rec["gt_cls"] == cls_id
        n_gt += int(sel_g.sum())
        if sel_p.sum() == 0:
            continue
        tp, sc = match_one_image(rec["boxes"][sel_p], rec["scores"][sel_p],
                                 rec["gt_boxes"][sel_g], iou_thr)
        tps.append(tp)
        confs.append(sc)

    if n_gt == 0 or len(tps) == 0:
        return 0.0, 0.0, 0.0

    tp = np.concatenate(tps)
    conf = np.concatenate(confs)
    order = np.argsort(-conf)
    tp = tp[order]

    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(~tp)
    recall = tp_cum / (n_gt + 1e-9)
    precision = tp_cum / (tp_cum + fp_cum + 1e-9)

    ap = compute_ap(recall, precision)
    f1 = 2 * precision * recall / (precision + recall + 1e-9)
    k = int(np.argmax(f1))
    return ap, float(precision[k]), float(recall[k])


# ============================================================
# 模块六：主流程
# ============================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx", default=str(ONNX_PATH), help="待评估的 onnx 路径")
    parser.add_argument("--out", default=str(OUT_JSON), help="结果 JSON 输出路径")
    args = parser.parse_args()

    onnx_path = Path(args.onnx)
    if not onnx_path.exists():
        raise FileNotFoundError(f"找不到 ONNX：{onnx_path}\n请先跑 export_onnx.py")

    # ---- 数据集 ----
    cfg = yaml.safe_load(DATA_CFG.read_text(encoding="utf-8"))
    names = [cfg["names"][i] for i in range(len(cfg["names"]))]
    root = Path(cfg["path"])
    img_dir = root / cfg["test"]
    lbl_dir = Path(str(img_dir).replace("images", "labels"))

    images = sorted([p for p in img_dir.iterdir()
                     if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
    if not images:
        raise RuntimeError(f"{img_dir} 下没有图片")

    print(f"test 集图片数：{len(images)}")
    print(f"口径：conf={CONF} iou={IOU} max_det={MAX_DET} "
          f"clip={CLIP_BOXES} multi_label={MULTI_LABEL}")

    # ---- 会话 ----
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    print(f"输入 {sess.get_inputs()[0].shape} → 输出 {sess.get_outputs()[0].shape}")

    # ---- 逐图推理 ----
    records = []
    infer_time = 0.0
    for p in images:
        img = cv2.imread(str(p))
        if img is None:
            continue
        h, w = img.shape[:2]

        x, ratio, pad = preprocess(img)

        t0 = time.perf_counter()
        out = sess.run(None, {input_name: x})[0]
        infer_time += time.perf_counter() - t0

        boxes, scores, cls = postprocess(out, ratio, pad, (h, w))
        gt_boxes, gt_cls = load_gt(lbl_dir / (p.stem + ".txt"), w, h)

        records.append({"boxes": boxes, "scores": scores, "cls": cls,
                        "gt_boxes": gt_boxes, "gt_cls": gt_cls})

    # ---- 指标汇总 ----
    per_class = {}
    for cid, name in enumerate(names):
        ap50, p50, r50 = class_ap(records, cid, 0.5)
        ap_multi = [class_ap(records, cid, t)[0] for t in IOU_THRESHOLDS]
        per_class[name] = {
            "P": round(p50, 4),
            "R": round(r50, 4),
            "AP50": round(ap50, 4),
            "AP50_95": round(float(np.mean(ap_multi)), 4),
        }

    result = {
        "backend": f"onnxruntime-{ort.get_device()}",
        "weights": onnx_path.name,
        "split": "test",
        "imgsz": IMGSZ,
        "conf": CONF,
        "iou": IOU,
        "max_det": MAX_DET,
        "clip_boxes": CLIP_BOXES,
        "multi_label": MULTI_LABEL,
        "mAP50": round(float(np.mean([v["AP50"] for v in per_class.values()])), 4),
        "mAP50_95": round(float(np.mean([v["AP50_95"] for v in per_class.values()])), 4),
        "avg_infer_ms": round(infer_time / len(records) * 1000, 2),
        "per_class": per_class,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---- 打印与对比 ----
    print("=" * 66)
    print(f"ONNX  mAP50 = {result['mAP50']:.4f}   mAP50-95 = {result['mAP50_95']:.4f}")
    if PT_JSON.exists():
        pt = json.loads(PT_JSON.read_text(encoding="utf-8"))
        print(f"PyTorch mAP50 = {pt['mAP50']:.4f}   mAP50-95 = {pt['mAP50_95']:.4f}")
        print(f"差值    mAP50 = {result['mAP50'] - pt['mAP50']:+.4f}        "
              f"mAP50-95 = {result['mAP50_95'] - pt['mAP50_95']:+.4f}")
        ok = abs(result["mAP50"] - pt["mAP50"]) <= 0.005
        print("mAP50 判定：" + ("通过" if ok else "未通过"))
    print("=" * 66)
    for name, m in per_class.items():
        print(f"{name:10s}  P={m['P']:.4f}  R={m['R']:.4f}  "
              f"AP50={m['AP50']:.4f}  AP50-95={m['AP50_95']:.4f}")
    print("=" * 66)
    print(f"平均纯推理耗时：{result['avg_infer_ms']} ms/张（CPU）")
    print(f"已写入：{out_path}")


# ============================================================
# 模块七：程序入口
# ============================================================
if __name__ == "__main__":
    main()
