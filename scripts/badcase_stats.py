# -*- coding: utf-8 -*-
"""
scripts/badcase_stats.py —— 逐目标四态归因（统计 + 可视化，单文件）

回答一个问题：模型在 test 集上错在哪、错成什么样。

每个真值框必属且只属以下四态之一：
    TP       框对（IoU>=0.5）且分数 >= 部署阈值   → 正常检出
    LOW_CONF 框对但分数不够                     → 降阈值可救
    MISS     有同类框但位置偏（0.1<=IoU<0.5）    → 定位能力问题
    NO_BOX   同类框都没有（IoU<0.1）             → 完全没看见
外加 FP：分数过阈值、却匹配不上任何同类真值的预测框 → 误报

输出：
    results/badcase_stats.json     汇总
    results/badcase_detail.csv     逐目标明细（每行一个真值）
    results/badcase_figs/*.jpg     对比图（仅 --draw 时生成）

用法（在项目根目录执行）：
    .venv\\Scripts\\python.exe scripts\\badcase_stats.py
    .venv\\Scripts\\python.exe scripts\\badcase_stats.py --draw 6
"""

# ============================================================
# 模块一：导入
# ============================================================
import sys
import json
import csv
import argparse
from pathlib import Path
from collections import defaultdict

import cv2
import numpy as np
import onnxruntime as ort
import yaml

# 复用 scripts/eval_onnx.py 的前后处理，避免两套代码分叉
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
# scripts/ 是普通目录，靠上面这行 sys.path.insert 动态加载；
# IDE 静态分析看不到运行时路径，会误报"找不到模块"，这里显式抑制
# noinspection PyUnresolvedReferences
import eval_onnx as E


# ============================================================
# 模块二：配置
# ============================================================
ONNX_PATH = ROOT / "models" / "best.onnx"
DATA_CFG = ROOT / "datasets" / "ppe-3cls" / "data.yaml"

# 部署阈值：必须与 scripts/ort_infer.py 一致，
# 否则我们统计的是"另一个系统"的错误，结论没法用来指导线上。
DEPLOY_TH = {0: 0.25, 1: 0.15, 2: 0.25}

MATCH_IOU = 0.50    # 判定"框对"的 IoU 门槛（业界惯例）
NEAR_IOU = 0.10     # 低于这个值，认为模型根本没看见这个目标

OUT_JSON = ROOT / "results" / "badcase_stats.json"
OUT_CSV = ROOT / "results" / "badcase_detail.csv"
OUT_FIG = ROOT / "results" / "badcase_figs"

# 画图用色（BGR）
COLOR_HIT = (0, 200, 0)      # 绿：检出
COLOR_MISS = (0, 0, 255)     # 红：漏检（MISS / NO_BOX）
COLOR_LOW = (0, 165, 255)    # 橙：低分
COLOR_PRED = (255, 128, 0)   # 蓝：模型实际输出的框


# ============================================================
# 模块三：改造 eval_onnx 的口径
# ============================================================
# 归因场景和评测场景要的东西不一样，必须调这几个开关：

# 1) conf 压到 0.001：
#    评测时 conf=0.001 是为了画完整 PR 曲线；
#    这里是为了"看到分数很低但位置对的框"，
#    否则 LOW_CONF 这一类永远统计不出来，等于瞎了一只眼。
E.CONF = 0.001

# 2) 一个框只算一个类：
#    MULTI_LABEL=True 时，同一个框会在多个类别里各算一次，
#    导致同一处错误被重复计入不同类别，统计结果没法解释。
E.MULTI_LABEL = False

# 3) 不做裁剪：与评测口径一致，避免边缘目标被修饰
E.CLIP_BOXES = False
E.MAX_DET = 300

# 4) NMS 阈值用部署时的 0.45，而不是评测用的 0.6：
#    badcase 要反映线上真实输出，所以 NMS 行为必须和线上一致。
E.IOU = 0.45


# ============================================================
# 模块四：尺寸分档
# ============================================================
# 用等效边长 sqrt(w*h) 分档，比宽或高更公平（长条目标不会因为宽小就被归成小目标）
BINS = [(0, 16), (16, 32), (32, 64), (64, 128), (128, 10**9)]
BIN_LABELS = ["<16px", "16-32", "32-64", "64-128", ">=128"]


def size_bin(w, h):
    """把框的宽高换算成一个档位标签"""
    side = float(np.sqrt(max(w, 0.0) * max(h, 0.0)))
    for i, (lo, hi) in enumerate(BINS):
        if lo <= side < hi:
            return BIN_LABELS[i]
    return BIN_LABELS[-1]


# ============================================================
# 模块五：单个真值的判定（统计和画图共用，避免两处逻辑分叉）
# ============================================================
def judge_gt(g, c, boxes, scores, cls):
    """
    判定一个真值框的状态。

    输入：
        g       真值框 xyxy
        c       真值类别 id
        boxes   该图全部预测框 xyxy
        scores  该图全部预测框分数
        cls     该图全部预测框类别

    返回：(state, best_iou, best_score)
        state 取 TP / LOW_CONF / MISS / NO_BOX
    """
    sel = np.where(cls == c)[0]          # 只看同类预测框
    if len(sel) == 0:
        return "NO_BOX", 0.0, 0.0

    ious = E.box_iou(g[None, :], boxes[sel])[0]
    k = int(np.argmax(ious))             # 取重叠最大的那个
    best_iou = float(ious[k])
    best_score = float(scores[sel][k])

    if best_iou >= MATCH_IOU:
        # 位置对了，再看分数够不够
        if best_score >= DEPLOY_TH.get(c, 0.25):
            return "TP", best_iou, best_score
        return "LOW_CONF", best_iou, best_score

    if best_iou >= NEAR_IOU:
        return "MISS", best_iou, best_score    # 有框但偏了

    return "NO_BOX", best_iou, best_score      # 完全没有


# ============================================================
# 模块六：画图（--draw 时调用）
# ============================================================
def cv_draw(img, box, color, label="", thickness=2):
    """在图上画一个框，并在左上角贴一个色块标签"""
    x1, y1, x2, y2 = [int(v) for v in box]
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
    if not label:
        return
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    top = max(0, y1 - th - 6)
    cv2.rectangle(img, (x1, top), (x1 + tw + 4, top + th + 6), color, -1)
    cv2.putText(img, label, (x1 + 2, top + th + 1),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)


def draw_badcases(rows, img_dir, lbl_dir, top_n, sess, input_name, names, out_dir):
    """
    挑出漏检最多的 top_n 张图，画出三类框：
        蓝  = 模型实际输出的框（只画过部署阈值的）
        绿  = 真值，模型检出了
        橙  = 真值，框对但分数不够
        红  = 真值，模型漏了（MISS / NO_BOX）

    只对选中的几张图重新推理，所以很快。
    """
    # 统计每张图漏了多少个目标
    miss_count = defaultdict(int)
    for r in rows:
        if r["state"] in ("MISS", "NO_BOX"):
            miss_count[r["image"]] += 1
    if not miss_count:
        print("没有漏检样本，跳过画图")
        return []

    picked = sorted(miss_count.items(), key=lambda kv: -kv[1])[:top_n]
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = []

    for img_name, n_miss in picked:
        p = img_dir / img_name
        img = cv2.imread(str(p))
        if img is None:
            continue
        h, w = img.shape[:2]

        # 重新推理一次（只为画框，用同一套口径）
        x, ratio, pad = E.preprocess(img)
        out = sess.run(None, {input_name: x})[0]
        boxes, scores, cls = E.postprocess(out, ratio, pad, (h, w))

        # ---- 先画预测框（蓝）----
        for k in range(len(boxes)):
            c = int(cls[k])
            if scores[k] < DEPLOY_TH.get(c, 0.25):
                continue                      # 线上不会输出，不画
            cv_draw(img, boxes[k], COLOR_PRED,
                    f"{names[c]} {scores[k]:.2f}", thickness=2)

        # ---- 再画真值框（绿/橙/红）----
        gt_boxes, gt_cls = E.load_gt(lbl_dir / (p.stem + ".txt"), w, h)
        for gi in range(len(gt_boxes)):
            c = int(gt_cls[gi])
            g = gt_boxes[gi]
            state, _, _ = judge_gt(g, c, boxes, scores, cls)
            if state == "TP":
                cv_draw(img, g, COLOR_HIT, "", thickness=2)
            elif state == "LOW_CONF":
                cv_draw(img, g, COLOR_LOW, f"{names[c]} low", thickness=2)
            else:
                cv_draw(img, g, COLOR_MISS, f"{names[c]} {state}", thickness=3)

        # ---- 左上角写一行说明 ----
        cv2.putText(img, f"miss={n_miss}  red=missed  green=hit  orange=lowconf  blue=pred",
                    (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(img, f"miss={n_miss}  red=missed  green=hit  orange=lowconf  blue=pred",
                    (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)

        save_path = out_dir / f"{p.stem}_draw.jpg"
        cv2.imwrite(str(save_path), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
        saved.append(save_path)

    return saved


# ============================================================
# 模块七：主流程
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="badcase 四态归因")
    parser.add_argument("--draw", type=int, default=0,
                        help="额外画出漏检最多的 N 张对比图（默认 0，不画）")
    args = parser.parse_args()

    if not ONNX_PATH.exists():
        raise FileNotFoundError(f"找不到模型：{ONNX_PATH}")

    # ---- 读数据集配置 ----
    cfg = yaml.safe_load(DATA_CFG.read_text(encoding="utf-8"))
    names = [cfg["names"][i] for i in range(len(cfg["names"]))]
    root = Path(cfg["path"])
    img_dir = root / cfg["test"]
    lbl_dir = Path(str(img_dir).replace("images", "labels"))

    images = sorted(p for p in img_dir.iterdir()
                    if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not images:
        raise RuntimeError(f"{img_dir} 下没有图片")

    print(f"模型：{ONNX_PATH.name}")
    print(f"test 集：{len(images)} 张")
    print(f"部署阈值：{DEPLOY_TH}")
    print(f"匹配口径：IoU>={MATCH_IOU} 算框对，IoU<{NEAR_IOU} 算没看见")
    print("-" * 78)

    sess = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name

    # ---- 统计容器 ----
    n_cls = len(names)
    stat = {c: {"gt": 0, "tp": 0, "low_conf": 0, "miss": 0, "no_box": 0, "fp": 0}
            for c in range(n_cls)}
    size_stat = {(c, b): {"gt": 0, "hit": 0}
                 for c in range(n_cls) for b in BIN_LABELS}
    rows = []          # 逐目标明细

    # ---- 逐图处理 ----
    for p in images:
        img = cv2.imread(str(p))
        if img is None:
            continue
        h, w = img.shape[:2]

        x, ratio, pad = E.preprocess(img)
        out = sess.run(None, {input_name: x})[0]
        boxes, scores, cls = E.postprocess(out, ratio, pad, (h, w))
        gt_boxes, gt_cls = E.load_gt(lbl_dir / (p.stem + ".txt"), w, h)

        # ---------- 每个真值框判一次 ----------
        for gi in range(len(gt_boxes)):
            c = int(gt_cls[gi])
            g = gt_boxes[gi]
            bw, bh = float(g[2] - g[0]), float(g[3] - g[1])
            side = size_bin(bw, bh)

            state, best_iou, best_score = judge_gt(g, c, boxes, scores, cls)

            stat[c]["gt"] += 1
            size_stat[(c, side)]["gt"] += 1
            stat[c][state.lower()] += 1
            if state == "TP":
                size_stat[(c, side)]["hit"] += 1

            rows.append({
                "image": p.name,
                "cls": names[c],
                "state": state,
                "max_iou": round(best_iou, 4),
                "best_score": round(best_score, 4),
                "w": round(bw, 1),
                "h": round(bh, 1),
                "side": side,
                "x1": round(float(g[0]), 1),
                "y1": round(float(g[1]), 1),
            })

        # ---------- 误报：预测框匹配不上任何同类真值 ----------
        for k in range(len(boxes)):
            c = int(cls[k])
            # 分数没过部署阈值 → 线上根本不会输出这个框，不算误报
            if scores[k] < DEPLOY_TH.get(c, 0.25):
                continue
            sel_gt = np.where(gt_cls == c)[0]
            if len(sel_gt) == 0:
                stat[c]["fp"] += 1
                continue
            ious = E.box_iou(boxes[k][None, :], gt_boxes[sel_gt])[0]
            if float(np.max(ious)) < MATCH_IOU:
                stat[c]["fp"] += 1

    # ========================================================
    # 汇总输出
    # ========================================================
    print(f"{'类别':<12}{'真值':>6}{'检出':>6}{'低分':>6}{'偏位':>6}{'无框':>6}{'误报':>6}{'召回':>9}")
    print("-" * 78)

    total = {"gt": 0, "tp": 0, "low_conf": 0, "miss": 0, "no_box": 0, "fp": 0}
    per_class = {}
    for c, name in enumerate(names):
        s = stat[c]
        for k in total:
            total[k] += s[k]
        rec = s["tp"] / s["gt"] if s["gt"] else 0.0
        per_class[name] = {
            **s,
            "recall": round(rec, 4),
            "low_conf_share": round(s["low_conf"] / max(s["tp"] + s["low_conf"], 1), 4),
        }
        print(f"{name:<12}{s['gt']:>6}{s['tp']:>6}{s['low_conf']:>6}"
              f"{s['miss']:>6}{s['no_box']:>6}{s['fp']:>6}{rec:>8.1%}")

    rec_all = total["tp"] / total["gt"] if total["gt"] else 0.0
    print("-" * 78)
    print(f"{'合计':<12}{total['gt']:>6}{total['tp']:>6}{total['low_conf']:>6}"
          f"{total['miss']:>6}{total['no_box']:>6}{total['fp']:>6}{rec_all:>8.1%}")

    # ---- 漏检的尺寸分布 ----
    print("\n各类别真值按尺寸分档的命中率：")
    header = "类别".ljust(12) + "".join(b.rjust(12) for b in BIN_LABELS)
    print(header)
    print("-" * len(header))
    size_break = {}
    for c, name in enumerate(names):
        line = f"{name:<12}"
        size_break[name] = {}
        for b in BIN_LABELS:
            ss = size_stat[(c, b)]
            rate = ss["hit"] / ss["gt"] if ss["gt"] else None
            size_break[name][b] = {"gt": ss["gt"], "hit": ss["hit"],
                                   "rate": round(rate, 4) if rate is not None else None}
            line += (f"{ss['gt']}/{ss['hit']}".rjust(12) if ss["gt"] else "-".rjust(12))
        print(line)
    print("（格式：该档真值数/检出数）")

    # ---- 漏检 vs 检出的尺寸中位数 ----
    print("\n漏检目标 vs 检出目标的等效边长中位数：")
    for name in names:
        miss_side = [np.sqrt(r["w"] * r["h"]) for r in rows
                     if r["cls"] == name and r["state"] in ("MISS", "NO_BOX")]
        hit_side = [np.sqrt(r["w"] * r["h"]) for r in rows
                    if r["cls"] == name and r["state"] == "TP"]
        m = f"{np.median(miss_side):.1f}px" if miss_side else "-"
        h_ = f"{np.median(hit_side):.1f}px" if hit_side else "-"
        ratio = (np.median(hit_side) / np.median(miss_side)) if miss_side and hit_side else None
        r_txt = f"（差 {ratio:.1f} 倍）" if ratio else ""
        print(f"  {name:<12} 漏检 {m:>10}   检出 {h_:>10}   {r_txt}")

    # ---- 落盘 ----
    summary = {
        "model": ONNX_PATH.name,
        "split": "test",
        "n_images": len(images),
        "deploy_threshold": DEPLOY_TH,
        "match_iou": MATCH_IOU,
        "per_class": per_class,
        "total": {**total, "recall": round(rec_all, 4)},
        "size_breakdown": size_break,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    with open(OUT_CSV, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("-" * 78)
    print(f"汇总：{OUT_JSON}")
    print(f"明细：{OUT_CSV}（{len(rows)} 行，每行一个真值）")

    # ---- 可选：画图 ----
    if args.draw > 0:
        print(f"\n画图中：挑漏检最多的 {args.draw} 张 ...")
        saved = draw_badcases(rows, img_dir, lbl_dir, args.draw,
                              sess, input_name, names, OUT_FIG)
        for s in saved:
            print(f"  {s}")
        print(f"共 {len(saved)} 张，目录：{OUT_FIG}")


# ============================================================
# 模块八：入口
# ============================================================
if __name__ == "__main__":
    main()