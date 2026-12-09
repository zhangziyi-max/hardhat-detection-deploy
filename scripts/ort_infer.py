# -*- coding: utf-8 -*-
"""
ort_infer.py —— 用 ONNX Runtime 做推理，手写前处理和后处理

这是“部署落地”的核心：
不依赖 ultralytics，只看懂 ONNX 怎么吃数据、吐数据。
"""

# ============================================================
# 模块一：导入依赖
# ============================================================
import os                            # 读环境变量（模型路径可注入）
import time                          # 计时
import cv2                           # 图像读写、缩放、画框
import numpy as np                   # 数组运算
import onnxruntime as ort            # ONNX 推理引擎
from pathlib import Path             # 路径工具


# ============================================================
# 模块二：配置常量
# ============================================================
ROOT = Path(__file__).resolve().parent.parent
# 模型路径优先级：环境变量 MODEL_PATH > models/best.onnx > 训练输出目录（兼容旧路径）
_env_model = os.getenv("MODEL_PATH")
if _env_model:
    ONNX_PATH = Path(_env_model)
elif (ROOT / "models" / "best.onnx").exists():
    ONNX_PATH = ROOT / "models" / "best.onnx"
else:
    ONNX_PATH = ROOT / "results" / "runs" / "baseline_yolo11n" / "weights" / "best.onnx"

SAMPLE_DIR = ROOT / "samples"                    # 待推理图片目录
OUT_DIR = ROOT / "results" / "ort_output"        # 结果图输出目录

NAMES = ["helmet", "no_helmet", "person"]        # 类别名，顺序必须和训练时一致
INPUT_SIZE = 640                                 # 模型固定输入边长
IOU_TH = 0.45                                    # NMS 的 IoU 阈值

# 按类别设置不同置信度阈值（关键设计）
# no_helmet 漏检代价远高于误报，所以阈值压低，宁可多报
CONF_TH = {
    "helmet": 0.25,
    "no_helmet": 0.15,
    "person": 0.25,
}

# 各类别画框颜色（BGR）：戴帽绿、没戴帽红、人蓝
COLORS = {
    "helmet": (0, 200, 0),
    "no_helmet": (0, 0, 255),
    "person": (255, 128, 0),
}


# ============================================================
# 模块三：前处理
# ============================================================
def letterbox(img, new_size=INPUT_SIZE, color=(114, 114, 114)):
    """
    等比缩放 + 灰边填充，把任意尺寸图片变成 new_size × new_size
    返回：处理后的图、缩放比例、左上角填充量
    为什么要这么做：直接拉伸会让目标变形，框的位置也会错
    """
    h, w = img.shape[:2]                                  # 原图高、宽
    r = min(new_size / h, new_size / w)                   # 取较小的缩放比，保证整图放得下
    new_w, new_h = int(round(w * r)), int(round(h * r))   # 缩放后的真实宽高
    dw = (new_size - new_w) / 2                           # 左右各需补多少
    dh = (new_size - new_h) / 2                           # 上下各需补多少

    img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)  # 缩放

    # 上下左右填充像素数（取整误差一边多一边少，用 ±0.1 平衡）
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right,
                             cv2.BORDER_CONSTANT, value=color)             # 补灰边

    return img, r, (left, top)


def preprocess(img):
    """
    完整前处理：letterbox → BGR转RGB → 归一化 → HWC转CHW → 加 batch 维
    返回：模型输入张量、缩放比例、填充偏移
    """
    padded, r, (pad_x, pad_y) = letterbox(img)            # 等比缩放 + 补边
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)         # OpenCV 读的是 BGR，模型要 RGB
    x = rgb.astype(np.float32) / 255.0                    # 归一化到 0~1
    x = np.transpose(x, (2, 0, 1))                        # HWC → CHW，通道提前
    x = np.expand_dims(x, 0)                              # 加 batch 维：(1,3,640,640)
    x = np.ascontiguousarray(x)                           # 内存连续，ORT 要求
    return x, r, (pad_x, pad_y)


# ============================================================
# 模块四：后处理
# ============================================================
def xywh2xyxy(boxes):
    """中心点+宽高 → 左上角+右下角，NMS 需要这种格式"""
    out = np.empty_like(boxes)
    out[:, 0] = boxes[:, 0] - boxes[:, 2] / 2   # 左上 x
    out[:, 1] = boxes[:, 1] - boxes[:, 3] / 2   # 左上 y
    out[:, 2] = boxes[:, 0] + boxes[:, 2] / 2   # 右下 x
    out[:, 3] = boxes[:, 1] + boxes[:, 3] / 2   # 右下 y
    return out


def nms(boxes, scores, iou_thres):
    """
    标准非极大值抑制，返回保留下来的下标
    原理：按分数从高到低，逐个保留，把和它重叠过多的框删掉
    """
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1).clip(0) * (y2 - y1).clip(0)      # 每个框面积
    order = scores.argsort()[::-1]                     # 分数从高到低的下标
    keep = []                                          # 保留的下标

    while order.size > 0:
        i = order[0]                                   # 当前分数最高的
        keep.append(i)                                 # 保留它
        if order.size == 1:
            break

        # 算它和剩下所有框的交集区域
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = (xx2 - xx1).clip(0)
        h = (yy2 - yy1).clip(0)
        inter = w * h                                  # 交集面积

        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)  # 交并比
        inds = np.where(iou <= iou_thres)[0]           # 保留重叠不高的
        order = order[inds + 1]                        # 继续下一轮

    return np.array(keep, dtype=int)


def postprocess(output, ratio, pad, orig_shape):
    """
    把模型原始输出 (1, 7, 8400) 解成最终的框
    返回：boxes(n,4) 原图坐标、scores(n,)、class_ids(n,)
    """
    pred = output[0]                    # 去掉 batch 维 → (7, 8400)
    pred = pred.transpose(1, 0)         # 转成 (8400, 7)，每行一个候选框

    boxes_xywh = pred[:, :4]            # 前 4 列：cx, cy, w, h
    cls_scores = pred[:, 4:]            # 后 3 列：各类别得分

    class_ids = np.argmax(cls_scores, axis=1)                    # 每行取分数最高类
    scores = cls_scores[np.arange(len(cls_scores)), class_ids]   # 对应分数

    # 按类别各自的阈值过滤（这里就是 no_helmet 降阈值的落地点）
    ths = np.array([CONF_TH[NAMES[c]] for c in class_ids])
    keep = scores > ths
    boxes_xywh = boxes_xywh[keep]
    scores = scores[keep]
    class_ids = class_ids[keep]

    if len(boxes_xywh) == 0:            # 一个都没检出，返回空
        return np.zeros((0, 4)), np.zeros((0,)), np.zeros((0,), dtype=int)

    boxes = xywh2xyxy(boxes_xywh)       # 转成 xyxy

    # 还原到原图坐标：先减 padding，再除以缩放比
    boxes[:, [0, 2]] -= pad[0]
    boxes[:, [1, 3]] -= pad[1]
    boxes /= ratio
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, orig_shape[1])   # 限制在图像宽内
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, orig_shape[0])   # 限制在图像高内

    # 按类别分别做 NMS，避免不同类别互相压制
    final_idx = []
    for c in np.unique(class_ids):
        idx = np.where(class_ids == c)[0]          # 该类别的所有框
        keep_c = nms(boxes[idx], scores[idx], IOU_TH)   # 只在类内做 NMS
        final_idx.extend(idx[keep_c].tolist())

    final_idx = np.array(final_idx, dtype=int)
    return boxes[final_idx], scores[final_idx], class_ids[final_idx]


# ============================================================
# 模块五：可视化
# ============================================================
def draw(img, boxes, scores, class_ids):
    """在图上画框和标签，返回画好的图"""
    for box, score, cid in zip(boxes, scores, class_ids):
        x1, y1, x2, y2 = map(int, box)                    # 坐标转整数
        name = NAMES[cid]                                 # 类别名
        color = COLORS[name]                              # 对应颜色
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)  # 画框
        label = f"{name} {score:.2f}"                     # 标签文字
        cv2.putText(img, label, (x1, max(y1 - 6, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)  # 画文字
    return img


# ============================================================
# 模块六：主函数
# ============================================================
def main():
    # 模型文件不存在直接报错，别静默失败
    if not ONNX_PATH.exists():
        raise FileNotFoundError(f"找不到 ONNX：{ONNX_PATH}\n请先跑 export_onnx.py")

    OUT_DIR.mkdir(parents=True, exist_ok=True)     # 确保输出目录存在

    # 创建 ORT 推理会话
    # 这里显式指定 CPU，因为之前查过当前环境没有 GPU 版 provider
    sess = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name         # 输入张量名字，通常是 "images"

    # 打印模型输入输出形状，方便核对
    print(f"输入: {sess.get_inputs()[0].shape}")
    print(f"输出: {sess.get_outputs()[0].shape}")
    print("-" * 55)

    total = 0                                      # 处理张数
    for p in sorted(SAMPLE_DIR.glob("*.jpg")):
        img = cv2.imread(str(p))                   # 读图
        if img is None:                            # 读失败跳过
            continue

        x, ratio, pad = preprocess(img)            # 前处理

        t0 = time.perf_counter()                   # 开始计时
        output = sess.run(None, {input_name: x})[0]  # 推理
        cost = (time.perf_counter() - t0) * 1000   # 转毫秒

        boxes, scores, class_ids = postprocess(output, ratio, pad, img.shape[:2])
        vis = draw(img.copy(), boxes, scores, class_ids)

        out_path = OUT_DIR / p.name                # 输出文件路径
        cv2.imwrite(str(out_path), vis)            # 保存

        # 统计各类数量，方便肉眼看结果
        cnt = {n: int((class_ids == i).sum()) for i, n in enumerate(NAMES)}
        print(f"{p.name}  共{len(boxes)}个  "
              f"帽{cnt['helmet']}/无帽{cnt['no_helmet']}/人{cnt['person']}  "
              f"{cost:.1f} ms")
        total += 1

    print("-" * 55)
    print(f"处理完成，共 {total} 张，结果在：{OUT_DIR}")


# ============================================================
# 模块七：程序入口
# ============================================================
if __name__ == "__main__":
    main()
