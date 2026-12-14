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
import argparse                   # 命令行参数工具，运行脚本时在命令行传参数，不用改源码
import json                       # 用来读写 json 文件（配置、结果）
import time                       # 计时
import cv2                        # 图像读写
import numpy as np                # 数组运算
import onnxruntime as ort         # ONNX 推理
import yaml                       # 读取 yaml 配置，比如 YOLO 的 data.yaml
from pathlib import Path          # 路径处理，判断文件是否存在、创建文件夹，比字符串路径更安全
import sys                        # 用于把 scripts/ 目录加入模块搜索路径

# ---- 复用 ort_infer.py 的纯工具函数 ----
# letterbox / preprocess / xywh2xyxy / nms 这四个函数与评测口径无关，
# 两个文件里的实现完全一致，统一从 ort_infer 导入，避免维护两份重复代码。
# postprocess 不复用：它按部署口径实现（分类型置信阈值、强制裁剪、无 MAX_DET），
# 与本脚本要求的评估口径（conf=0.001、multi_label、不裁剪、max_det=300）不同。
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ort_infer import letterbox, preprocess, xywh2xyxy, nms   # noqa: E402


# ============================================================
# 模块二：路径与评测口径
# ============================================================
ROOT = Path(__file__).resolve().parent.parent
DATA_CFG = ROOT / "datasets" / "ppe-3cls" / "data.yaml"
ONNX_PATH = ROOT / "results" / "runs" / "baseline_yolo11n" / "weights" / "best.onnx"
PT_JSON = ROOT / "results" / "metrics_pt.json"
OUT_JSON = ROOT / "results" / "metrics_onnx.json"

IMGSZ = 640
CONF = 0.001
# 模型每个候选框会输出一个分数（置信度），代表 “这里存在目标” 的把握。
# 置信阈值：低于这个分数的框直接丢掉，高于的才保留。
# P = Precision（精确率：挑出来的框里面，真正是目标的比例）
# R = Recall（召回率：所有真实目标，被成功检出的比例）
# 我们从小到大扫置信阈值，每一个阈值对应一组 P、R，把点连起来就是 PR 曲线
# 你这里 0.001 设得极低：几乎全部候选框都留下来，方便画出完整 PR 曲线
'''
 AP（Average Precision，平均精度）
就是 PR 曲线下面的面积。一条曲线算出一个 AP，代表这一个类别的检测效果
 mAP（mean Average Precision，平均 AP）
把所有类别的 AP 求平均值。
'''
IOU = 0.6                         # NMS 的 IOU: 同一个类别里面，两个预测框重叠超过 0.6，判定是重复框，NMS 删掉多余的。只用来去重。
IOU_THRESHOLDS = np.linspace(0.5, 0.95, 10)  # 作用：计算 AP /mAP 时，判断「预测框和真值框算不算匹配上」。
'''
- mAP50：固定 IOU=0.5 算各个类 AP，再平均
- mAP50-95：在 IOU 0.5～0.95 一共 10 个门槛分别算 AP，全部取平均，是 COCO 标准指标，更严格。
'''

# ---- 三个口径开关，默认对齐 ultralytics ----
CLIP_BOXES = False       # 预测框超出图片边界时不裁剪，和 YOLO 原生验证逻辑保持一致，保证 mAP 对比公平。
MAX_DET = 300            # 单张图最多保留 300 个检测框。超过的话，只保留置信最高的那些，和 YOLO 验证默认对齐
MULTI_LABEL = True       # 一个候选框，如果多个类别得分都大于置信阈值，全部保留作为独立检测，和 YOLO 验证的多标签模式一致。
# 如果是 False，一个框只取得分最高的那一类。

# 兼容版本判断：
# 新版 NumPy 叫 trapezoid，旧版叫 trapz。
# 这段代码自动选可用的函数，(梯形法求积分)用来算 PR 曲线面积(AP)。
if hasattr(np, "trapezoid"):
    _trapz = np.trapezoid
else:
    _trapz = np.trapz


# ============================================================
# 模块三：后处理
# ============================================================
# 前处理（letterbox / preprocess）与后处理工具（xywh2xyxy / nms）
# 均由 ort_infer.py 提供（见模块一），本文件不再重复定义。
def postprocess(output, ratio, pad, orig_shape):
    """
    (1, 7, 8400) → 原图坐标下的框
    返回 boxes(n,4) xyxy、scores(n,)、cls(n,)
    """
    pred = output[0].transpose(1, 0)
    # output[0] —— 去掉 batch 维
    # transpose(1, 0) —— 行列互换
    # (1, 7, 8400)→(7, 8400)→(8400, 7)，每行一个候选框
    raw_xywh = pred[:, :4]
    cls_scores = pred[:, 4:]
    # pred的有8行(全部候选框的总数)\和7列，前4列是cx, cy, w, h 框的中心点、宽高；后3列是3个类别的分类置信（sigmoid 输出，0～1）

    # ---- 取候选框：两种口径 ----
    '''
    # 区别说明：
    1. PT 原始输出、ONNX 原始输出张量形式一致：8400个候选，4个框坐标 + n类sigmoid分数
    2. 评估后处理（eval_onnx）：对齐 Ultralytics val 多标签规则
        使用 np.where(cls_scores > CONF)，同一候选网格可同时输出多个类别，统一阈值；
        目的：保证 ONNX 算出的 mAP 和 PT 的 val 指标可比，校验导出是否无损。
    3. 部署后处理（ort_infer）：面向业务落地
        使用 argmax，一个候选仅保留最高分一类；支持各类独立阈值；
        目的：输出结果干净，适配业务漏检/误报权衡，不用于计算 mAP。
    '''
    if MULTI_LABEL:
        # 与 val 一致：每个超过阈值的类别分数都算一条独立检测
        anchor_idx, class_ids = np.where(cls_scores > CONF)
        # cls_scores 形状 (8400, 3)：8400 个候选框，3 个类别的分数。
        # np.where(条件) 对二维数组，返回两个索引数组：
        # - anchor_idx：行索引，是第几个候选框
        # - class_ids：列索引，是哪一个类别
        # 只要 cls_scores[i, j] > CONF，就会记录一组 (i, j)。
        # 同一个候选 i，如果类别 0、类别 2 都大于阈值，会生成两条记录，也就是多标签。

        boxes_xywh = raw_xywh[anchor_idx]
        # 根据筛选出来的候选框索引，取出对应的框坐标（cx, cy, w, h）
        # 多标签场景下同一个框会被取出多次，对应不同命中类别

        scores = cls_scores[anchor_idx, class_ids]
        # 取出对应（候选框，类别）位置的置信分数

    else:
        # 只取每行分数最高的那一类
        class_ids = np.argmax(cls_scores, axis=1)
        # 沿着每一行（每个候选框），找到分数最大那一列的下标

        scores = cls_scores[np.arange(len(cls_scores)), class_ids]
        # np.arange(len(cls_scores)) 生成 [0,1,2,...,8399]，就是每一行的行号。
        # 配对：(行号, class_ids 里对应的列号)，取出每个候选框最高分那一类的分数。

        m = scores > CONF     # 筛选置信高于阈值的结果
        boxes_xywh, scores, class_ids = raw_xywh[m], scores[m], class_ids[m]

    # 无检测结果时，返回形状合法的空数组，防止后续报错
    if len(boxes_xywh) == 0:
        return np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=int)

    # ---- 还原到原图坐标：先减 padding，再除以缩放比 ----
    boxes = xywh2xyxy(boxes_xywh)    # ort_infer里面导入的一个函数
    # xywh(cx,cy,w,h) 转 xyxy(x1,y1,x2,y2)
    boxes[:, [0, 2]] -= pad[0]  # 把框的横坐标减掉左右填充偏移，去掉 letterbox 补出来的黑边，还原到原图坐标。
    boxes[:, [1, 3]] -= pad[1]
    boxes /= ratio    # 把框坐标除以缩放比例，换算回原始图片尺寸

    # 是否裁回图内：val 不裁，裁了会抬高边缘目标的高 IoU 匹配率
    if CLIP_BOXES:  # CLIP_BOXES=False 是保留越界坐标原样用于评估算 mAP；
        # .clip() 强行把小于 0 的改成 0、超过图片宽高的改成图片边缘。框这条结果还在，只是坐标被掰到图里面了
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, orig_shape[1])
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, orig_shape[0])

    # ---- 类内 NMS ----
    final = []
    for c in np.unique(class_ids):
        '''
        一张图检出 3 个头盔框、2 个人框。
        class_ids 是跟每一条框绑定的：
        框 1 → 类别 0, 框 2 → 类别 0, 框 3 → 类别 0, 框 4 → 类别 2, 框 5 → 类别 2
        所以 class_ids = [0,0,0,2,2]
        - 这里 0 重复很多次：代表多条框都是头盔
        - np.unique(class_ids) 得到 [0,2]：只拿到有哪几类，不是拿框
        目的：分开一类一类做 NMS，头盔框只和头盔框互相抑制。
        '''
        idx = np.where(class_ids == c)[0]   # 选出类别等于 c 的所有框的下标
        final.extend(idx[nms(boxes[idx], scores[idx], IOU)].tolist())
        '''
        1. boxes[idx]、scores[idx]：取出这一类的框和分数
        2. nms(...)：对同类框做非极大值抑制，返回保留下来的框下标
        3. idx[nms(...)]：转回整张图检测列表里的原始下标
        4. .tolist()：转成普通列表
        5. final.extend(...)：把保留框的全局下标追加进结果列表
        '''
    final = np.array(final, dtype=int)   # 转为numpy整型数组
    boxes, scores, class_ids = boxes[final], scores[final], class_ids[final]
    # 根据NMS保留的下标，筛选出最终检测结果

    # ---- 全局保留分数最高的前 MAX_DET 个（与 val 一致）----
    if MAX_DET and len(boxes) > MAX_DET:   # 如果检测框数量超过最大保留上限
        top = np.argsort(-scores)[:MAX_DET]
        # - np.argsort(-scores)：分数取负排序，得到从高分到低分的索引
        # - [:MAX_DET]：只取前面最多 MAX_DET 个
        boxes, scores, class_ids = boxes[top], scores[top], class_ids[top]
        # 用 top 同步截取框、分数、类别，保留置信最高的一批。
    return boxes, scores, class_ids


# ============================================================
# 模块五：真值读取与匹配
# ============================================================
def load_gt(label_path, w, h):
    """整体功能：读取 YOLO txt 标签，
    把归一化的 class, cx, cy, w, h 转成原图像素 xyxy，
    返回真值框和类别 id。"""
    if not label_path.exists():  # 标签文件不存在，返回空数组：0 个框，配套空类别数组
        return np.zeros((0, 4)), np.zeros(0, dtype=int)
    try:   # 尝试跑里面的代码
        arr = np.loadtxt(label_path, ndmin=2)
        # np.loadtxt：读取文本里的数字，变成 numpy 数组。
        # ndmin=2：强制结果至少是二维，就算只有一行标签，也不会变成一维数组，避免后面索引报错。
    except Exception:       # 只要 try 里面出现任意一种常见错误，就进这一段处理。
        return np.zeros((0, 4)), np.zeros(0, dtype=int)
        # 返回合法空数组：0 个框，配套空类别数组

    if arr.size == 0:  # 数组里面没有任何数字（标签文件存在但是是空文件）。
        return np.zeros((0, 4)), np.zeros(0, dtype=int)

    cls = arr[:, 0].astype(int)  # 取出类别编号，转为整型
    cx, cy, bw, bh = arr[:, 1] * w, arr[:, 2] * h, arr[:, 3] * w, arr[:, 4] * h
    # YOLO 标签里是归一化小数(归一化值 0.5 → 比例，意思在一半位置)，乘原图宽高之后变成像素值。
    # - cx：框中心点的 x 像素坐标
    # - cy：框中心点的 y 像素坐标
    # - bw：框的宽度（像素）
    # - bh：框的高度（像素）

    boxes = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], axis=1)
    # np.stack：把几个一维数组，按新的维度拼在一起。
    # axis=1：按列拼：一行是一个框 [x1,y1,x2,y2]，结果形状 (N,4)
    # cx - bw / 2 → x1 左上角横坐标
    return boxes, cls


def box_iou(a, b):
    """用来批量计算两组框两两之间的交并比 IoU"""
    if len(a) == 0 or len(b) == 0:
        # 如果预测框 a 为空 或者 真值框 b 为空
        # 直接返回形状匹配的全 0 矩阵，避免后面计算 IoU 报错。
        return np.zeros((len(a), len(b)), dtype=np.float32)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    '''
    - 预测框 a 一共 2 个框（n=2）
    框 0：[10,10,100,100]
    框 1：[20,20,120,120]
    a[:, :2]（左上角）→ [[10,10], [20,20]]，shape = (2, 2)
    - 真值框 b 一共 3 个框（m=3）
    gt0：[5,5,90,90]
    gt1：[30,30,110,110]
    gt2：[60,60,150,150]
    b[:, :2]（左上角）→ [[5,5], [30,30], [60,60]]，shape = (3, 2)
    加 None
    a[:, None, :2] → shape (2, 1, 2)
        [[[10,10]],
         [[20,20]]]
    b[None, :, :2] → shape (1, 3, 2)
        [[[5,5], [30,30], [60,60]]]
    不加 None：只能按顺序一对一；加 None 之后：每个预测框挨个跟所有真值框全部比对一遍
    numpy 广播自动展开，最后得到 (2, 3, 2)
    lt[i][j] 就是：第 i 个预测框 和 第 j 个真值框 的交集左上角。
    rb[i][j] 就是：第 i 个预测框 和 第 j 个真值框 的交集右下角。
    '''
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(rb - lt, 0, None)  # rb - lt：算出交集的宽、高。
    # np.clip(数值数组, 下限, 上限)：
    # 把所有数字限制在你指定范围里面：
    # - 比下限小 → 改成下限
    # - 比上限大 → 改成上限
    # - 在中间 → 保持原样
    inter = wh[..., 0] * wh[..., 1]
    # wh 的形状是 `(n, m, 2)：
    # - 第三维第 0 个：交集宽度
    # - 第三维第 1 个：交集高度
    # ... 代表前面所有维度不变，不用写 [:, :]
    # wh[..., 0]：取出全部交集的宽
    area_a = np.clip(a[:, 2] - a[:, 0], 0, None) * np.clip(a[:, 3] - a[:, 1], 0, None)
    # 框是 [x1, y1, x2, y2]
    # - a[:,2] - a[:,0]：x2 - x1，框的宽度
    # - a[:,3] - a[:,1]：y2 - y1，框的高度
    # - np.clip(...,0,None)：防止坐标异常出现负数，负的面积强制变成 0
    # 上面是预测框面积，下面是真值框的面积
    area_b = np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)
    # IoU 公式：交 / (A面积 + B面积 − 交)

def match_one_image(pred_boxes, pred_scores, gt_boxes, iou_thr):
    """高分预测框优先抢真值框；一个真值框最多只能匹配给一个预测框。"""
    order = np.argsort(-pred_scores)   # 按置信从高到低排序，得到索引
    pb = pred_boxes[order]  # 预测框按高分到低分重排
    tp = np.zeros(len(pb), dtype=bool)
    # 先假设：所有预测框都没有匹配到真值框。即真正例=0，全部是 False
    if len(gt_boxes) == 0:  # 如果当前图片没有真值框
        return tp, pred_scores[order] # 返回：真正例=0、从高到低排序后的置信分数

    ious = box_iou(pb, gt_boxes) # 上面定义的函数(计算IoU)
    matched = np.zeros(len(gt_boxes), dtype=bool) # 记录该真值框是否已经被预测框匹配上，初始全部未匹配
    for i in range(len(pb)):
        j = int(np.argmax(ious[i])) # 遍历每一个预测框，找到和它IoU最大的真值框下标 j
        # ious[i] = [0.1, 0.7, 0.3]
        # 最大的数是 0.7，它在第 1 号位置
        if ious[i, j] >= iou_thr and not matched[j]:
            # 这个预测框和这个真值框的 IoU，大于等于设定阈值，重叠够多。
            # 并且not matched[j] 这个真值框还没有被别的预测框抢走、还没匹配过。
            tp[i] = True
            matched[j] = True
    return tp, pred_scores[order]


def compute_ap(recall, precision):
    """根据召回率、精确率曲线，算出 AP（平均精度），和 COCO / ultralytics的计算方式对齐。"""
    mrec = np.concatenate(([0.0], recall, [1.0]))
    # 召回率前后补边界点 0 和 1，方便后面插值、积分计算AP
    # 为什么要补：
    # 算 PR 曲线、积分求 AP 的时候，曲线起点要从召回 0 开始，终点到召回 1。
    # 补上这两个端点，计算面积才是完整、规范的，和 COCO 官方计算方式保持一致。
    '''
    - Precision（精确率）：你预测出来的框里，有多少是真的对的。
    Precision = TP / (TP + FP)
    - Recall（召回率）：图片里面真实存在的目标，被你找出了多少。
    Recall = TP / (TP + FN)
    你把预测框按置信从高到低，依次拿出来统计，就会得到一串一一对应的 (recall, precision)，连起来就是 PR 曲线
    AP（Average Precision，平均精度） = PR 曲线下面的面积。
    '''
    mpre = np.concatenate(([1.0], precision, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    '''
    1. np.flip(mpre)：把数组反过来，变成倒着的列表
    2. np.maximum.accumulate：从左往右，一直保留到当前为止最大的值
    3. 再 np.flip 翻转回去
    效果：
    把 “先降、中途又反弹升高” 的毛刺抹平。
    上面例子 [0.9,0.6,0.8,0.5]，处理之后变成 [0.9,0.8,0.8,0.5]。
    为什么要这样：
    AP 是 PR 曲线下方的面积，COCO 标准要求使用这条单调不上升的包络线来积分。
    '''
    x = np.linspace(0, 1, 101) # 在 0 ~ 1 之间，均匀取出 101 个数字。
    return float(_trapz(np.interp(x, mrec, mpre), x))
    # 1. np.interp(x, mrec, mpre)
    # 这一句：在这 101 个召回位置上，插出对应的精确率。得到一条平滑、标准的 PR 曲线。
    # 2. _trapz(..., x)
    # 梯形积分法：算出这条曲线下面的面积。这个面积就是 AP。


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
