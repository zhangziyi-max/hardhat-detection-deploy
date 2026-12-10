# -*- coding: utf-8 -*-
"""
detector.py —— 把 scripts/ort_infer.py 的纯函数包成可复用的推理类

只做一件事：BGR 数组进，检测结果出。不碰磁盘，不 print。
"""

# ============================================================
# 模块一：导入
# ============================================================
import os
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

# 让 app/ 能 import 到 scripts/ 下的模块
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from ort_infer import preprocess, postprocess, NAMES   # noqa: E402


# ============================================================
# 模块二：推理类
# ============================================================
class Detector:
    """封装 ORT 会话，提供 detect(img) 接口"""

    def __init__(self, model_path=None):
        # 优先级：显式传参 > 环境变量 > models/best.onnx
        path = model_path or os.getenv("MODEL_PATH") or (ROOT / "models" / "best.onnx")
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"找不到 ONNX 模型：{path}")

        self.names = NAMES
        # 会话只建一次，进程启动时完成，后续复用
        self.sess = ort.InferenceSession(
            str(path), providers=["CPUExecutionProvider"]
        )
        self.input_name = self.sess.get_inputs()[0].name
        self.input_shape = self.sess.get_inputs()[0].shape

    def detect(self, img):
        """
        输入：BGR 顺序的 ndarray（cv2.imread 或 cv2.imdecode 的结果）
        输出：list[dict]，每项 {"cls": 类别名, "conf": 置信度, "bbox": [x1,y1,x2,y2]}
        """
        if img is None:
            raise ValueError("输入图像为空")
        if img.ndim != 3 or img.shape[2] != 3:
            raise ValueError(f"需要 HxWx3 的 BGR 图像，收到 {img.shape}")

        h, w = img.shape[:2]

        # 三步：前处理 → 推理 → 后处理
        x, ratio, pad = preprocess(img)
        output = self.sess.run(None, {self.input_name: x})[0]
        boxes, scores, class_ids = postprocess(output, ratio, pad, (h, w))

        # 整理成可序列化的格式（numpy 类型不能直接转 JSON）
        return [
            {
                "cls": self.names[int(c)],
                "conf": round(float(s), 4),
                "bbox": [round(float(v), 1) for v in b],
            }
            for b, s, c in zip(boxes, scores, class_ids)
        ]
