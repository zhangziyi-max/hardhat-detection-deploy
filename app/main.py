# -*- coding: utf-8 -*-
"""main.py —— FastAPI 服务入口"""

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
# noinspection PyUnresolvedReferences
from app.detector import Detector

app = FastAPI(title="Hardhat Detection API", version="0.1.0")

# 进程启动时加载一次，全局复用
detector = Detector()


@app.get("/health")
def health():
    return {"status": "ok", "model_input": str(detector.input_shape)}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="空文件")

    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="无法解码，请确认上传的是图片")

    results = detector.detect(img)
    return {"count": len(results), "detections": results}
