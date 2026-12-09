# -*- coding: utf-8 -*-
"""
train.py —— 安全帽检测基线训练脚本
项目：hardhat-detection-deploy
模型：YOLO11n
数据：datasets/ppe-3cls（3 类：helmet / no_helmet / person）
"""

# ============================================================
# 模块一：导入依赖
# ============================================================
from pathlib import Path          # 路径工具，拼接路径比字符串相加安全
from ultralytics import YOLO      # 官方库，建模、训练、验证都在里面


# ============================================================
# 模块二：路径常量
# 全部从“项目根目录”推导，不写死绝对路径，项目搬走代码也不用改
# ============================================================
# __file__    当前 py 文件的路径
# .resolve()  转绝对路径，消掉 .. 这类相对符号
# .parent     取上一级
# 本文件在 <项目根>/scripts/train.py，向上两级正好是项目根
ROOT = Path(__file__).resolve().parent.parent

DATA_CFG    = ROOT / "datasets" / "ppe-3cls" / "data.yaml"   # 数据集配置
WEIGHTS_DIR = ROOT / "weights"                                # 预训练权重目录
RUNS_DIR    = ROOT / "results" / "runs"                       # 训练输出目录


# ============================================================
# 模块三：训练主函数
# ============================================================
def main():
    # 确保 weights 目录存在，已存在也不报错
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)

    # 加载 YOLO11n 预训练模型
    # 首次运行会自动下载 yolo11n.pt 到 weights/ 下（约 5.4MB）
    # 之后直接读本地文件，不再重复下载
    model = YOLO(str(WEIGHTS_DIR / "yolo11n.pt"))

    # 开始训练
    model.train(
        data=str(DATA_CFG),          # 数据集配置文件的绝对路径
        epochs=100,                  # 训练总轮数（试跑时先改 2）
        imgsz=640,                   # 输入尺寸，长边缩放到 640
        batch=4,                     # 每批 4 张，4GB 显存的保守值
        device=0,                    # 用第 0 块 GPU；显存不足就改 "cpu"
        workers=0,                   # Windows 下必须 0，否则数据加载易卡死
        optimizer="AdamW",           # 优化器
        lr0=0.002,                   # 初始学习率
        seed=0,                      # 随机种子，保证可复现
        pretrained=True,             # 用预训练权重初始化
        val=True,                    # 每轮结束在验证集上算指标
        plots=True,                  # 保存曲线、混淆矩阵等图
        project=str(RUNS_DIR),       # 结果保存根目录
        name="baseline_yolo11n",     # 本次实验子目录名
        exist_ok=True,               # 同名目录已存在就复用，不报错
        verbose=True,                # 打印详细日志
    )


# ============================================================
# 模块四：程序入口
# 只有直接运行才执行 main()，被 import 时不会自动训练
# ============================================================
if __name__ == "__main__":
    main()
