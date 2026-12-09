# -*- coding: utf-8 -*-
"""
export_onnx.py —— 把训练好的 best.pt 导出成 ONNX

导出后得到 best.onnx，供后面的 ONNX Runtime 推理使用。
"""

# ============================================================
# 模块一：导入依赖
# ============================================================
from pathlib import Path          # 路径工具
from ultralytics import YOLO      # 提供模型加载和导出能力


# ============================================================
# 模块二：路径常量
# 全部从项目根目录推导，不写死绝对路径
# ============================================================
ROOT = Path(__file__).resolve().parent.parent      # 项目根目录（本脚本文件的上两级父目录）
BEST_PT = ROOT / "results" / "runs" / "baseline_yolo11n" / "weights" / "best.pt"   # 训练产出的权重


# ============================================================
# 模块三：导出主函数
# ============================================================
def main():
    # 权重不存在就没法导出，提前拦住，给出明确提示
    if not BEST_PT.exists():
        raise FileNotFoundError(f"找不到权重文件：{BEST_PT}\n请先把 train.py 跑完")

    print(f"待导出的权重：{BEST_PT}")

    # 加载训练好的权重
    model = YOLO(str(BEST_PT))

    # 执行导出，返回生成的文件路径
    onnx_path = model.export(
        format="onnx",       # 目标格式：ONNX
        imgsz=640,           # 固定输入尺寸，静态图必须是固定值
        opset=12,            # ONNX 算子集版本，12 的兼容性最好
        simplify=True,       # 用 onnxsim 化简计算图，推理更快
        dynamic=False,       # 不做动态 batch/尺寸，静态图对 ORT 更友好
        device=0,            # 用 GPU 执行导出
    )

    print("=" * 55)
    print(f"导出完成：{onnx_path}")
    print("=" * 55)

    # 顺便校验一下文件确实生成了，以及大小是否正常
    p = Path(onnx_path)
    if p.exists():
        print(f"文件大小：{p.stat().st_size / 1024 / 1024:.2f} MB")
        print(f"文件位置：{p}")
    else:
        print("警告：导出函数返回了路径，但文件不存在，请检查")


# ============================================================
# 模块四：程序入口
# 只有直接运行才执行 main()，被 import 时不会自动导出
# ============================================================
if __name__ == "__main__":
    main()
