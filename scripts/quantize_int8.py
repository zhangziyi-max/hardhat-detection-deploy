# -*- coding: utf-8 -*-
"""
quantize_int8.py —— 把 FP32 的 ONNX 量化成 INT8

为什么要做：
INT8 把权重和激活从 32 位降到 8 位，模型体积约降 3~4 倍，CPU 上通常快 2~3 倍。
代价是精度损失，而这个项目要回答的核心问题是：
掉了多少点、掉在哪一类、能不能救回来。

两种量化格式，各跑一遍做对比：
  QDQ       —— 显式插入量化/反量化节点，通用性好，各种 EP 都认
  QOperator —— 把量化折进算子本身，CPU EP 上通常更快

关键纪律：
校准集必须用训练集图片，绝不能用 test 集。
用 test 集校准等于拿考卷当练习题，指标会虚高，这是不可接受的错误。
"""

# ============================================================
# 模块一：导入
# ============================================================
import argparse
import sys
import cv2
import yaml
import onnx
import onnxruntime as ort
from onnx import version_converter
from pathlib import Path
from onnxruntime.quantization import (
    quantize_static, CalibrationDataReader, QuantType, QuantFormat,
)

# 复用部署链路的前处理，保证校准输入与实际推理完全一致
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ort_infer as R


# ============================================================
# 模块二：配置
# ============================================================
ROOT = Path(__file__).resolve().parent.parent
DATA_CFG = ROOT / "datasets" / "ppe-3cls" / "data.yaml"
WEIGHTS_DIR = ROOT / "results" / "runs" / "baseline_yolo11n" / "weights"
ONNX_FP32 = WEIGHTS_DIR / "best.onnx"

N_CALIB = 100        # 校准图片数量。太少统计不准，太多没必要，100~300 是常用区间

HEAD_PREFIX = "/model.23"   # 检测头在 ONNX 图里的统一前缀，量化时要整段排除


# ============================================================
# 模块三：校准数据读取器
# ============================================================
class CalibReader(CalibrationDataReader):
    """
    onnxruntime 量化时要一批真实输入来统计激活值的分布范围，
    据此确定缩放系数和零点。

    它每次调用 get_next() 要返回一个 dict：{输入名: ndarray}
    返回 None 表示校准数据用完。
    """

    def __init__(self, files, input_name):
        self.files = list(files)
        self.input_name = input_name
        self.i = 0

    def get_next(self):
        # 跳过读图失败的，直到取到一张有效图或耗尽
        while self.i < len(self.files):
            p = self.files[self.i]
            self.i += 1
            img = cv2.imread(str(p))
            if img is None:
                continue
            x, _, _ = R.preprocess(img)          # 与部署同一套前处理
            return {self.input_name: x}
        return None


# ============================================================
# 模块四：取校准图片
# ============================================================
def pick_calib_images(n):
    """从训练集取图，等间隔抽样，避免只落到同一段连续帧上"""
    cfg = yaml.safe_load(DATA_CFG.read_text(encoding="utf-8"))
    train_dir = Path(cfg["path"]) / cfg["train"]
    files = sorted([p for p in train_dir.iterdir()
                    if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
    if not files:
        raise FileNotFoundError(f"{train_dir} 下没有图片")

    step = max(1, len(files) // n)
    return files[::step][:n]


# ============================================================
# 模块五：算子集升级
# ============================================================
def ensure_opset13(src, tmp):
    """
    把模型升到 opset 13 再做量化。

    为什么必须升：
    per-channel 量化会给 DequantizeLinear 加 axis 属性，
    而 axis 是 opset 13 才引入的。原模型是 opset 12 导出的，
    直接量化会得到 ORT 拒绝加载的非法图：
        Unrecognized attribute: axis for operator DequantizeLinear

    版本转换只是图改写，语义等价，不影响精度，也不改动原模型。
    """
    m = onnx.load(str(src))
    cur = m.opset_import[0].version
    if cur >= 13:
        print(f"算子集已是 opset {cur}，无需升级")
        return src

    try:
        m = version_converter.convert_version(m, 13)
    except Exception as e:
        raise RuntimeError(
            f"算子集从 {cur} 升到 13 失败：{e}\n"
            f"解决办法：把 export_onnx.py 里的 opset 改成 13 重新导出"
        ) from e

    onnx.save(m, str(tmp))
    print(f"算子集 opset {cur} → 13（量化需要，仅本流程使用，不改动原模型）")
    return tmp


# ============================================================
# 模块五之二：挑出要排除的节点
# ============================================================
def pick_exclude_nodes(model_path):
    """
    挑出必须排除在量化之外的节点，分两类。

    一、产出图输出的节点
    YOLO 的输出 (1, 7, 8400) 里，前 4 通道是框坐标（0~640 像素），
    后 3 通道是 sigmoid 后的分数（0~1），两者从同一个 Concat 出来。
    量化器只给这个张量算一套缩放参数：刻度 = 640/255 ≈ 2.51，
    0.95 分除以 2.51 得 0.38，四舍五入成 0 —— 分数全部失效，mAP 直接归零。

    二、整个检测头（/model.23/）
    头的 DFL 分支是 Softmax → Conv → Slice → Add/Div 这种细粒度数值运算，
    对量化极敏感。实测只排除输出节点时，mAP50 掉 8 个点、mAP50-95 掉 17 个点，
    框回归明显被打伤。把头整体留在浮点，主干和颈部照常量化，
    头本身的算力占比很小，速度收益基本不损失。
    """
    m = onnx.load(str(model_path))
    out_names = {o.name for o in m.graph.output}

    names = []
    for n in m.graph.node:
        is_output_node = any(o in out_names for o in n.output)
        is_head = n.name.startswith(HEAD_PREFIX)
        if is_output_node or is_head:
            names.append(n.name)
    return names


# ============================================================
# 模块六：主函数
# ============================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--format", choices=["qdq", "qoperator"], default="qdq",
                        help="量化格式：qdq 通用，qoperator 在 CPU 上通常更快")
    parser.add_argument("--n", type=int, default=N_CALIB, help="校准图片数")
    args = parser.parse_args()

    if not ONNX_FP32.exists():
        raise FileNotFoundError(f"找不到 {ONNX_FP32}\n请先跑 export_onnx.py")

    out_path = WEIGHTS_DIR / f"best_int8_{args.format}.onnx"
    tmp_path = WEIGHTS_DIR / "_best_opset13_tmp.onnx"

    # ---- 读原模型的输入名，喂给校准器 ----
    sess = ort.InferenceSession(str(ONNX_FP32), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    print(f"原模型输入：{input_name}  {sess.get_inputs()[0].shape}")

    # ---- 准备校准集 ----
    files = pick_calib_images(args.n)
    print(f"校准图片：{len(files)} 张（来自 train 集，不用 test）")

    # ---- 升级算子集：per-channel 量化依赖 opset 13 的 axis 属性 ----
    quant_src = ensure_opset13(ONNX_FP32, tmp_path)

    # ---- 排除输出节点和整个检测头 ----
    exclude = pick_exclude_nodes(quant_src)
    if exclude:
        print(f"排除节点数：{len(exclude)}（输出节点 + 检测头 {HEAD_PREFIX}）")
    else:
        print("警告：没找到要排除的节点，分数可能被量化压塌")

    # ---- 执行静态量化 ----
    fmt = QuantFormat.QDQ if args.format == "qdq" else QuantFormat.QOperator
    print(f"量化格式：{args.format}（{fmt.name}）")

    quantize_static(
        model_input=str(quant_src),
        model_output=str(out_path),
        calibration_data_reader=CalibReader(files, input_name),
        quant_format=fmt,
        per_channel=True,                    # 逐通道量化，精度优于逐张量
        activation_type=QuantType.QUInt8,    # 激活无符号 8 位
        weight_type=QuantType.QInt8,         # 权重有符号 8 位
        nodes_to_exclude=exclude,            # 输出 Concat 不量化
        extra_options={"ActivationSymmetric": False, "WeightSymmetric": True},
    )

    # ---- 立刻验证产物能加载，别等下游才报错 ----
    try:
        s = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
        print(f"加载校验通过：输入 {s.get_inputs()[0].shape} → "
              f"输出 {s.get_outputs()[0].shape}")
    except Exception as e:
        raise RuntimeError(f"量化产物无法加载：{e}") from e

    # ---- 清理临时文件 ----
    if quant_src == tmp_path and tmp_path.exists():
        tmp_path.unlink()

    # ---- 报告体积 ----
    fp32_mb = ONNX_FP32.stat().st_size / 1024 / 1024
    int8_mb = out_path.stat().st_size / 1024 / 1024
    print("=" * 60)
    print(f"FP32：{fp32_mb:.2f} MB")
    print(f"INT8：{int8_mb:.2f} MB  （压缩 {fp32_mb / int8_mb:.2f} 倍）")
    print(f"输出：{out_path}")
    print("=" * 60)
    print("下一步，用同一把尺子量精度：")
    print(f'  python scripts/eval_onnx.py --onnx "{out_path}" '
          f'--out "{ROOT / "results" / ("metrics_int8_" + args.format + ".json")}"')


# ============================================================
# 模块七：入口
# ============================================================
if __name__ == "__main__":
    main()