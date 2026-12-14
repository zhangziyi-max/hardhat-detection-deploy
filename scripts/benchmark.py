# -*- coding: utf-8 -*-
"""
benchmark.py —— 三段拆分计时 + 多后端精度/速度对比

为什么要重写：
  1. 原版拿 model.predict() 对 sess.run() 比，一边含前后处理一边是纯网络，不公平
  2. 同一段推理代码两次跑出 147.8ms 和 27.9ms，单次测量完全不可信

现在的做法：
  - 把推理拆成 预处理 / 网络 / 后处理 三段，分别计时
  - 预热 10 次后正式测 50 次，用中位数和 P90，不用平均值（会被偶发抖动拉偏）
  - 固定 ORT 线程数，把线程数和环境一起写进结果，保证可比可复现
"""

# ============================================================
# 模块一：导入
# ============================================================
import csv                          # 读写 csv 表格，用来保存 benchmark 的测速、指标结果
import os                           # 操作系统接口；可以读 CPU 核心数量、文件是否存在等。
import platform                     # 获取系统、处理器信息，用来记录测试环境，保证实验可复现
import time                         # 获取时间戳，用来测推理耗时。
import cv2                          # 读取图片、预处理图像（BGR、resize 等）
import numpy as np                  # 数值数组；图像、张量、统计计算都靠它。
import onnxruntime as ort           # 一个专门跑 .onnx 模型的推理引擎；ONNX 运行时；加载 .onnx 模型跑推理，部署常用
import torch                        # 加载 pt 模型、控制 GPU、同步 cuda 时间，和 onnx 做对照测速。
from pathlib import Path            # 面向对象的路径工具，跨 Windows / Linux，比 os.path 更好用。
from ultralytics import YOLO        # YOLO 官方 SDK，一行加载预训练 / 自己训练好的 .pt 权重、预测、导出模型

# 复用部署链路里的前后处理，保证测的就是真实部署代码
import sys                          # sys 用来和 Python 解释器、运行环境交互
sys.path.insert(0, str(Path(__file__).resolve().parent))
# 这一行就是专门保障 import ort_infer as R 能找到同目录下你自己写的 ort_infer.py，把它当成模块导入。
import ort_infer as R               # 自己封装好的上层推理脚本。


# ============================================================
# 模块二：配置
# ============================================================
ROOT = Path(__file__).resolve().parent.parent
BEST_PT = ROOT / "results" / "runs" / "baseline_yolo11n" / "weights" / "best.pt"
BEST_ONNX = ROOT / "results" / "runs" / "baseline_yolo11n" / "weights" / "best.onnx"
SAMPLE_DIR = ROOT / "samples"
OUT_CSV = ROOT / "results" / "benchmark.csv"

IMG_SIZE = 640
WARMUP = 10            # 预热次数：不计入统计，用来摊掉初始化/内存分配/CUDA 上下文
REPEAT = 50            # 正式测量次数
# 预热 + 多次重复 + 固定线程，是为了测速稳定、结果可以复现，避免偶然波动。
# 预热和测速的次数，都是模型推理的次数，模型参数不会改动，目的是采集稳定的推理时延，评估模型推理速度。
# 推理次数指的是调用一次模型前向的次数，不是图片张数；只有 batch=1 的时候，两者才刚好相等。

INTRA_THREADS = 4      # 固定 ORT推理 线程数，不固定结果没法复现
# CPU 线程干的活：读图、预处理、数据增强、NMS、后处理、多数据加载、ONNX Runtime CPU 推理计算。
# intra_op_num_threads 管的是"单个算子内部"的并行，比如一个大卷积拆成几块同时算。

TORCH_THREADS = 4      # 固定 PyTorch 线程数，必须和 INTRA_THREADS 取同一个值
# 为什么必须对齐：PyTorch 默认会吃掉全部物理核（6 核 12 线程），
# 只给 ORT 设 4 线程、PyTorch 保持默认，比出来的就是"4 线程 vs 全核"，
# 那是线程数差异，不是推理引擎差异，结论没有意义。
# 之前这行缺失，导致纯网络比端到端还慢——端到端含预处理+网络+后处理，
# 不可能比只跑网络更省时间，这个自相矛盾就说明线程条件不对等。


# ============================================================
# 模块三：统计工具
# ============================================================
def stats(times):
    """输入每次耗时（ms），返回 中位数 / P90 / 均值"""
    a = np.array(times, dtype=np.float64)
    return float(np.median(a)), float(np.percentile(a, 90)), float(a.mean())
    # np.median(a) —— 中位数(把所有耗时从小到大排好，取正中间那一个)
    # np.percentile(a, 90) —— P90 是分位线,工程部署很看重 P90，代表大部分请求都能满足的延迟上限，评估卡顿情况
    # a.mean() —— 平均值


# ============================================================
# 模块四：PyTorch —— 纯网络前向
# ============================================================
def bench_pt_network(device, img):
    """
    只测网络前向，不含任何前后处理，用来和 sess.run 公平对比
    device: 0 表示 GPU，"cpu" 表示 CPU
    img: 真实图（BGR ndarray），用来构造输入张量，避免随机分布带来的测速偏差

    关键：必须 fuse()。
    ultralytics 在 predict() 内部会把 Conv+BN 合并（导出的 onnx 也是融合过的），
    不融合的话测的是另一个模型，对比毫无意义。
    """
    net = YOLO(str(BEST_PT)).model.eval()    # model.eval() 只是一个状态开关：告诉模型 “现在不是训练了”。
    # 进入这里再对齐一次：YOLO() 构造过程可能已经改过全局线程数，
    # 不重新设的话，纯网络这一行和 ORT 那一行又不在同一线程条件下。
    torch.set_num_threads(TORCH_THREADS)
    # predict 和 val 内部都会自动帮你切到 eval 状态。
    # - net.eval() + net(x)：用推理规则跑主干，没有打分
    # - model.val()：自动开启 eval 模式，然后整套跑完并且打分
    net = net.fuse()                       # Conv+BN 融合，与 predict / export 一致
    # 训练：Conv 和 BN 分开，BN 统计批次均值方差，参与参数更新。
    # 推理：BN 不是不计算，只是不再统计新数据，拿训练存好的固定参数做归一化。
    # fuse：把 BN 这部分归一化计算合并进卷积，不再单独跑 BN 层。
    # ONNX 导出时会自动 fuse，所以 PT 手动 fuse，保证对比公平。
    net = net.to(device)

    x = torch.rand(1, 3, IMG_SIZE, IMG_SIZE, device=device)
    # 只对比模型主干网络本身的计算速度
    # 去掉读图、预处理这些额外耗时干扰，保证 PT 和 ONNX 的网络计算对比公平。只要形状对就行，图片内容不重要。
    # ------------------------------------------------------------------
    # 上面这段"只要形状对就行，图片内容不重要"的结论，实测是错的，已改为真实图输入。
    # 原因：torch.rand 生成的是 [0,1) 均匀分布，卷积中间结果里会出现大量极小数，
    # CPU 处理这类数会走慢路径，实测同一模型用随机张量比用真实图慢约 10ms（70ms vs 60ms）。
    # 后果不是"多几毫秒"这么简单：纯网络被抬高之后，会出现"纯网络 71ms > 端到端 44ms"
    # 这种逻辑上不可能的结果，反而让整张表失去可信度。
    # 现在的做法：把真实图 resize 到 640x640 转成张量喂进去，PT 和 ORT 用的是同一张图、同一数值分布。
    # 仍然不含 letterbox 的等比缩放/灰边填充，也不含 NMS，口径上依然是"网络本身"。
    x_np = cv2.resize(img, (IMG_SIZE, IMG_SIZE))[:, :, ::-1].transpose(2, 0, 1)[None]
    x_np = (np.ascontiguousarray(x_np) / 255.0).astype(np.float32)
    x = torch.from_numpy(x_np).to(device)
    '''
    这份脚本就是两种都测，两个指标意义不一样：
    1. 纯网络测速（随机张量）：对比主干本身快慢，用来看模型、推理引擎（PT vs ORT）的算力差异；
    2. 端到端测速（真实图）：看上线整条流程的实际延迟，包含读图、预处理、后处理开销，给工程落地参考。
    简单说：一个看模型本身性能，一个看实际上线体验，
    '''
    use_gpu = device != "cpu"   # 判断是否使用 GPU：设备不是 cpu，use_gpu 就为 True。

    with torch.no_grad():
        for _ in range(WARMUP):
            net(x)
        if use_gpu:
            torch.cuda.synchronize()  # 让 CPU 停下来，等 GPU 全部计算完成，才继续往下执行

        times = []
        for _ in range(REPEAT):
            if use_gpu:
                torch.cuda.synchronize()       # 保证上一轮计算彻底结束，清除残留任务；
            t0 = time.perf_counter()  # 记录开始时间 t0
            net(x)
            if use_gpu:
                torch.cuda.synchronize()     # 卡住 CPU，等到这一轮 GPU 推理全部跑完；
            times.append((time.perf_counter() - t0) * 1000)

    return stats(times)


# ============================================================
# 模块五：PyTorch —— 端到端（库自带前后处理）
# ============================================================
def bench_pt_end2end(img, device):
    """整条 predict 链路，含 letterbox + NMS，用于看真实使用成本"""
    model = YOLO(str(BEST_PT))
    # 关键：ultralytics 的 predict() 内部会按它自己的策略重置 torch 线程数
    # （实测被改成 8），所以每调用一次 predict，线程条件就被改一次。
    # 不在这里反复拉回 4 的话，"纯网络"用 4 线程、"端到端"用 8 线程，
    # 会出现端到端比纯网络还快这种自相矛盾的结果，两行数字仍然不可比。
    torch.set_num_threads(TORCH_THREADS)
    for _ in range(3):
        torch.set_num_threads(TORCH_THREADS)
        model.predict(img, imgsz=IMG_SIZE, device=device, verbose=False)
        # - verbose=False：关掉控制台一大堆打印日志，测速时减少干扰
        # 它内部一次性帮你走完一整条链路：读图预处理 → 模型前向 → NMS 后处理，正好对应你脚本里端到端测速
        '''
        重点区分三者：
        1. model.eval()：只是开关。修改模型内部状态，不做图片处理、不算框、不算指标。
        2. model.predict()：部署推理流程。出检测框，不和标注对比、不算 mAP
        3. model.val()：验证打分流程。同样会自动 eval、推理、NMS；额外拿预测框和真值对比，算出 mAP、Precision、Recall。
        再加你手写的主干：
        - net.eval() + net(x)：只有主干张量计算，没有图片解码、NMS、指标统计。
        一句话：eval 是统一的底层计算规则；predict 用来拿检测结果；val 用来算模型精度。
        '''
    times = []
    for _ in range(REPEAT):
        # 放在计时起点之前：线程对齐本身的开销不计入端到端延迟
        torch.set_num_threads(TORCH_THREADS)
        t0 = time.perf_counter()
        model.predict(img, imgsz=IMG_SIZE, device=device, verbose=False)
        times.append((time.perf_counter() - t0) * 1000)
    return stats(times)


# ============================================================
# 模块六：ONNX Runtime —— 三段拆分
# ============================================================
def bench_ort(img):
    """
    分别计时：预处理 / 网络 / 后处理
    用的就是 ort_infer.py 里的函数，测的是真实部署代码
    """
    so = ort.SessionOptions()    # 创建 ONNX Runtime 的配置对象，用来自定义推理参数。
    # 创建一个配置包，用来控制这次 ONNX 推理会话的行为，比如线程、图优化、日志、内存策略等。
    '''
    ort.SessionOptions() 就是 ONNX Runtime 的配置盒子。
    你可以在这个盒子里面提前写好一堆规则：
    - 用多少线程
    - 开哪些图优化
    - 日志打不打印
    - 内存分配策略等等
    它不是模型，也不是推理本身。
    等下创建 InferenceSession 加载 ONNX 的时候，把这个盒子传进去，这些设置才生效。
    '''
    so.intra_op_num_threads = INTRA_THREADS          # 固定线程数，保证可复现
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    # graph_optimization_level 是 ONNX Runtime 的计算图优化等级
    # ORT_ENABLE_ALL = 开启所有支持的图优化：
    # - 算子融合（比如 Conv + BN 合并）
    # - 常量提前计算、冗余节点删除
    # - 重排算子，让计算更高效
    # 目的：让 ONNX 模型跑得更快。
    # 补充两点：
    # 1. 这是加载模型阶段做的，只做一次；
    # 2. 测速的时候打开它，贴近实际部署上线的性能。

    sess = ort.InferenceSession(str(BEST_ONNX), sess_options=so,
                                providers=["CPUExecutionProvider"])
    '''
    - ort.InferenceSession：ONNX Runtime 的推理会话，真正加载 ONNX 模型、用来跑推理的对象
    - str(BEST_ONNX)：你的 onnx 文件路径，模型权重和结构就在这个文件。
    - sess_options=so：把前面 SessionOptions 的配置（线程、图优化）传进来。
    - providers=["CPUExecutionProvider"]：指定用 CPU 作为执行后端跑这个模型。
    sess 拿到之后，后面调用 sess.run() 才会执行预测。
    一句话：加载 ONNX 模型，套用你的配置，指定在 CPU 上推理。
    '''
    # ORT 的会话是加载好模型、带着配置与资源的运行实例，我们反复用它执行推理。
    name = sess.get_inputs()[0].name  # 拿到模型第一个输入节点的名字，后面喂数据的时候，要按这个名字传给会话。

# 上面这一段是初始化 ONNX 推理：定线程、全开图优化、加载模型、拿到输入名，保证测速稳定可复现。

    pre_t, inf_t, post_t, total_t = [], [], [], []

    for i in range(WARMUP + REPEAT):
        t0 = time.perf_counter()
        x, ratio, pad = R.preprocess(img)
        # - x：给 ONNX 模型喂的输入数组，本来传入的图片已经做完 等比缩放 + 灰边填充 → BGR转RGB → 归一化 → HWC转CHW → 加 batch 维
        # - r：缩放比例。原图按这个比例缩小 / 放大，后面后处理要把预测框换算回原图坐标。
        # - pad_x, pad_y：左右、上边填充的灰边像素数量。解码框的时候要减掉这个偏移，消除填充带来的坐标偏移。
        t1 = time.perf_counter()

        out = sess.run(None, {name: x})[0]
        # 喂 x 进 ONNX 模型跑推理，取出原始输出结果(还没有做 NMS、坐标还原)。
        t2 = time.perf_counter()

        R.postprocess(out, ratio, pad, img.shape[:2])
        # 拿到模型原始输出，一步步筛选、坐标换算、NMS，最后输出原图上合法的检测框、置信度、类别 id

        t3 = time.perf_counter()

        if i >= WARMUP:                              # 前 WARMUP 次丢掉
            pre_t.append((t1 - t0) * 1000)
            inf_t.append((t2 - t1) * 1000)
            post_t.append((t3 - t2) * 1000)
            total_t.append((t3 - t0) * 1000)
            '''
            - 跳过前面预热轮次，只统计正式测速的耗时。
            - pre_t.append((t1 - t0) * 1000)：预处理耗时，转毫秒。
            - inf_t.append((t2 - t1) * 1000)：模型推理（sess.run）耗时。
            - post_t.append((t3 - t2) * 1000)：后处理（解码框、NMS 等）耗时。
            - total_t.append((t3 - t0) * 1000)：整套端到端总耗时。
            '''
    return stats(pre_t), stats(inf_t), stats(post_t), stats(total_t)


# ============================================================
# 模块七：主函数
# ============================================================
def main():
    # 最优先的一步：把 PyTorch 线程数和 ORT 对齐，再开始任何测量。
    # 放在这里而不是各个 bench 函数内部，是因为端到端 predict() 内部也会用到 torch 线程，
    # 必须在第一个测量动作之前就定好，否则前面几组测的是另一个线程条件。
    torch.set_num_threads(TORCH_THREADS)

    if not BEST_PT.exists() or not BEST_ONNX.exists():
        raise FileNotFoundError("缺少 best.pt 或 best.onnx，先跑训练和导出")
    # 缺少 best.pt（PyTorch 权重）或者 best.onnx（导出后的 ONNX 模型），需要先训练、再导出 ONNX，才能跑这个 benchmark 测速脚本

    # 用一张真实图片测，比随机噪声更接近实际
    imgs = sorted(SAMPLE_DIR.glob("*.jpg"))
    if not imgs:
        raise FileNotFoundError(f"{SAMPLE_DIR} 下没有示例图")
        # 检查测试图片是否存在，没有图就直接报错退出。
    img = cv2.imread(str(imgs[0])) # cv2.imread()：读取这张图片，读出来是 BGR 格式的 numpy 数组

    print(f"CPU        : {platform.processor() or 'unknown'}  ({os.cpu_count()} 线程)")
    print(f"ONNX RT    : {ort.__version__}  ({', '.join(ort.get_available_providers())})")
    print(f"PyTorch    : {torch.__version__}  CUDA={torch.cuda.is_available()}")
    print(f"测量方式   : 预热 {WARMUP} 次 + 正式 {REPEAT} 次，取中位数")
    print(f"线程       : torch={torch.get_num_threads()}  ort={INTRA_THREADS}（已对齐）")
    print(f"输入       : {IMG_SIZE}x{IMG_SIZE}  batch=1")
    print("=" * 78)

    rows = []

    # ---------- ONNX Runtime ----------
    (pre_m, pre_p90, _), (inf_m, inf_p90, _), (post_m, post_p90, _), (tot_m, tot_p90, _) = bench_ort(img)
    # _ 是 Python 的约定：这个值我不要、忽略掉，这里就是丢掉均值。
    # stats 函数每一次返回 3 个值：中位数、P90、均值
    rows.append({
        "backend": "ONNXRuntime", "device": "CPU", "precision": "FP32",
        "preprocess_ms": round(pre_m, 2), "infer_ms": round(inf_m, 2),  # 把 pre_m 这个小数四舍五入保留 2 位小数
        "postprocess_ms": round(post_m, 2), "total_ms": round(tot_m, 2),
        "infer_p90_ms": round(inf_p90, 2), "fps": round(1000 / tot_m, 1),
        "intra_threads": INTRA_THREADS,
    })
    print(f"[ONNXRuntime CPU FP32]")
    print(f"  预处理 {pre_m:6.2f} ms | 网络 {inf_m:6.2f} ms (P90 {inf_p90:.2f}) | "
          f"后处理 {post_m:6.2f} ms | 合计 {tot_m:6.2f} ms → {1000/tot_m:.1f} FPS")

    # ---------- PyTorch CPU ----------
    m, p90, _ = bench_pt_network("cpu", img)
    e2e_m, _, _ = bench_pt_end2end(img, "cpu")
    rows.append({
        "backend": "PyTorch", "device": "CPU", "precision": "FP32",
        "preprocess_ms": "", "infer_ms": round(m, 2),
        "postprocess_ms": "", "total_ms": round(e2e_m, 2),
        "infer_p90_ms": round(p90, 2), "fps": round(1000 / e2e_m, 1),
        "intra_threads": TORCH_THREADS,
    })
    print(f"[PyTorch CPU FP32]")
    print(f"  纯网络 {m:6.2f} ms (P90 {p90:.2f}) | 端到端 predict {e2e_m:6.2f} ms  "
          f"[线程 {torch.get_num_threads()}，与 ORT 对齐]")

    # ---------- PyTorch GPU ----------
    if torch.cuda.is_available():
        # 上面一段强制测 CPU；这一段条件判断，有显卡才测 GPU，用来对比 CPU 和 GPU 的速度差距。
        m, p90, _ = bench_pt_network(0, img)
        e2e_m, _, _ = bench_pt_end2end(img, 0)
        rows.append({
            "backend": "PyTorch", "device": "GPU", "precision": "FP32",
            "preprocess_ms": "", "infer_ms": round(m, 2),
            "postprocess_ms": "", "total_ms": round(e2e_m, 2),
            "infer_p90_ms": round(p90, 2), "fps": round(1000 / e2e_m, 1),
            "intra_threads": "",
        })
        print(f"[PyTorch GPU FP32]")
        print(f"  纯网络 {m:6.2f} ms (P90 {p90:.2f}) | 端到端 predict {e2e_m:6.2f} ms")
    else:
        print("[PyTorch GPU] 跳过：当前环境无 CUDA")

    # ---------- 结论 ----------
    print("=" * 78)
    onnx_infer = rows[0]["infer_ms"]
    pt_cpu_infer = rows[1]["infer_ms"]
    print(f"纯网络对比（同 CPU）：ORT {onnx_infer:.2f} ms  vs  PyTorch {pt_cpu_infer:.2f} ms"
          f"  →  {pt_cpu_infer / onnx_infer:.2f} 倍")
    # 结论只认"纯网络 vs 纯网络"这一组：两边都是 batch=1、640x640、同一张真实图、
    # 同样 4 线程、都不含前后处理，口径唯一，可以直接相除。
    print("说明：上面的倍数只用'纯网络 vs 纯网络'。PyTorch 端到端那一行走的是 ultralytics")
    print("      predict() 内部链路（自带图优化与线程策略），和手写 net(x) 不同源，")
    print("      两者不能相减比较，端到端数字仅作落地体验参考。")
    print(f"ORT 内部占比：预处理 {pre_m/tot_m*100:.1f}%  "
          f"网络 {inf_m/tot_m*100:.1f}%  后处理 {post_m/tot_m*100:.1f}%")

    # ---------- 落盘 ----------
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    '''
    - OUT_CSV 是 csv 文件的路径对象
    - .parent：拿到它所在的文件夹路径
    - .mkdir(parents=True, exist_ok=True)：
    - parents=True：如果中间多级文件夹不存在，一并创建
    - exist_ok=True：文件夹已经存在也不报错
    '''
    with OUT_CSV.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
        '''
        1. OUT_CSV.open("w", newline="", encoding="utf-8-sig")
        以写入模式 w打开这个 csv 文件；newline="" 避免 Windows 出现多余空行；utf-8-sig 保证 Excel 打开不乱码。with 用完自动关闭文件。
        2. csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        创建字典写入器。拿第一条结果的 key 作为表头（backend、device、infer_ms 这些）。
        3. w.writeheader():写入表头行。
        4. w.writerows(rows):把 `rows` 里面所有字典批量写成 csv 的数据行。
        '''
    print(f"已写入：{OUT_CSV}")


# ============================================================
# 模块八：入口
# ============================================================
if __name__ == "__main__":
    main()
