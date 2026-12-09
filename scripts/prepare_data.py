# scripts/prepare_data.py
# 作用：把原始 12 类 PPE 数据集映射精简为 3 类；从 val 切出独立 test；统计类别分布；生成新 data.yaml

# 导入 json 模块：把统计结果写成 JSON 文件
import json
# 导入 random 模块：固定随机种子、打乱文件划分 val/test
import random
# 导入 shutil 模块：把选中的图片复制到新数据集目录
import shutil
# 从 pathlib 导入 Path 类：用对象方式拼路径、建目录
from pathlib import Path
# 导入 yaml 模块：读写 data.yaml 配置文件
import yaml

# ---------- 路径配置 ----------
# ROOT：项目根目录，所有路径从这里出发；r"..." 原始字符串，反斜杠不转义
ROOT = Path(r"D:\major_work_project\python\pythonProject\YOLO_Projects\hardhat-detection-deploy")
# SRC：原始数据集目录，只读不改
SRC = ROOT / "datasets" / "construction-ppe"
# DST：加工后输出的新数据集目录
DST = ROOT / "datasets" / "ppe-3cls"
# RESULTS：统计结果落盘目录
RESULTS = ROOT / "results"

# ---------- 类别映射：原始 id -> 新 id ----------
# 字典：键=原始类别 id，值=映射后的新 id；不在字典里的类别丢弃
OLD_TO_NEW = {
    0: 0,   # 原始 0 helmet    -> 新 0 helmet
    6: 1,   # 原始 6 no_helmet -> 新 1 no_helmet
    5: 2,   # 原始 5 Person    -> 新 2 person
}
# 新类别 id 到类别名的对照，后面生成 data.yaml 用
NEW_NAMES = {0: "helmet", 1: "no_helmet", 2: "person"}

# ---------- 随机种子 ----------
# 固定种子编号，保证每次打乱、划分结果一致，结果可复现
SEED = 0
# 用该种子初始化随机数生成器
random.seed(SEED)

# ---------- 创建输出目录 ----------
# 依次遍历三个子集 train/val/test
for split in ["train", "val", "test"]:   # 循环，依次让 split 等于：train → val → test。

    # 创建该子集图片目录：父目录一并建，已存在不报错
    (DST / "images" / split).mkdir(parents=True, exist_ok=True)
    # / 是 pathlib 的拼接符号，拼出完整路径
    # 举例子：当 split="train"，拼接出来路径就是：ppe‑3cls/images/train
    # mkdir = make directory，创建文件夹
    # 参数解释：
    # - parents=True：如果上级文件夹还不存在，就一起创建出来。
    # 比如 images 文件夹还没建，它会自动先建 images，再建里面的 train。
    # - exist_ok=True：如果这个文件夹已经存在，不会报错，直接跳过
    # 这个很重要，重跑脚本的时候不会因为文件夹已经有了就崩掉。

    # 创建该子集标签目录
    (DST / "labels" / split).mkdir(parents=True, exist_ok=True)
# 创建统计结果目录
RESULTS.mkdir(parents=True, exist_ok=True)


# ---------- 加工指定文件：读标签、查表改写、复制图片 ----------
# 定义函数：src_split=原始子集，dst_split=输出子集，file_names=指定处理的文件名（None 表示全部）
def process_files(src_split, dst_split, file_names=None):
    # 原始标签目录（只读）
    src_label_dir = SRC / "labels" / src_split
    # 原始图片目录（只读）
    src_img_dir = SRC / "images" / src_split
    # 输出标签目录（新写入）
    dst_label_dir = DST / "labels" / dst_split
    # 输出图片目录（新复制进去）
    dst_img_dir = DST / "images" / dst_split

    # 默认先取该子集全部标签文件，并排序保证顺序固定
    label_files = sorted(src_label_dir.glob("*.txt"))
    # .glob("*.txt")：在这个文件夹里匹配所有后缀是 .txt 的文件，返回一个迭代器。* 是通配符，匹配任意文件名。
    # sorted(...)：把拿到的 txt 文件路径按文件名排序（默认字符串升序）。

    # 如果传入了指定文件名列表，就只保留这些文件
    if file_names is not None:
        # 列表推导式：把每个文件名拼回完整标签路径
        label_files = [src_label_dir / name for name in file_names]

# 对比两种情况：
    # - file_names=None：自动扫文件夹，拿到全部标签路径
    # - file_names=["a.txt","b.txt"]：不扫描，只用给好的文件名拼路径，只处理这几个文件


    # 逐个处理标签文件
    for lab_path in label_files:
        # 存放改写后要保留的标签行，每张图开始前先清空
        kept_lines = []

        # 读取文件全部内容，按行拆成列表，逐行处理
        for line in lab_path.read_text().splitlines():

            # 去掉行首尾空格和换行符
            line = line.strip()

            # 空行跳过，不参与处理
            if not line:
                continue

            # 按空格把一行切成字段列表：[类别id, x, y, w, h]
            parts = line.split()

            # 第一个字段转成整数，即原始类别 id
            old_id = int(parts[0])
            '''
            1. line.split()：用空格把这一行拆开，得到列表 parts
            比如一行 0 0.4 0.5 0.15 0.2 → parts = ['0','0.4','0.5','0.15','0.2']
            2. parts[0]：取列表第 0 个元素，也就是第一个字符串，这里就是原始类别编号字符串 '0'
            3. int(...)：把字符串转成整数，'0' → 0，赋值给 old_id
            '''

            # 后面四个字段是框坐标（中心点 x/y、宽/高），原样保留
            coords = parts[1:]

            # 判断该类别是否在保留映射表里
            if old_id in OLD_TO_NEW:
                # 查表得到映射后的新类别 id
                new_id = OLD_TO_NEW[old_id]
                # 拼成一行：新 id + 原坐标，加入保留列表
                kept_lines.append(f"{new_id} " + " ".join(coords))

        # 这张图改写后若还有保留框（列表非空），才写新标签并复制图片
        if kept_lines:
            # 把保留行用换行连接，写入同名输出标签文件
            (dst_label_dir / lab_path.name).write_text("\n".join(kept_lines))
            # 由标签文件名拼同名图片名：去后缀(stem) 再加 .jpg
            img_path = src_img_dir / (lab_path.stem + ".jpg")  # .stem（去掉后缀，只剩主文件名）  "001" + ".jpg" → "001.jpg"
            # 复制图片到输出图片目录，copy2 保留文件信息
            shutil.copy2(img_path, dst_img_dir / img_path.name)


# ---------- 1. 原始 train 全量加工到新 train ----------
# 不传 file_names，处理 train 全部文件
process_files("train", "train")

# ---------- 2. 原始 val 打乱后一半做 val、一半做 test ----------
# 再次固定种子，保证这次打乱结果可复现
random.seed(SEED)
# 取出原始 val 全部标签文件并排序
val_label_paths = sorted((SRC / "labels" / "val").glob("*.txt"))
# 按随机顺序打乱文件列表
random.shuffle(val_label_paths)
# 计算中间位置：一半归 val，一半归 test（整除）
mid = len(val_label_paths) // 2
# 前一半文件名作为新 val
val_names = [p.name for p in val_label_paths[:mid]]  # .name → 001.txt（带后缀）
# 后一半文件名作为新 test
test_names = [p.name for p in val_label_paths[mid:]]

# 加工新 val
process_files("val", "val", val_names)
# 加工新 test
process_files("val", "test", test_names)


# ---------- 3. 统计各子集图片/标签数量与三类实例数 ----------
# 统计字典：splits 存各子集信息，class_names 存类别名对照
stats = {"splits": {}, "class_names": NEW_NAMES}
# 遍历三个子集
for split in ["train", "val", "test"]:
    # 该子集标签目录
    label_dir = DST / "labels" / split
    # 该子集图片目录
    img_dir = DST / "images" / split
    # 收集该子集所有标签文件
    labels = list(label_dir.glob("*.txt"))
    # 收集该子集所有图片文件
    images = list(img_dir.glob("*.jpg"))
    # 三类实例计数器，初始都为 0
    class_count = {0: 0, 1: 0, 2: 0}

    # 逐个标签文件统计类别出现次数
    for lab in labels:
        # 按行读取标签
        for line in lab.read_text().splitlines():
            # 去掉首尾空白
            line = line.strip()
            # 空行跳过
            if not line:
                continue
            # 取该行类别 id 并转整数
            cid = int(line.split()[0])
            # 对应类别计数 +1
            class_count[cid] += 1

    # 把该子集的图片数、标签数、各类实例数写入统计字典
    stats["splits"][split] = {
        "images": len(images),
        "labels": len(labels),
        "class_counts": class_count,
    }

# 把统计结果写入 results/data_stats.json，ensure_ascii=False 保留中文，indent=2 缩进排版
with open(RESULTS / "data_stats.json", "w", encoding="utf-8") as f:
    json.dump(stats, f, ensure_ascii=False, indent=2)

# 控制台打印各子集统计，方便直接查看
for split, info in stats["splits"].items():
    print(f"{split}: 图片 {info['images']}，标签 {info['labels']}，类别实例 {info['class_counts']}")


# ---------- 4. 生成新的三类 data.yaml ----------
# 构造 yaml 字典：数据集路径、各子集图片目录、类别名
data_yaml = {
    "path": str(DST),     # DST 就是数据集绝对路径，直接写进去
    "train": "images/train",
    "val": "images/val",
    "test": "images/test",
    "names": NEW_NAMES,
}
# 把字典写入 data.yaml，allow_unicode 允许中文，sort_keys=False 保持写入顺序
with open(DST / "data.yaml", "w", encoding="utf-8") as f:
    yaml.safe_dump(data_yaml, f, allow_unicode=True, sort_keys=False)

# 打印完成提示和新数据集位置
print("数据准备完成，新数据集位于:", DST)
