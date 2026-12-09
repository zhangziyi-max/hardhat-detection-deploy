# -*- coding: utf-8 -*-
"""
check_gt.py —— 核对 test 集真值数量，与 ultralytics 报的数对账

ultralytics val 的输出：100 张图，507 个实例
    helmet 147 / no_helmet 103 / person 257

如果自己数出来的对不上，说明标签读取有遗漏，
mAP 的召回分母偏小，AP 会被系统性抬高 —— 这正是当前差异的嫌疑点。
"""

# ============================================================
# 模块一：导入
# ============================================================
from pathlib import Path
import yaml


# ============================================================
# 模块二：路径
# ============================================================
ROOT = Path(__file__).resolve().parent.parent
DATA_CFG = ROOT / "datasets" / "ppe-3cls" / "data.yaml"

# ultralytics 报出的标准答案，用来对账
EXPECT = {"helmet": 147, "no_helmet": 103, "person": 257}
EXPECT_TOTAL = 507


# ============================================================
# 模块三：主函数
# ============================================================
def main():
    cfg = yaml.safe_load(DATA_CFG.read_text(encoding="utf-8"))
    names = [cfg["names"][i] for i in range(len(cfg["names"]))]
    root = Path(cfg["path"])
    img_dir = root / cfg["test"]
    lbl_dir = Path(str(img_dir).replace("images", "labels"))

    print(f"图片目录：{img_dir}")
    print(f"标签目录：{lbl_dir}")

    images = sorted([p for p in img_dir.iterdir()
                     if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])

    counts = {n: 0 for n in names}
    n_inst = 0
    missing, bad = [], []

    for p in images:
        lp = lbl_dir / (p.stem + ".txt")
        if not lp.exists():
            missing.append(p.name)          # 没标签文件
            continue
        try:
            lines = [ln.strip() for ln in
                     lp.read_text(encoding="utf-8", errors="ignore").splitlines()
                     if ln.strip()]
        except Exception as e:
            bad.append(f"{lp.name} 读取失败：{e}")
            continue

        for ln in lines:
            parts = ln.split()
            if len(parts) < 5:              # 列数不对，记下来不静默丢
                bad.append(f"{lp.name} 行格式异常：{ln[:40]}")
                continue
            try:
                cid = int(float(parts[0]))
            except ValueError:
                bad.append(f"{lp.name} 类别不是数字：{parts[0]}")
                continue
            if not 0 <= cid < len(names):
                bad.append(f"{lp.name} 类别越界：{cid}")
                continue
            counts[names[cid]] += 1
            n_inst += 1

    # ========================================================
    # 对账输出
    # ========================================================
    print("=" * 58)
    print(f"图片数        : {len(images)}")
    print(f"标签文件缺失  : {len(missing)}")
    print(f"异常行        : {len(bad)}")
    print("-" * 58)
    print(f"{'类别':<12}{'实测':>8}{'预期':>8}{'差值':>8}")
    for n in names:
        print(f"{n:<12}{counts[n]:>8}{EXPECT.get(n, 0):>8}"
              f"{counts[n] - EXPECT.get(n, 0):>+8}")
    print("-" * 58)
    print(f"{'合计':<12}{n_inst:>8}{EXPECT_TOTAL:>8}{n_inst - EXPECT_TOTAL:>+8}")

    if n_inst == EXPECT_TOTAL and not missing and not bad:
        print("\n结论：真值完全一致，召回分母没问题，差异来自别处。")
    else:
        print("\n结论：真值对不上，AP 的分母被算小了，先修标签读取。")

    if missing:
        print(f"\n缺标签的图片（前 10 个）：{missing[:10]}")
    if bad:
        print(f"\n异常行（前 10 条）：")
        for b in bad[:10]:
            print("  " + b)


# ============================================================
# 模块四：入口
# ============================================================
if __name__ == "__main__":
    main()
