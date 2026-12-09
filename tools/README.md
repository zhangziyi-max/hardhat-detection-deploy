# tools/ —— 排查工具，不是项目链路

**这个目录里的脚本不参与训练、导出、部署的任何一步。**
它们只在"结果对不上、需要定位原因"时手动运行，跑完就结束，不产出交付物。

主线流程请看 `scripts/`，那里才是 数据 → 训练 → 评估 → 导出 → 验证 → 测速 → 推理 的完整链路。

---

## 每个工具干什么

| 文件 | 解决的问题 | 什么时候会用到 |
|---|---|---|
| `bench_core.py` | 网络前向，ORT 和 PyTorch 到底谁快？ | 测速结果前后矛盾、需要一次可信的 A/B 对比时 |
| `debug_compare_boxes.py` | 我手写的后处理和库的输出差在哪？ | 换模型版本 / 重训后，怀疑前后处理没对齐时 |
| `check_gt.py` | 数据集真值数量和预期一致吗？ | 换了数据集、怀疑标注读取有遗漏时 |
| `eval_onnx_ultra.py` | 排除"是不是模型文件本身有问题" | 一致性验证出现无法解释的差异时 |
| `inspect_quant.py` | INT8 模型的输出数值变成什么样了？ | 量化后精度异常、怀疑分数被压塌时 |
| `list_onnx_nodes.py` | 检测头在图里叫什么名字？ | 需要按名字排除节点（量化、裁剪）时 |
| `make_badcases.py` | 到底错在哪几张图、错成什么样？ | 写 badcase 文档、回答"模型还有什么问题"时 |

---

## 它们各自的产出，已经固化在哪里

- `bench_core.py` 的结论（同设备同口径 ORT 比 PyTorch 快 **2.08 倍**，逐次比值四分位 1.70–2.32）
  → 写在 `docs/deployment.md` 的性能章节
- `debug_compare_boxes.py` 的结论（框数、类别、置信度完全一致，坐标偏差 ≤2.8 px）
  → 写在 `docs/deployment.md` 的一致性核对章节
- `check_gt.py` 的结论（507 个实例，与预期完全一致）
  → 已由 `results/data_stats.json` 覆盖
- `eval_onnx_ultra.py` 的结论（模型层面差异 -0.0038 / -0.0005）
  → 写在 `docs/deployment.md` 的一致性核对章节
- `inspect_quant.py` + `list_onnx_nodes.py` 的结论（分数被量化压成 0、检测头须整段排除）
  → 写在 `docs/deployment.md` 的踩坑记录章节
- `make_badcases.py` 的结论（71.7% 漏检是小目标、no_helmet 召回 60.2%）
  → 写在 `docs/badcase-analysis.md`

工具是一次性的，**结论才是资产**。

---

## 运行方式

在项目根目录执行，路径与主线脚本一致：

```powershell
python tools/bench_core.py
python tools/debug_compare_boxes.py
python tools/check_gt.py
python tools/eval_onnx_ultra.py
```

`debug_compare_boxes.py` 会从 `../scripts/` 导入 `eval_onnx` 复用前处理/后处理，
所以**不要单独把它拷到别处运行**。