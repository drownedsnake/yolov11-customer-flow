# YOLOv11 客流方向计数

基于 YOLOv11 与 DeepSORT 统计人员穿越自定义计数线的方向和数量，并输出每段视频的耗时指标。项目不进行性别推断。

## 安装

建议使用 Python 3.10–3.12，并按照本机 CUDA 版本安装 PyTorch。

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

准备权重：

```text
yolov11_weight/yolo11n.pt
deep_sort/deep_sort/deep/checkpoint/ckpt.t7
```

无可用 CUDA 时自动使用 CPU。

## 运行

```bash
python multi-process.py --video-dir "D:\videos\20260404" --start-time "2026-04-04T11:51:00" --line "900,720,1900,800" --workers 2 --output "outputs\2026-04-04.xlsx"
```

视频按完整路径排序，每个视频都会被处理。每个视频使用自己的计数状态，并根据视频序号计算时间。输出包含正向、反向、总过线数、已处理帧数、视频时长、处理耗时和实时系数。GPU 显存不足时减少 `--workers`。

## 人工评测

复制 `ground_truth.example.csv`，逐段填写人工观察的正向和反向过线数：

```bash
python evaluate_counts.py --predictions outputs/2026-04-04.xlsx --ground-truth ground_truth.csv
```

评测输出两个方向的绝对误差和计数误差率。建议覆盖正常、遮挡、多人并行、折返、弱光和斜线场景。

## 计数定义

- 正向：目标中心从计数线叉积为负的一侧移动到正的一侧。
- 反向：目标中心从正侧移动到负侧。
- 同一个跟踪 ID 每个方向最多计数一次，可记录一次折返。
- `total_crossings` 代表过线事件数，不代表画面中出现过的不同人数。

## 已知限制

DeepSORT 在长时间遮挡后可能重新分配 ID，因此仍可能重复计数；跳帧过多可能漏掉快速过线。请用固定的未调参视频集比较配置，并同时报告硬件、权重、置信度与跳帧数。
