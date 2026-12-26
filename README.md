# Flow26n · 本地客流计数

从本地录像统计穿越指定线段的正向和反向次数，输出 Excel 汇总和逐次过线明细。默认使用单类 YOLO26n 行人检测模型、ONNX Runtime 和短时多人跟踪。视频留在本机，默认流程不下载其他模型，不做身份或性别识别。

## Windows 启动

- 使用便携包时先完整解压到可写目录，双击 `start.cmd`。包内含 Windows x64 CPU 运行环境及模型，无需另装 Python、PyTorch 或 DeepSORT 权重。
- 使用 GitHub 源码时先装带 Tk 和 py 启动器的 Python 3.12 x64，解压源码后双击 `start.cmd`。首次联网安装依赖并构建行人模型，后续离线运行。已有模型时，放到 `models/flow26n-person.onnx` 即可跳过构建。
- 点击“选择视频”，在画面上依次点出门口两端。绿色箭头指向正向一侧，橙色指向反向一侧。按“交换方向”可调换，确认后点“开始检测”并选择 Excel 保存位置。

建议使用 Windows 10/11 x64 标准版，N 版需具备媒体功能。请勿直接在压缩包预览窗口中启动。桌面预览会标记跟踪编号和计数点，只保存统计表。文件被 Excel 占用时可重新选择保存位置。

## 命令行与源码安装

在项目根目录运行。默认环境为 Python 3.11 或 3.12，Linux 桌面另需系统 Tk。便携包可以直接把以下命令中的 `python` 换成 `python\python.exe`，跳过安装和模型构建。

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe prepare_model.py
.venv\Scripts\python.exe local_app.py
```

下面的命令假设已激活虚拟环境。坐标以原始视频左上角为原点，右下角为宽高各减一。不同分辨率或不同机位应分别设线。

```powershell
python multi-process.py --video "D:\videos\gate.mp4" --line "200,540,1700,540" --output "outputs\gate.xlsx"
python multi-process.py --video-dir "D:\videos\20260404" --start-time "2026-04-04T11:51:00" --interval-minutes 5 --line "900,720,1900,800" --workers 2 --output "outputs\2026-04-04.xlsx"
```

目录模式递归读取 MP4、MOV、MKV、M4V、AVI，按路径排序，用相对路径区分同名录像。每个进程复用检测模型，每段录像重置跟踪器和计数器。录像无法打开、无法解码或明显提前中断时中止本批次，取消或写入失败不会替换已有报表。

| 参数 | 默认值 | 用途 |
| --- | --- | --- |
| `--line` | 必填 | 线段端点 x1,y1,x2,y2。水平线从左至右画时，向下穿越为正向 |
| `--anchor` | center | 框中心。用 foot 改为框底部中点，适合地面门槛 |
| `--margin` | 3 | 线两侧缓冲距离，单位为原视频像素。近线抖动明显时可适当调大 |
| `--confidence` | 0.25 | 新建轨迹的最低分数。已有轨迹可用低至 0.1 的框续跟，设得更低时采用用户阈值 |
| `--skip-frames` | 1 | 每 N 帧处理一帧。增加间隔可能漏掉快速移动或短时折返 |
| `--workers` | 1 | 并行处理不同视频。每个进程独占一份模型，GPU 建议从 1 开始 |
| `--device` | cpu | 仅配置了 GPU 运行环境时可选 cuda |
| `--weights` | models/flow26n-person.onnx | 自选可信的本地 ONNX 文件，类别 0 须为行人 |
| `--start-time` | 空 | 首段起始时间。后续按排序序号乘 `--interval-minutes` 推算，默认间隔 5 分钟 |

## 计数与评测

同一跟踪 ID 每个方向最多计一次，允许一次折返。计数点需要先后在两侧缓冲带外各连续出现两次，运动轨迹还必须与有限线段相交。只碰线、穿过延长线或单帧越界不计。跟踪器使用平滑速度预测和两轮全局 IoU 关联，先匹配高分框，再用低分框续跟。没有观测时不使用预测框计数。遮挡、拥挤或长时间停留可能造成换号、漏计和重复计数。

Excel 第一张表保留 `video`、`forward`、`reverse`、`total_crossings`、耗时和配置。合计是过线事件数。第二张表记录方向、跟踪 ID、确认帧（从 1 开始）、相对秒数和计数点。提供起始时间后还会推算绝对时间。秒数依据原视频帧率估算，变帧率录像可能有偏差。`realtime_factor` 为处理耗时除以视频时长，不含模型加载和写表时间。

复制 `ground_truth.example.csv`，使用报表中的相对路径逐条填入人工计数，确保两侧视频集合一致。

```powershell
python evaluate_counts.py --predictions outputs/2026-04-04.xlsx --ground-truth ground_truth.csv
python -m unittest discover -s tests -v
```

加权误差率为双向绝对误差之和除以人工过线总数。零客流片段中的误计也累加，全部为零时显示 N/A。评测支持 CSV 和 XLSX，旧 XLS 另装 xlrd。请用未参与调参的实际门店录像核对遮挡、弱光、折返和高峰场景。

## 模型来源与重建

[Ultralytics YOLO26n](https://docs.ultralytics.com/models/yolo26/) 的 COCO 预训练权重由 [qtpose 导出为 ONNX](https://huggingface.co/qtpose/yolo26n-detect-onnx/tree/6c1b114f925ab6787853a2f02638de41386330ae)。模型及衍生权重沿用上游 AGPL-3.0，商业或闭源部署前请核对 [Ultralytics 授权条款](https://www.ultralytics.com/license)。

`prepare_model.py` 固定来源版本并校验 SHA-256，在三个尺度上仅保留最后一层的 person 分类权重，保留原有框回归，将固定阈值和 NMS 移到应用层。未在门店样本上重新训练。已有原始导出时，可离线执行 `python prepare_model.py --source yolo26n_detect.onnx`。

| 文件 | SHA-256 |
| --- | --- |
| yolo26n_detect.onnx | `d44b4132e0da13402742ca1abbe56a275af79eac704889b1b96bc62dd8046000` |
| flow26n-person.onnx | `4eb55e8fe99fd1ead09b3a219c1154813a672e263ffc911632317d0506c03b0c` |

模型输入为 RGB、FP32、[1,3,640,640]，按比例缩放，空白填 114，像素除以 255。输出为 [1,5,8400]，依次为中心点 x/y、宽、高和行人分数。应用亦支持固定尺寸的单输出 YOLO 检测模型 [1,84,N] 或已解码的 [1,N,6]，后者按 x1,y1,x2,y2,分数,类别读取。

## GPU 与旧版兼容

便携包仅含 CPU 依赖。需使用 NVIDIA 时请在独立的源码环境中移除 `onnxruntime`，安装 `onnxruntime-gpu==1.24.4`，按 [官方兼容表](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html) 配置 CUDA 和 cuDNN，然后使用 `--device cuda`。运行库未能启用 CUDA 时会报错。

旧版 YOLO11 + DeepSORT 在另一个环境中安装 `requirements-legacy.txt`，自行准备 `yolov11_weight/yolo11n.pt` 和 `deep_sort/deep_sort/deep/checkpoint/ckpt.t7`，在原批处理命令中加 `--weight low`。medium 和 high 分别对应 yolo11m.pt 和 yolo11l.pt。旧版使用自动设备、框中心和 3 像素缓冲，仅输出汇总。未指定旧版权重参数时统一走 Flow26n。
