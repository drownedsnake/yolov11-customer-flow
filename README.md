# Flow26 · 本地视频训练与客流计数

从本地录像统计穿越指定线段的正向和反向次数，输出 Excel 汇总和逐次过线明细。默认使用单类 YOLO26n 行人检测模型、ONNX Runtime 和短时多人跟踪。视频留在本机，便携包在本地完成预标注、训练、验证和计数，不做身份或性别识别。

## Windows 完整包下载

**[一键获取 Download-Flow26.cmd](https://github.com/drownedsnake/yolov11-customer-flow/releases/download/flow26-v1.0.0/Download-Flow26.cmd)** · [Flow26 v1.0.0 发布页及手动分卷下载](https://github.com/drownedsnake/yolov11-customer-flow/releases/tag/flow26-v1.0.0)

在可写入的空文件夹双击该脚本，自动下载两卷并合并为 `Flow26-GPU-Windows-x64.zip`（3.19 GB）。脚本核对完整 ZIP 的 SHA-256 后即可解压。也可将两卷与脚本放到同一目录离线合并。正式包在 Releases 中持续提供。

## Windows 启动

- 使用便携包时先完整解压到可写目录，双击 `Flow26.exe`。新版完整包内含 Python 3.12、PyTorch 2.9.1 的 CPU 与 CUDA 12.8 两套运行库、torchvision 0.24.1、YOLO26n 训练初始权重和行人预标注模型。首次启动和训练均可断网，无需单独安装 Python、CUDA Toolkit 或 cuDNN。建议预留 15 GB 可用空间，另计视频及项目数据。若启动报错，可通过 `start.cmd` 查看诊断信息。
- 使用 GitHub 源码时先装带 Tk 和 py 启动器的 Python 3.12 x64，解压源码后双击 `start.cmd`。首次联网安装依赖、获取校验过的训练初始权重并构建行人模型。源码版在检测到 NVIDIA 驱动时会自动尝试一次 CUDA 环境构建。已有模型时，放到 `models/flow26n-person.onnx` 即可跳过构建。
- 点击“选择视频”，在画面上依次点出门口两端。绿色箭头指向正向一侧，橙色指向反向一侧。按“交换方向”可调换，确认后点“开始检测”并选择 Excel 保存位置。

建议使用 Windows 10/11 x64 标准版，N 版需具备媒体功能。请勿直接在压缩包预览窗口中启动。检测模式会标记跟踪编号和计数点，只保存统计表。训练模式会在所选项目目录内保存抽帧图片、标注和各次训练产物。文件被 Excel 占用时可重新选择保存位置。

## 用自己的录像训练

1. 点主窗口的“视频训练”，在“新建 / 打开项目”选择独立的本地目录。建议将应用解压到 `D:\Flow26`，把项目放到 `D:\FlowData\一店` 等短路径。
2. 点“导入视频并预标注”，可以多选不同长度的本地录像，无需剪辑或输入时间。程序先扫描实际帧数，再从头到尾均匀抽样。默认每段约每 2 秒一张，视频足够长时至少 8 张，每段最多 300 张。单帧或上限为 1 时只取首帧。重新导入相同内容会保留已保存的标注。
3. 核对每张图里的所有人。左键拖框补漏，右键删除错误框，按回车或“确认并下一帧”保存。没有人的画面也可清空后确认。默认只使用确认过的画面，勾选“同时使用未审核的预标注”可能把误检或漏检也教给模型。
4. 点“开始训练”。默认 30 轮、640 像素、批量 4。至少需要 4 张不同的有效画面并包含行人框，这只是启动下限。建议使用不同时间、光照、遮挡程度的录像，保留独立测试视频。多段视频优先整段隔离验证，单段按时间划分。
5. 训练成功后会用一张验证图检查导出的 ONNX，自动切换模型，下一次启动仍会使用它。点“恢复默认”回到初始版，或点“选择 ONNX”重新启用任意一次训练成果。切换后请在相同计数线和未训练过的录像上复测。

训练只更新行人检测器。跟踪、计数线与方向判断仍由本地程序处理。每次用官方基础权重和项目内本次选中的全部标注重新微调，先前训练结果保留。每段视频仅在项目中保存抽样图片，包含顾客画面的项目目录请妥善保管，不要上传到公开仓库。

| 本地路径 | 内容 |
| --- | --- |
| `samples/` | 抽出的 JPEG 和逐张标注 JSON，支持关闭后继续审核 |
| `training/<批次>/dataset/` | 本次使用的去重图片、YOLO 标签和数据集配置 |
| `training/<批次>/run/weights/best.pt` | 按验证集表现选择的 PyTorch 模型 |
| `training/<批次>/run/weights/best.onnx` | 可直接在主窗口加载的离线模型 |
| `training/<批次>/run/results.csv` | 各轮检测指标。mAP 衡量检测表现，客流误差需另做过线评测 |
| `training/<批次>/train.log` | 本次训练与导出的详细日志 |
| `training/<批次>/config.json` | 实际训练设备及其选择原因，显卡训练还会记录显卡名称及试算时可用显存 |
| `training/<批次>/verified.json` | 通过 ONNX 校验后的模型摘要及实际训练设备 |

### 自动选择训练设备

点“开始训练”即可。程序在独立进程中检测 NVIDIA 驱动，逐张卡测试卷积、反向传播和 NMS。在通过测试的卡中，优先用可用显存最多的一张。训练窗口显示实际设备。无需选择显卡或设置 CUDA 路径。

- 无合适的 NVIDIA 卡、驱动不可用、试算失败或超时，自动使用独立 CPU 环境。AMD 和 Intel 显卡在此版本中走 CPU。便携包不安装或修改系统级驱动。
- 若 GPU 在保存第一轮权重前异常退出，默认保留 `gpu-attempt/` 日志并以 CPU 从头重试一次。手动停止不会重试。首轮权重已保存后出现异常，会保留现场并报错，不会静默从头重训。
- 预标注、ONNX 导出验证和日常客流计数使用 CPU。命令行训练默认 `--device auto`，可用 `--device cpu` 强制 CPU 或 `--device cuda` 要求显卡可用。程序不会上传视频。
- 开发者重建便携版时，将 `setup_gpu.py` 中通过 SHA-256 固定的两个 Windows wheel 的运行文件放入 `gpu/`，保留 Python 目录内的独立 CPU 版。可省略头文件和静态链接库。便携版不会调用该构建脚本。

## 命令行与源码安装

在项目根目录运行。默认环境为 Python 3.11 或 3.12，Linux 桌面另需系统 Tk。便携包可以直接把以下命令中的 `python` 换成 `python\python.exe`，跳过安装和模型构建。

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe train_local.py --prepare
.venv\Scripts\python.exe prepare_model.py
.venv\Scripts\python.exe local_app.py
```

下面的命令假设已激活虚拟环境。坐标以原始视频左上角为原点，右下角为宽高各减一。不同分辨率或不同机位应分别设线。

```powershell
python train_local.py --project "D:\FlowData\一店" --videos "D:\videos\gate.mp4" "D:\videos\gate2.mp4"
# 桌面确认标注后按需使用命令行训练
python train_local.py --project "D:\FlowData\一店" --train --device auto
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
| `--start-time` | 空 | 首段起始时间。按路径顺序累加各段实际时长，仅当显式传入 `--interval-minutes` 时改用固定间隔。独立录像可留空 |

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

`prepare_model.py` 固定来源版本并校验 SHA-256，在三个尺度上仅保留最后一层的 person 分类权重，保留原有框回归，将固定阈值和 NMS 移到应用层。初始模型未在门店样本上重新训练。训练使用[官方 YOLO26n 检查点](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt)，在单类模型中保留原检测头的行人通道，再用本地标注微调。已有原始导出时，可离线执行 `python prepare_model.py --source yolo26n_detect.onnx`。

| 文件 | SHA-256 |
| --- | --- |
| yolo26n.pt | `9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef` |
| yolo26n_detect.onnx | `d44b4132e0da13402742ca1abbe56a275af79eac704889b1b96bc62dd8046000` |
| flow26n-person.onnx | `4eb55e8fe99fd1ead09b3a219c1154813a672e263ffc911632317d0506c03b0c` |

模型输入为 RGB、FP32、[1,3,640,640]，按比例缩放，空白填 114，像素除以 255。输出为 [1,5,8400]，依次为中心点 x/y、宽、高和行人分数。应用亦支持固定尺寸的单输出 YOLO 检测模型 [1,84,N] 或已解码的 [1,N,6]，后者按 x1,y1,x2,y2,分数,类别读取。

## 可选的 GPU 推理与旧版兼容

若需要 NVIDIA 加速 ONNX 检测，请在独立的源码环境中移除 `onnxruntime`，安装 `onnxruntime-gpu==1.24.4`，按 [官方兼容表](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html) 配置 CUDA 和 cuDNN，然后使用 `--device cuda`。运行库未能启用 CUDA 时会报错。

旧版 YOLO11 + DeepSORT 在另一个环境中安装 `requirements-legacy.txt`，自行准备 `yolov11_weight/yolo11n.pt` 和 `deep_sort/deep_sort/deep/checkpoint/ckpt.t7`，在原批处理命令中加 `--weight low`。medium 和 high 分别对应 yolo11m.pt 和 yolo11l.pt。旧版使用自动设备、框中心和 3 像素缓冲，仅输出汇总。未指定旧版权重参数时统一走 Flow26n。
