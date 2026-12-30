# Flow26 2.1 · 本地客流统计与视频训练

**[下载 Windows 安装器 Flow26-Setup.exe](https://github.com/drownedsnake/yolov11-customer-flow/releases/download/flow26-v2.1.0/Flow26-Setup.exe)**　·　[GitHub Releases 完整包与离线分卷](https://github.com/drownedsnake/yolov11-customer-flow/releases/tag/flow26-v2.1.0)

选择录像文件夹，沿入口画折线，批量统计正反向人次和男、女、未判定三类外观估计。可按帧复核、补录，导出 Excel。行人检测与男女分类可分别用本地数据继续训练。

## Windows 10 / 11 x64 安装

1. 双击 `Flow26-Setup.exe`，点“一键安装”。安装器从同版 GitHub Release 获取完整包、校验 SHA-256 并解压，默认创建桌面快捷方式。建议预留 15 GB，视频和训练项目另计。目标目录已存在时请另选位置。
2. **离线安装**可从上方发布页一次下载三个文件，将安装器与 `Flow26-Windows-x64.zip.001`、`Flow26-Windows-x64.zip.002` 原名放在同一目录，再运行安装器。无需手动合并。
3. 安装后双击桌面图标或 `Flow26.exe`。视频、样本和训练结果都留在本机，断网可用。完整包包含 Python 3.12、PyTorch 2.9.1 的 CPU 和 CUDA 12.8 环境、torchvision 0.24.1、行人和属性模型，无需另装 Python、CUDA Toolkit 或 cuDNN。

**训练自动选设备。** 行人检测和男女分类训练都先测试本机 NVIDIA 显卡，优先使用通过试算且可用显存最多的卡。驱动不可用、试算失败、没有兼容显卡或只有 AMD / Intel 显卡时使用 CPU。安装器不会更改系统驱动。完整包的日常计数、预标注、属性特征提取和导出验证使用 CPU。

## 录像文件夹批量统计

1. 点“选择文件夹”，默认包含子目录，也可在“选择视频”的文件对话框按 Ctrl+A 全选。右侧待测列表默认勾选全部，支持全选、全不选、反选、仅失败、单击方框或按空格切换。双击预览不会改动勾选。开始后锁定本轮勾选，只处理和导出已选项，跳过的文件不计入用时或人次。队列按相对路径自然排序。各段使用自身实际片长，无需剪辑。支持 MP4、AVI、M4V、MOV、MKV、WMV、WEBM、MPG、MPEG、TS，具体取决于编码。
2. 双击队列预览。选“计数线”，沿入口依次点击两点画直线，或点击多个点贴合斜门槛、转角。箭头表示正向，点“换向”可反转。选“有效区”点至少三个点圈出通道，排除镜面、橱窗和无关走廊。右键撤销，清除有效区后统计全画面。
3. 同机位可共用折线和有效区，不同分辨率按比例缩放。不同机位请双击对应录像、勾选“单独设置”后重画，或分批处理。“模型与机位”可保存及加载机位配置。
4. “统计设置”默认取脚点，帧间隔 1、缓冲带 5 像素、连续确认 2 帧、折返间隔 0.8 秒。脚部长期被挡可试框中心并相应移动计数线。进程数 0 自动按 CPU 和视频数分配，最多自动开 4 个进程。内存吃紧可改成 1 或 2。每个进程独立加载模型、处理不同视频。
5. “出表设置”可填商圈、报表日期。仅对连续录像填写“首段开始”，如 `2026-12-25 08:30:00`，程序按队列顺序累加各段实际时长，跨日拆分。录像不连续时留空，保留片内秒数。报表日期只用于标题。
6. 点“开始统计并出表”，选择保存位置。个别视频处理失败时，成功部分仍可出表，失败文件和原因列在“异常记录”。全部失败时请检查编码和文件完整性。

**商场通道示例。** 选好视频后点击“模型与机位 → 加载商场通道示例”，程序直接读取[内置机位配置](presets/mall-passage.json)。适合左侧橱窗、右侧扶梯、正前方通道的 16:9 画面。默认按脚点穿过前方地面折线统计，朝镜头方向为正向。若镜头移动、画面裁切、扶梯方向不同，请重新圈出通道，确保行人在过线前后都能被观察到。这个示例只含归一化所需的参考尺寸和坐标，没有图像或轨迹。

**先用一小段录像校准机位。** 总数按过线人次计。同一人折返可能多次计入，每段重置跟踪，不跨录像识别个人。遮挡、拥挤、转角、镜像和跟踪换号都可能造成误计。检测训练只改善找人能力，折线位置、有效区和过线参数需另行核对。

默认开启“统计男女与未判定”，按轨迹综合多帧全身外观，默认阈值 0.70。图像太小、遮挡、低置信度或意见不一致时可保留未判定。服饰、视角和训练样本差异都会造成偏差，外观估计无法确认个人性别。未判定仍计入总人次。关闭分类时全部归入未判定。

## 复核和 Excel

- 工作簿包含汇总、分组明细、视频明细、过线明细、统计说明及按需生成的异常记录。每分钟流量按总人次除以有效时长计算。原始总人次等于正向加反向，也等于男、女和未判定之和。
- 只有在机位与通行方向明确时才选择“背面方向”。背面人数按指定方向估算，与男女分类重叠，未设置时留空。
- 完成后点“复核与修正”，选录像和事件、定位原帧，改方向或分类、剔除误计或按帧补录。点“另存复核表”保留原表。复核仅修正本次统计，训练标签需在“视频训练”中确认。
- “合并旧表”支持多选 XLSX、XLS、CSV 人流明细。缺失时长时按相邻时间估算，单行默认 5 分钟。可选的旧表修正按每行总人数计算，少于 80 不变，80–120 乘 3/4，超过 120 乘 2/3。修正另列，各列独立取整，已修正的旧表请勿重复勾选。

## 训练和沿用往期数据

先点“视频训练”→“新建 / 打开项目”，选择独立目录，例如 `D:\FlowData\一店`。以后继续打开同一个项目即可沿用已确认样本和模型。备份整个项目可保留版本、标签和日志，请妥善保存含顾客画面的材料。

1. **导入录像。** 点“选录像”或“录像文件夹”。程序扫描真实帧数后全片均匀抽样，默认每段上限 300 张。相同录像改名后再次导入也保留已有标注。
2. **合并历史。** “合并往期项目 / YOLO 数据集”读取 Flow26 项目中的 `samples/`，或导入带 `data.yaml` 或 `classes.txt` 的 YOLO 检测框数据集。支持 `images/train` 配 `labels/train`、`train/images` 配 `train/labels` 等结构。类别应明确写为 person、pedestrian、male、female、男或女等。确认导入的 YOLO 标签视为已审核，缺标签跳过、空标签视为无人。相同图片去重，冲突保留当前标注。独立照片和历史权重请分别从对应模型入口导入。
3. **审核行人框。** 左键拖框补漏，右键删错框，单击选人，Tab 换人，按 1、2、3 标男、女、未判定。回车或点“确认并下一帧”保存。没有行人时清空后确认。“男女分类”页可为历史未判定框生成建议，采纳并确认保存后才成为训练标签。
4. **训练行人检测。** 默认仅用已确认画面，至少 4 张不同有效画面并含行人，默认 30 轮、640 像素、批量 4。点“训练行人检测”自动从项目最新验证通过的参数继续，用合并后的新旧数据重新划分训练和验证集。首次从官方初始权重开始。也可选择初始权重、当前检测模型配套权重或指定往期 `person_state.npz`。旧版 `best.pt` 可能含可执行内容，只确认自己训练且妥善保管的文件。单独的检测 ONNX 可推理，续训需配套权重。
5. **训练男女分类。** 点“训练男女分类”，也可从主界面“男女模型”打开同一项目，用“添加男样本”“添加女样本”分别导入已分类的单人全身照目录，再点“增量训练”。每个目录含子目录中的照片都按所选类别标注。程序合并已确认的行人裁剪图与照片，过滤未判定、重复和过小样本，男女至少各 4 张。使用固定特征提取器，从项目最新版本继续训练分类层，验证损失降低才自动切换。可启用旧版、恢复基础模型或导入 Flow26 导出的 `attributes.onnx`。
6. **实地复测。** 检测模型导出并通过 ONNX 推理检查后自动切换。主界面“选择 ONNX”可回到指定版本，“恢复默认”回到内置检测器。最少样本数仅是启动门槛。建议采集不同时段、光照和遮挡条件，保留整段未参与训练的录像，核对实际过线和分类误差。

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
| `training/<批次>/run/weights/person_state.npz` | 下一次行人训练用的纯参数快照 |
| `attribute_photos/` | 按类别导入并去重的单人照片 |
| `attribute_runs/<批次>/` | 男女分类模型、验证记录和日志 |

显卡在保存行人模型首轮权重前异常退出时，自动模式保留 `gpu-attempt/` 日志并用 CPU 重试一次。已保存首轮后出现异常会保留现场并报错。手动停止不会自动重试。

## 命令行与源码安装

在项目根目录运行。默认环境为 Python 3.11 或 3.12，Linux 桌面另需系统 Tk。Windows 完整包可以直接把以下命令中的 `python` 换成 `python\python.exe`，跳过安装和模型构建。

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe train_local.py --prepare
.venv\Scripts\python.exe prepare_model.py
.venv\Scripts\python.exe prepare_attributes.py
.venv\Scripts\python.exe local_app.py
```

下面的命令假设已激活虚拟环境。`train_local.py --train` 默认使用 `--device auto --initial auto`，可用 `--device cpu` 或 `--device cuda` 指定设备，`--initial base` 从初始权重开始，也可传入往期 NPZ 路径。

### 兼容原有批处理脚本

`multi-process.py` 保留单直线和旧版 Excel 格式。折线、男女估计、复核和新汇总表请使用桌面应用。坐标以原始视频左上角为原点，右下角为宽高各减一。不同分辨率或不同机位应分别设线。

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

## 原有命令行计数与评测

旧版单线模式下，同一跟踪 ID 每个方向最多计一次，允许一次折返。计数点需要先后在两侧缓冲带外各连续出现两次，运动轨迹还必须与有限线段相交。只碰线、穿过延长线或单帧越界不计。跟踪器使用平滑速度预测和两轮全局 IoU 关联，先匹配高分框，再用低分框续跟。没有观测时不使用预测框计数。遮挡、拥挤或长时间停留可能造成换号、漏计和重复计数。

Excel 第一张表保留 `video`、`forward`、`reverse`、`total_crossings`、耗时和配置。合计是过线事件数。第二张表记录方向、跟踪 ID、确认帧（从 1 开始）、相对秒数和计数点。提供起始时间后还会推算绝对时间。秒数依据原视频帧率估算，变帧率录像可能有偏差。`realtime_factor` 为处理耗时除以视频时长，不含模型加载和写表时间。

复制 `ground_truth.example.csv`，使用报表中的相对路径逐条填入人工计数，确保两侧视频集合一致。

```powershell
python evaluate_counts.py --predictions outputs/2026-04-04.xlsx --ground-truth ground_truth.csv
python -m unittest discover -s tests -v
```

加权误差率为双向绝对误差之和除以人工过线总数。零客流片段中的误计也累加，全部为零时显示 N/A。评测支持 CSV 和 XLSX，旧 XLS 另装 xlrd。请用未参与调参的实际门店录像核对遮挡、弱光、折返和高峰场景。

## 模型来源与重建

**行人外观模型**采用 Intel Open Model Zoo 的 [person-attributes-recognition-crossroad-0230](https://storage.openvinotoolkit.org/repositories/open_model_zoo/2023.0/models_bin/1/person-attributes-recognition-crossroad-0230/FP32/)。`prepare_attributes.py` 校验官方 FP32 XML 和 BIN，转换成支持批量输入的 ONNX，保留行人特征和单个属性分类层。见 [Intel OMZ 许可](licenses/Intel-OMZ-Apache-2.0.txt)。完整包提供模型权重，未附带他人行人照片库。请使用有权使用的本地录像、行人全身照或带明确类别的 YOLO 标注。

**行人检测模型**使用 COCO 预训练的行人类别。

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
