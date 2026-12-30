# Flow26 2.2.0 · 本地客流统计与视频训练

**[下载 Windows 安装器 Flow26-Setup.exe](https://github.com/drownedsnake/yolov11-customer-flow/releases/download/flow26-v2.2.0/Flow26-Setup.exe)**　·　[GitHub Releases 完整包与离线分卷](https://github.com/drownedsnake/yolov11-customer-flow/releases/tag/flow26-v2.2.0)

**默认使用“画面人数”。** 选好录像文件夹后可以直接统计，无需画线。人在画面里站着、走过或转身，只要程序持续跟踪到同一条轨迹，在这段录像里就只记一次。结果给出男、女、背面、未判定和总人数。需要统计穿过入口的正反向人次时，可切换到“过线计数”。

## Windows 10 / 11 x64 安装

1. 双击 `Flow26-Setup.exe`，点“一键安装”。安装到新目录，建议预留 15 GB，视频和训练项目另计。安装器会校验文件，默认创建桌面快捷方式。
2. **从 2.1.0 升级。** 单独运行新安装器，程序会尝试复用通过校验的旧版运行库，保留原目录。如果旧版安装在自定义位置，可将新安装器放到旧版 `Flow26.exe` 旁运行，并将新版装入另一个尚未创建的目录。快速升级不会自动导入个人数据或沿用模型设置。要继续训练，请在“视频训练”中打开原项目。要恢复自训检测器，点“模型与机位 → 选择 ONNX”选回 `best.onnx`。在“男女模型”中打开原项目、选中历史版本后点“启用选中版本”。
3. **完整安装。** 首次安装或无法复用旧运行库时，安装器会优先读取旁边的同版完整包。缺少的分卷会从本版 GitHub Release 获取，解压前校验 SHA-256。需要离线安装时，将同版安装器与 `Flow26-Windows-x64-v2.2.0.zip.001`、`Flow26-Windows-x64-v2.2.0.zip.002` 原名放在同一目录，再运行安装器。无需手动合并。
4. 安装后双击桌面图标或 `Flow26.exe`。视频、样本和训练结果都留在本机，断网可用。完整包包含 Python 3.12、PyTorch 2.9.1 的 CPU 和 CUDA 12.8 环境、torchvision 0.24.1，以及行人检测、朝向和男女分类模型，无需另装 Python、CUDA Toolkit 或 cuDNN。

**训练自动选设备。** 行人检测和男女分类训练都先测试本机 NVIDIA 显卡，优先使用通过试算且可用显存最多的卡。驱动不可用、试算失败、没有兼容显卡或只有 AMD / Intel 显卡时使用 CPU。安装器不会更改系统驱动。完整包的日常计数、预标注、属性特征提取和导出验证使用 CPU。

## 整个文件夹批量统计

1. 点“选择文件夹”，默认包含子目录。也可点“选择视频”，在文件窗口按 Ctrl+A 全选。右侧待测列表默认全部勾选，支持全选、全不选、反选、仅失败。单击方框或按空格切换，双击文件名预览。文件夹按相对路径自然排序，各段使用自身实际片长，无需剪辑。
2. 保持“画面人数”即可统计整幅画面。需要忽略橱窗、镜面等干扰物时，先按下节设置区域。进入“统计设置”可调整进程数等参数。进程数 0 自动按 CPU 和视频数分配，自动最多 4 个。内存紧张时可设 1 或 2。每个进程独立加载模型、处理不同视频。
3. “出表设置”可填商圈、报表日期。仅对连续录像填写“首段开始”，如 `2026-12-25 08:30:00`。程序按队列顺序累加所选录像的实际片长，跨日拆分。中间跳过片段或录像不连续时请留空，保留片内秒数。报表日期只用于标题。
4. 点“开始统计并出表”，选择 Excel 保存位置。运行期间锁定本轮勾选。只有勾选的视频进入任务、复核和报表。个别视频失败时仍可导出成功项，失败文件与原因列在“异常记录”。全部失败时请检查编码和文件完整性。

支持 MP4、AVI、M4V、MOV、MKV、WMV、WEBM、MPG、MPEG、TS，具体取决于编码。

### 画面人数（默认）

**总人数 = 男 + 女 + 背面 + 未判定。** 同一条轨迹只归入一类。顶部显示整批录像的累计人数，预览旁显示当前画面中的已确认人数。行人走出镜头后，当前人数会减少，累计人数保留。

- **何时计入。** 默认逐帧处理，在统计范围内连续检测到同一轨迹 2 帧即计入，不要求移动。仅含一帧的录像按该帧处理。人群密集或行人出现时间短时建议保持“帧间隔”为 1。
- **如何区分背面。** 程序综合同一行人多帧图像，依据身体相对镜头的朝向判断正面、侧面和背面。清晰背面占优势时记为“背面”，不再同时计入男或女。正面或侧面占优势时再按外观估计男、女。跟踪过程中分类会随新画面更新，总人数不会因同一轨迹转身而增加。
- **何时未判定。** 画面太小、遮挡、朝向矛盾或分类把握不足时，保留为“未判定”，仍计入总人数。默认开启“估计男女类别”，男女判断阈值为 0.70。关闭后仍判断背面，其余轨迹计入未判定。服饰、视角和训练样本差异可能造成偏差，外观估计无法确认个人性别。
- **何时可能重复。** 每段视频单独跟踪。离开又返回、长时间遮挡后换号、相邻录像含有同一人，都可能重复计数。建议先用一小段录像人工核对，尤其关注遮挡、反光和人群密集的时段。

### 排除橱窗模特和无关区域

1. 双击队列内的录像。右侧为橱窗的机位可直接点预览下的 **“右侧橱窗”**，或点 **“模型与机位 → 加载右侧橱窗排除示例”**，再按实际镜头重新圈定红框。[示例配置](presets/shop-window.json)只含参考尺寸和坐标。
2. 选“排除区”，沿干扰物外缘依次点击至少 3 个点，自动闭合。行人框中心落在红框内的观测会跳过。请避免把行人通道一起圈入，以免漏计。只想统计指定通道时，可再选“有效区”圈出要保留的范围。两者重叠时优先排除。
3. 右键可撤销，点“清除”清空当前选中的区域。点“全画面”同时清空有效区和排除区。默认整批共用设置，分辨率不同时按比例缩放。不同机位可双击对应录像、勾选“单独设置”后重画，或分批导入。“模型与机位”可保存和加载设置。

### 过线计数（可选）

切换到“过线计数”后，选“计数线”，依次点击两点画直线或多点画折线。箭头指向正向，点“换向”可反转。可画有效区限制范围，画面人数模式的排除区在此模式下不生效。左侧橱窗、右侧扶梯的通道可先用“模型与机位 → 加载商场通道示例”，再对照实际入口调整[示例折线](presets/mall-passage.json)。

默认用脚点判线，缓冲带 5 像素，连续确认 2 帧，折返间隔 0.8 秒。脚部长期被挡可试框中心并相应移动计数线。同一人折返可能多次计入。

此模式按过线事件统计，**总人次 = 正向 + 反向 = 男 + 女 + 未判定**。仅在机位与通行方向明确时填写“背面方向”。此处的背面人数按指定方向估算，可与男女列重叠，未设置时留空。

## 复核和 Excel

- 工作簿含“汇总”、按日期分组的明细、“视频明细”、“统计说明”和按需生成的“异常记录”。每分钟流量按总数除以有效分钟数计算。两种模式的总数和背面人数含义不同，请分开保存和比较。
- “画面人数”另有“出现明细”，记录轨迹编号、代表帧号、片内秒数、分类和模型分数。跨日按代表帧归入当天。复核时绿色圆圈标出目标，可改为男、女、背面或未判定。“过线计数”另有“过线明细”，支持修正方向和分类。
- 完成后点“复核与修正”，选择录像、点选记录定位原帧。修改分类后点“保存修改”。误计可用“剔除 / 撤销”。漏计时输入帧号、点“定位”，选择分类后点“按帧补录”。“另存复核表”保留原表和原始分类。复核仅修正本次统计，训练标签需在“视频训练”中确认。
- “合并旧表”支持多选 XLSX、XLS、CSV 人流明细。缺失时长时按相邻时间估算，单行默认 5 分钟。“附加旧表修正列”按每行总人数处理，少于 80 不变，80–120 乘 3/4，超过 120 乘 2/3。修正另列，各列独立取整，已修正的旧表请勿重复勾选。

## 训练和沿用往期数据

先点“视频训练”→“新建 / 打开项目”，选择独立目录，例如 `D:\FlowData\一店`。以后继续打开同一个项目即可沿用已确认样本和模型。备份整个项目可保留版本、标签和日志，请妥善保存含行人画面的材料。朝向模型随软件提供，当前训练入口只更新行人检测和男女分类模型。

1. **导入录像。** 点“选录像”或“录像文件夹”。程序扫描真实帧数后全片均匀抽样，默认每段上限 300 张。相同录像改名后再次导入也保留已有标注。
2. **合并历史。** “合并往期项目 / YOLO 数据集”读取 Flow26 项目中的 `samples/`，或导入带 `data.yaml` 或 `classes.txt` 的 YOLO 检测框数据集。支持 `images/train` 配 `labels/train`、`train/images` 配 `train/labels` 等结构。类别应明确写为 person、pedestrian、male、female、男或女等。确认导入的 YOLO 标签视为已审核，缺标签跳过、空标签视为无人。相同图片去重，冲突保留当前标注。独立照片和历史权重请分别从对应模型入口导入。
3. **审核行人框。** 左键拖框补漏，右键删错框，单击选人，Tab 换人，按 1、2、3 标男、女、未判定。回车或点“确认并下一帧”保存。没有行人时清空后确认。“男女分类”页可为历史未判定框生成建议，采纳并确认保存后才成为训练标签。
4. **训练行人检测。** 默认仅用已确认画面，至少 4 张不同有效画面并含行人，默认 30 轮、640 像素、批量 4。点“训练行人检测”自动从项目最新验证通过的参数继续，用合并后的新旧数据重新划分训练和验证集。首次从官方初始权重开始。也可选择初始权重、当前检测模型配套权重或指定往期 `person_state.npz`。旧版 `best.pt` 可能含可执行内容，只确认自己训练且妥善保管的文件。单独的检测 ONNX 可推理，续训需配套权重。
5. **训练男女分类。** 点“训练男女分类”，也可从主界面“男女模型”打开同一项目，用“添加男样本”“添加女样本”分别导入已分类的单人全身照目录，再点“增量训练”。每个目录含子目录中的照片都按所选类别标注。程序合并已确认的行人裁剪图与照片，过滤未判定、重复和过小样本，男女至少各 4 张。使用固定特征提取器，从项目最新版本继续训练分类层，验证损失降低才自动切换。可启用旧版、恢复基础模型或导入 Flow26 导出的 `attributes.onnx`。
6. **实地复测。** 检测模型导出并通过 ONNX 推理检查后自动切换。“模型与机位 → 选择 ONNX”可回到指定版本，“恢复默认”回到内置检测器。最少样本数仅是启动门槛。建议采集不同时段、光照和遮挡条件，保留整段未参与训练的录像，核对实际出现人数、分类和过线误差。

| 本地路径 | 内容 |
| --- | --- |
| `samples/` | 抽出的 JPEG 和逐张标注 JSON，支持关闭后继续审核 |
| `training/<批次>/dataset/` | 本次使用的去重图片、YOLO 标签和数据集配置 |
| `training/<批次>/run/weights/best.pt` | 按验证集表现选择的 PyTorch 模型 |
| `training/<批次>/run/weights/best.onnx` | 可直接在主窗口加载的离线模型 |
| `training/<批次>/run/results.csv` | 各轮检测指标。mAP 衡量检测表现，客流误差需按所选统计方式另做人工核对 |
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
.venv\Scripts\python.exe prepare_orientation.py
.venv\Scripts\python.exe local_app.py
```

下面的命令假设已激活虚拟环境。`train_local.py --train` 默认使用 `--device auto --initial auto`，可用 `--device cpu` 或 `--device cuda` 指定设备，`--initial base` 从初始权重开始，也可传入往期 NPZ 路径。

### 兼容原有批处理脚本

`multi-process.py` 保留原有单直线过线计数和旧版 Excel 格式。画面人数、折线、男女估计、背面分类、复核和新汇总表请使用桌面应用。坐标以原始视频左上角为原点，右下角为宽高各减一。不同分辨率或不同机位应分别设线。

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

加权误差率为双向绝对误差之和除以人工过线总数。零客流片段中的误计也累加，全部为零时显示 N/A。评测支持 CSV 和 XLSX，旧 XLS 另装 xlrd。该脚本只评测过线误差。画面人数请另用未参与训练的实际录像，按每条轨迹一次的口径人工核对四类人数。

## 模型来源与重建

**行人朝向模型**采用 [PP-Human 的 PP-LCNet 行人属性模型](https://github.com/PaddlePaddle/PaddleDetection/blob/release/2.8/deploy/pipeline/docs/tutorials/pphuman_attribute_en.md)。`prepare_orientation.py` 校验上游 FP32 权重并生成 `models/orientation.onnx`，保留正面、侧面、背面和辅助外观属性四项分数。各分数独立，不能直接当作准确率。画面人数模式综合朝向和外观信息，模型意见冲突时可能保留未判定。见 [PP-Human 来源和许可说明](licenses/PP-Human-NOTICE.txt)。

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
