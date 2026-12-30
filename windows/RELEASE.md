## Flow26 2.2 · Windows 10 / 11 x64

**[下载图形安装程序 Flow26-Setup.exe](https://github.com/drownedsnake/yolov11-customer-flow/releases/download/flow26-v2.2.0/Flow26-Setup.exe)**

双击安装程序，选“一键安装”。如果电脑上已有默认位置的 2.1，程序会核对旧版运行库并在新目录安装 2.2。校验通过即可复用，旧版与训练项目保留。其他位置可把安装器放进原来有 Flow26.exe 的 2.1 目录，再双击安装。不要选已有目录作为安装目标。若旧版不能复用，安装器会自动下载完整分卷。建议预留 15 GB 可用空间。

安装后打开 2.2 的桌面快捷方式。若需继续使用自己训练的模型，在“模型与机位 → 选择 ONNX”重新选择 best.onnx，在“男女模型”打开原来的项目并启用所需版本。旧的过线报表不含未过线者，需重新分析原录像。

### 不画线，直接统计

1. 点击“选择文件夹”，待测列表默认全选。保持默认的“画面人数”，不画线也能开始统计。默认连续检测到 2 帧时计入，停留或在画面里转身不重复累加同一条轨迹。
2. 有橱窗模特时，可点预览下的“右侧橱窗”查看示例，或点“排除区”沿干扰物画至少 3 个点。红框内的行人框中心会被忽略，注意避开通行区域。点“全画面”清空区域限制。
3. 预览旁显示当前画面的已确认人数。顶部显示累计人数。每条轨迹只归入男、女、背面、未判定中的一类。背面由 PP-Human 多帧朝向判断，不从行走方向推算。男女为外观估计，低质量或意见不一致的样本可留作未判定。
4. “开始统计并出表”生成 Excel 汇总、视频明细和出现明细。用“复核与修正”回看、改分类、补录或剔除，另存新表。原来的双向过线统计仍可选。

每段录像独立跟踪。人离开后再次进入、遮挡后换号或出现在多段录像里，可能重复计入。建议先用一段实际录像与人工记录核对。

### 离线全量安装

把下面两卷和同版安装器放在一起，原名保留，直接运行安装器。无需手动合并。GitHub 自动生成的 Source code 仅供开发。

- [离线完整包第 1 卷](https://github.com/drownedsnake/yolov11-customer-flow/releases/download/flow26-v2.2.0/Flow26-Windows-x64-v2.2.0.zip.001)
- [离线完整包第 2 卷](https://github.com/drownedsnake/yolov11-customer-flow/releases/download/flow26-v2.2.0/Flow26-Windows-x64-v2.2.0.zip.002)
- [SHA-256 校验表](https://github.com/drownedsnake/yolov11-customer-flow/releases/download/flow26-v2.2.0/SHA256SUMS.txt)

内置 Python、YOLO26n、Intel 行人分类、PP-Human 朝向模型及 PyTorch CPU 和 CUDA 12.8 训练环境。训练时自动试算 NVIDIA 卡，需要本机已有兼容的显卡驱动，无可用显卡则使用 CPU。日常计数和属性推理使用 CPU。安装器未进行商业代码签名。
