## Flow26 2.0 · Windows 10 / 11 x64

**[下载图形安装程序 Flow26-Setup.exe](https://github.com/drownedsnake/yolov11-customer-flow/releases/download/flow26-v2.0.0/Flow26-Setup.exe)**

双击安装程序，它会从本页自动下载两卷、校验完整包并创建桌面快捷方式。预留 15 GB 空间，视频和项目另计。安装后双击桌面 Flow26 即可离线使用。已有 1.0 用户请保留原项目目录，安装到新目录，再从「视频训练」打开旧项目。

如果目标电脑不能联网，把安装程序和以下两卷放进同一目录，再运行安装程序。GitHub 下方 Source code 仅供开发。

- [完整包第 1 卷](https://github.com/drownedsnake/yolov11-customer-flow/releases/download/flow26-v2.0.0/Flow26-Windows-x64.zip.001)
- [完整包第 2 卷](https://github.com/drownedsnake/yolov11-customer-flow/releases/download/flow26-v2.0.0/Flow26-Windows-x64.zip.002)
- [SHA-256 校验值](https://github.com/drownedsnake/yolov11-customer-flow/releases/download/flow26-v2.0.0/SHA256SUMS.txt)

## 从文件夹到报表

1. 选择录像文件夹，按需包含子目录。每段按实际时长解码。双击队列切换预览，不同机位可单独设置。
2. 沿门槛依次点出折线，切换「有效区」圈出通道。默认用脚点判断，按绿色箭头确认方向。进程数填 0 自动分配。
3. 在「出表」设置地点、日期和需要的方向映射。只有连续录像才适合按首段起始时间累加。点击「开始统计并出表」生成 Excel。可回看、修正、补录并另存，也可合并旧表。
4. 「视频训练」能导入历史项目、YOLO 标注和不同长度录像。确认行人框和逐人类别。「男女模型」也能按类别导入单人全身照。保留同一项目即可继续使用新旧样本训练、查看版本。

统计的是过线人次。同一人再次过线或出现在相互重叠的录像中会重复计数。内置 Intel 行人属性模型按多帧外观估计男、女，无法确定真实身份或性别。低置信度保留在未判定和总数中。建议先用未参与训练的门店录像人工抽查。

内置 Python 3.12、YOLO26n、ONNX、PyTorch 2.9.1 CPU 和 CUDA 12.8 运行库。训练自动试用 NVIDIA 显卡，需系统已有兼容驱动，无可用显卡则用 CPU。预标注、特征提取和批量推理走 CPU。构建验证覆盖 Windows CPU 训练、CUDA 库加载、离线安装、多进程与 Excel 回读，未使用实体 NVIDIA 卡。程序未进行商业代码签名。
