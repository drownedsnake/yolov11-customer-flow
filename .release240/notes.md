## Windows 10 / 11 x64

**已修复安装器提示找不到 TrimEnd(Char) 的问题。** 如已下载早期试用包，请改用此页的正式安装器。

下载下方 **Flow26-Setup.exe**，退出旧版后运行。建议预留 15 GB。安装器未做商业代码签名。校验值见 **SHA256SUMS.txt**。

- **从 2.3.3 升级**　请手动安装这一次。将安装器放到旧版 `Flow26.exe` 旁运行，选择新的安装目录。安装器优先复用已校验的运行库，保留旧目录、报表和训练数据。在「男女模型 → 训练样本 → 合入往期项目」选择旧版 `Flow26Data/Training/Default` 即可带回已标注样本。
- **首次安装**　程序和新模型已内置。没有可复用的运行库时，安装器会从 GitHub 下载约 3.23 GB 的 2.3.3 基础包，校验后仅提取基础运行环境。离线安装可将 [第 1 卷](https://github.com/drownedsnake/yolov11-customer-flow/releases/download/flow26-v2.3.3/Flow26-Windows-x64-v2.3.3.zip.001) 和 [第 2 卷](https://github.com/drownedsnake/yolov11-customer-flow/releases/download/flow26-v2.3.3/Flow26-Windows-x64-v2.3.3.zip.002) 原名放在安装器旁。
- **后续更新**　打开「设置与说明 → 软件更新」。启动时默认每 24 小时最多自动检查一次，可选自动下载并校验。保存报表、退出程序后手动运行新版安装器。

## 本版变化

- 新增均衡版外观分类，保留 Intel 0230、0238。训练样本按来源列出，提示重复、待确认和数量不足。训练批次均衡抽样，实际客流保留原始分布。
- 新增 YOLO26s 推理选项和学习中心，支持检测对比、版本切换与回退。
- 支持拖动有效区、排除区和计数线，拖顶点调整，Ctrl+Z 撤销。复核可筛选未判定记录，未判定仍计入总人数。
- 按 F1 搜索离线文字说明。外观估计仅供统计，实际误差请用目标机位的录像核对。

[使用说明与模型来源](https://github.com/drownedsnake/yolov11-customer-flow/blob/af05c454942b98055696a047384abbb8e9ffe051/README.md) · [GitHub 提问](https://github.com/drownedsnake/yolov11-customer-flow/issues/new?labels=question)

copyright@drownedsnake
