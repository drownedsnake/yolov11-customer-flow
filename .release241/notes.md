## Flow26 2.4.1 · Windows 10 / 11 x64

- **直接统计**　新安装默认启用「轮廓辅助」。程序为每条轨迹选取最多三个清晰画面，综合全身、头肩和轮廓。可见发长只在分割可靠、判断有分歧时起辅助作用。程序不预设男女比例，证据不足会保留为未判定。
- **统一人数**　画面人数模式下，总人数 = 男 + 女 + 未判定。背面是其中的子集，无须再相加。界面、方向统计和新导出的报表采用同一口径。旧报表不会自动重算，请用新版重新运行录像。
- **自己训练**　「男女模型 → 训练样本」可导入分类照片，也可以用「视频训练」标注。仅确认的样本参与训练。选择自训模型后，由该模型独立分类。

## 如何升级

- **从 2.4.0 更新**　打开「设置与说明 → 软件更新」检查更新，或下载下方 **Flow26-Setup.exe**。保存报表并退出旧版后运行安装器，选用新目录。旧版数据保留在原处。需要沿用标注时，打开「男女模型 → 训练样本 → 合入往期项目」，选择旧版 `Flow26Data/Training/Default`。
- **首次安装**　程序和新模型已内置。没有可复用的运行库时，安装器会从 GitHub 下载约 3.23 GB 的 2.3.3 基础包，校验后仅提取基础运行环境。离线安装可将 [第 1 卷](https://github.com/drownedsnake/yolov11-customer-flow/releases/download/flow26-v2.3.3/Flow26-Windows-x64-v2.3.3.zip.001) 和 [第 2 卷](https://github.com/drownedsnake/yolov11-customer-flow/releases/download/flow26-v2.3.3/Flow26-Windows-x64-v2.3.3.zip.002) 原名放在安装器旁。
- 建议预留 15 GB。安装器未做商业代码签名，校验值见 **SHA256SUMS.txt**。按 F1 可查阅离线文字说明。

## 公开录像对照

在 [JAAD](https://data.nvision2.eecs.yorku.ca/JAAD_dataset/) 的 16 段街头录像中，使用原始标注框对照 79 条成人轨迹。2.4.0 判对 43 条、误判 11 条、未判 25 条。2.4.1 判对 57 条、误判 6 条、未判 16 条。其中女标注判对从 9 条增至 26 条，男标注判对从 34 条降至 31 条。样本用于开发排查，未评估检测和跟踪误差。外观估计仅供客流统计，不能确认个人性别或代表商场实测结果。

[使用说明与模型来源](https://github.com/drownedsnake/yolov11-customer-flow/blob/f2857d29f0666f785d769b2dea25711c0f1b5ff3/README.md) · [GitHub 提问](https://github.com/drownedsnake/yolov11-customer-flow/issues/new?labels=question)

copyright@drownedsnake
