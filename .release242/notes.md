## Flow26 2.4.2 · Windows 10 / 11 x64

- **男女比例**　工作台和 Excel 同时给出已判定人群中的男女占比、判定覆盖率。未判定计入总人数，不强制分配。
- **自动判断**　默认“轮廓辅助”结合零售场景分类器和正面、侧面、背面可见轮廓，按同一条轨迹综合判断。按 F1 查看文字说明。自训模型仍可独立使用。请重新统计录像，旧报表不会重算。
- **桌面快捷方式**　安装后检查图标和启动目标。已有程序可点“补建桌面快捷方式”，选择包含 `Flow26.exe` 的目录。
- **公开数据对照**　42 条店内成人标注中判对 31 条、判错 2 条、未判定 9 条。79 条街景标注中仍有 3 条女标注判为男，18 条未判定。采用原始标注框和轨迹，不含检测与跟踪误差。外观估计不能确认个人性别。详见 [对照结果及局限](https://github.com/drownedsnake/yolov11-customer-flow/blob/flow26-v2.4.2/README.md)。
- **升级**　保存报表并退出旧版，运行下方 `Flow26-Setup.exe`，选择新的安装目录。安装器优先复用校验通过的本地运行库，旧数据保留在原处。自定义安装时可将新安装器放在旧版程序旁运行。安装器未签名，可使用 SHA256SUMS 校验。
- **首次安装**　程序和新模型已内置。没有可复用的运行库时，安装器会从 GitHub 下载约 3.23 GB 的 2.3.3 基础包，校验后仅提取基础运行环境。离线安装可将 [第 1 卷](https://github.com/drownedsnake/yolov11-customer-flow/releases/download/flow26-v2.3.3/Flow26-Windows-x64-v2.3.3.zip.001) 和 [第 2 卷](https://github.com/drownedsnake/yolov11-customer-flow/releases/download/flow26-v2.3.3/Flow26-Windows-x64-v2.3.3.zip.002) 原名放在安装器旁。
