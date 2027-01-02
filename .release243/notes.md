## Flow26 2.4.3 · Windows 10 / 11 x64

- **计数设备**　打开“设置与说明 → 模型与机位”，可选自动、NVIDIA GPU（CUDA）或 CPU。自动模式先试算当前模型，通过后用显卡检测行人，失败则回退 CPU 并显示原因。手动指定 GPU 时，试算失败会停止启动本批。首次试算可能需要几分钟。工作台底部显示本轮检测设备。
- **移动行人**　默认 YOLO26s，保留 YOLO26n 和用户训练模型。固定机位的“画面人数”默认只计移动行人。要计入一直站立的人，请取消勾选“只计移动行人”。
- **去重和方向**　检查同一段内的短时遮挡，并尝试接续同一机位的连续切片。时间或机位不匹配时分开统计。正向和反向看轨迹沿所选方向的位移，与身体朝向分开。拥挤、遮挡和目标过小仍可能漏计或重复计数，建议用本机位短片复核。
- **分类与训练**　未判定计入总人数，男女比例只按已判定人数计算。不会强制平分。可继续用已确认的本地样本训练。外观估计仅用于汇总，不能确认个人性别。
- **升级**　保存报表并退出旧版，运行下方 `Flow26-Setup.exe`，安装到新目录。安装器优先复用校验通过的本地运行库。旧项目和报表保留在原目录，不自动迁移。已有同名桌面图标时请打开新建的带编号图标，在“版本与署名”中核对 2.4.3。未进行商业代码签名，可用 `SHA256SUMS.txt` 校验。
- **首次安装**　程序和新模型已内置。没有可复用的运行库时，安装器会从 GitHub 下载约 3.23 GB 的 2.3.3 基础包，校验后仅提取基础运行环境。离线安装可将 [第 1 卷](https://github.com/drownedsnake/yolov11-customer-flow/releases/download/flow26-v2.3.3/Flow26-Windows-x64-v2.3.3.zip.001) 和 [第 2 卷](https://github.com/drownedsnake/yolov11-customer-flow/releases/download/flow26-v2.3.3/Flow26-Windows-x64-v2.3.3.zip.002) 原名放在安装器旁。

[完整说明](https://github.com/drownedsnake/yolov11-customer-flow/blob/flow26-v2.4.3/README.md)　·　[反馈问题](https://github.com/drownedsnake/yolov11-customer-flow/issues)
