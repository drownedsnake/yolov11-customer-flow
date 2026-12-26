### Windows 10 / 11 x64 完整离线包

**[下载一键获取工具 Download-Flow26.cmd](https://github.com/drownedsnake/yolov11-customer-flow/releases/download/flow26-v1.0.0/Download-Flow26.cmd)**

把脚本放在有写入权限的空文件夹中，双击运行。它从本页下载两卷，合并并校验原始 ZIP。完整解压 `Flow26-GPU-Windows-x64.zip` 后，双击 `Flow26\Flow26.exe`。建议准备至少 15 GB 可用空间，另留视频和训练数据空间。

也可以手动下载下方两卷，和脚本放到同一文件夹再运行。需要转到离线电脑时，只需复制合并完成的 ZIP。GitHub 自动生成的 Source code 文件只含源码。

- [第 1 卷 · Flow26-GPU-Windows-x64.zip.001](https://github.com/drownedsnake/yolov11-customer-flow/releases/download/flow26-v1.0.0/Flow26-GPU-Windows-x64.zip.001)
- [第 2 卷 · Flow26-GPU-Windows-x64.zip.002](https://github.com/drownedsnake/yolov11-customer-flow/releases/download/flow26-v1.0.0/Flow26-GPU-Windows-x64.zip.002)
- [文件校验表 SHA256SUMS.txt](https://github.com/drownedsnake/yolov11-customer-flow/releases/download/flow26-v1.0.0/SHA256SUMS.txt)

如需手动合并，在两卷所在文件夹打开命令提示符（cmd.exe），执行以下命令。

```bat
copy /b Flow26-GPU-Windows-x64.zip.001+Flow26-GPU-Windows-x64.zip.002 Flow26-GPU-Windows-x64.zip
certutil -hashfile Flow26-GPU-Windows-x64.zip SHA256
```

完整包大小为 3,193,175,095 字节。原包 SHA-256 为 `75d795f3391cf6c9162889ee4a0bb3072cc324b237d3fa1d6b8489bdde7b3800`。

### 训练和使用

- 内置 Python 3.12、PyTorch 2.9.1 CPU 和 CUDA 12.8 运行库、cuDNN、torchvision、YOLO26n 训练初始权重和 ONNX 行人检测模型。
- 导入不同片长的本地录像，自动从头到尾抽帧。复核行人框后点「开始训练」，完成后可直接使用新模型进行双向客流计数并导出 Excel。
- 训练时优先使用通过试算的 NVIDIA 显卡。需要系统已有可用驱动。无可用显卡时自动用 CPU。预标注和客流计数使用 CPU。
- Windows 无显卡环境已通过训练、导出和重载测试。CUDA 库已验证加载，未在实体 NVIDIA 显卡上实训。

[构建和测试记录](https://github.com/drownedsnake/yolov11-customer-flow/actions/runs/51888904378) · [源码版本](https://github.com/drownedsnake/yolov11-customer-flow/tree/d699d3f17b51ffd6c3aaee12a044a553e60869b9)
