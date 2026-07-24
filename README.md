# YOLOv11 Customer Flow

基于 YOLOv11、DeepSORT 和 ONNX Runtime 的视频客流检测与跟踪项目。

## 功能

- YOLOv11 人员检测
- DeepSORT 跨帧目标跟踪
- 自定义计数线与通行方向统计
- ONNX 属性分类
- 多进程批量处理与 Excel 导出

## 安装

建议使用 Python 3.10–3.12，并根据 CUDA 版本安装对应的 PyTorch。

```bash
python -m venv .venv
.venv\\Scripts\\activate
pip install -r requirements.txt
```

## 模型文件

模型权重和业务数据未提交到 GitHub。运行前请准备：

```text
yolov11_weight/
  yolo11n.pt
  yolo11m.pt
deep_sort/deep_sort/deep/checkpoint/
  ckpt.t7
model/
  resnet50_last.onnx
  gender_net.caffemodel
  gender_deploy.prototxt
```

YOLO 权重可通过 Ultralytics 官方渠道获取。其余模型请使用有合法授权的来源。

## 使用

编辑 `multi-process.py` 中的视频目录、时间、计数线和输出文件名，然后运行：

```bash
python multi-process.py
```

## 注意

- 默认优先使用 CUDA；CPU 环境需要调整 DeepSORT 的 `use_cuda` 配置。
- 视频、Excel、权重和运行输出均由 `.gitignore` 排除。
- 建议后续把硬编码路径和运行参数迁移到配置文件或命令行参数。
