"""Isolated offline training and ONNX validation. Started only by train_local.py."""

import json
import sys
from pathlib import Path


def main(run):
    def report(message):
        with (run / "progress.txt").open("a", encoding="utf-8") as f:
            print(message, file=f)

    # Keep optional integrations and font/update checks off the network.
    def offline(event, args):
        if event in {"socket.connect", "socket.getaddrinfo", "socket.sendto"}:
            raise PermissionError("训练进程仅在本机运行。")

    sys.addaudithook(offline)
    options = json.loads((run / "config.json").read_text(encoding="utf-8"))
    gpu_lib = Path(__file__).resolve().parent / "gpu"
    use_gpu = options["device"] == "cuda"
    if use_gpu and (gpu_lib / "torch").is_dir():
        sys.path.insert(0, str(gpu_lib))
    import torch
    if use_gpu:
        if not torch.cuda.is_available():
            raise RuntimeError("显卡初始化失败。")
        # Bind before Ultralytics normalizes visible devices to logical index 0.
        torch.cuda.set_device(0)
        name = torch.cuda.get_device_name(0)
    else:
        name = "CPU"
    report("训练设备 · " + name)
    from ultralytics import YOLO, settings
    from ultralytics.models.yolo.detect import DetectionTrainer
    from train_local import check_base
    from training_state import digest, load_state, save_state

    settings.update({k: False for k in ("sync", "clearml", "comet", "dvc", "mlflow", "raytune",
                                         "tensorboard", "wandb") if k in settings})
    torch.set_num_threads(min(4, torch.get_num_threads()))
    base = check_base()

    class PersonTrainer(DetectionTrainer):
        def get_model(self, cfg=None, weights=None, verbose=True):
            # YOLO26n changes intermediate classifier width for nc=1. Transfer
            # both COCO branches explicitly instead of random reinitialization.
            from copy import deepcopy
            model = super().get_model(cfg, weights, verbose)
            if weights is None or weights.names.get(0) != "person" or self.data["nc"] != 1:
                raise ValueError("训练需要 COCO 行人初始权重和单类数据。")
            target = model.model[-1]
            for key in ("cv3", "one2one_cv3"):
                branches = deepcopy(getattr(weights.model[-1], key))
                for branch in branches:
                    src = branch[-1]
                    dst = torch.nn.Conv2d(src.in_channels, 1, 1)
                    with torch.no_grad():
                        dst.weight.copy_(src.weight[:1])
                        dst.bias.copy_(src.bias[:1])
                    branch[-1] = dst
                setattr(target, key, branches)
            parent = options.get("initial_checkpoint")
            if parent:
                source = run / ("parent" + Path(parent["path"]).suffix.lower())
                if digest(source) != parent["sha256"]:
                    raise ValueError("续训快照校验失败，未加载。")
                load_state(model, source)
                report("已载入上轮行人模型的全部参数。")
            return model

    model = YOLO(str(base))
    model.add_callback("on_train_epoch_start", lambda t: report(f"第 {t.epoch + 1} / {t.epochs} 轮"))
    model.add_callback("on_model_save", lambda t: report(
        f"第 {t.epoch + 1} 轮已保存 · 验证集检测 mAP50 {t.metrics.get('metrics/mAP50(B)', 0):.3f}"))
    model.train(trainer=PersonTrainer, data=str(run / "dataset" / "data.yaml"),
                project=str(run), name="run", exist_ok=False, epochs=options["epochs"],
                batch=min(options["batch"], options["train_images"]), imgsz=options["imgsz"],
                device=0 if use_gpu else "cpu", workers=0, amp=False, cache=False,
                plots=False, save=True, val=True, verbose=False, seed=42, optimizer="AdamW",
                lr0=0.0003, nbs=4, warmup_epochs=0.0, mosaic=0.0, close_mosaic=0, scale=0.25)
    pt = run / "run" / "weights" / "best.pt"
    if not pt.is_file():
        raise FileNotFoundError("未生成 best.pt，原模型未改动。")
    report("正在导出最佳轮次的 ONNX 模型…")
    best = YOLO(str(pt))
    state_hash = save_state(best.model.float(), pt.with_name("person_state.npz"))
    path = Path(best.export(format="onnx", imgsz=options["imgsz"], batch=1,
                            simplify=False, dynamic=False, opset=17, device="cpu"))
    import hashlib
    import cv2
    import numpy as np
    from detector import get_detector, letterbox

    detector = get_detector(path)
    image_path = next((run / "dataset" / "images" / "val").glob("*.jpg"))
    frame = cv2.imdecode(np.frombuffer(image_path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
    tensor, _ = letterbox(frame, detector.width, detector.height)
    output = detector.session.run(None, {detector.name: tensor})[0]
    if not np.isfinite(output).all():
        raise RuntimeError("导出模型的输出包含异常数值，未切换模型。")
    count = len(detector.detect(frame, 0.25))
    info = dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(), output_shape=list(output.shape),
                validation_image=image_path.name, detections=count, device=options["device"],
                device_name=name, requested_device=options["requested_device"],
                state_sha256=state_hash, initial_checkpoint=options.get("initial_checkpoint"))
    # A quick-training candidate must survive quality comparison before it can
    # be discovered as a warm start, even if the desktop process exits early.
    marker = "quick_candidate.json" if options.get("candidate_only") else "verified.json"
    (run / marker).write_text(json.dumps(info, indent=2), encoding="utf-8")
    report(f"已通过本地推理检查 · 验证集首张抽查识别 {count} 人。请用未参与训练的录像核对计数。")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
