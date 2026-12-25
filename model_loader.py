from pathlib import Path
import torch
from deep_sort.utils.parser import get_config
from deep_sort.deep_sort import DeepSort
from ultralytics import YOLO


WEIGHTS = {"low": "yolo11n.pt", "medium": "yolo11m.pt", "high": "yolo11l.pt"}


def load_models(weight_choice="low", weights_dir="yolov11_weight"):
    if weight_choice not in WEIGHTS:
        raise ValueError(f"weight_choice must be one of {', '.join(WEIGHTS)}")
    use_cuda = torch.cuda.is_available()
    cfg = get_config()
    cfg.merge_from_file("deep_sort/configs/deep_sort.yaml")
    deepsort = DeepSort(
        cfg.DEEPSORT.REID_CKPT, max_dist=cfg.DEEPSORT.MAX_DIST,
        min_confidence=cfg.DEEPSORT.MIN_CONFIDENCE,
        nms_max_overlap=cfg.DEEPSORT.NMS_MAX_OVERLAP,
        max_iou_distance=cfg.DEEPSORT.MAX_IOU_DISTANCE,
        max_age=cfg.DEEPSORT.MAX_AGE, n_init=cfg.DEEPSORT.N_INIT,
        nn_budget=cfg.DEEPSORT.NN_BUDGET, use_cuda=use_cuda,
    )
    weight_path = Path(weights_dir) / WEIGHTS[weight_choice]
    if not weight_path.exists():
        raise FileNotFoundError(f"YOLO weight not found: {weight_path}")
    return YOLO(str(weight_path)), deepsort
