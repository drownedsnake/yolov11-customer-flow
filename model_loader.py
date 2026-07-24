import cv2
from deep_sort.utils.parser import get_config
from deep_sort.deep_sort import DeepSort
from ultralytics import YOLO
import os



def load_deepsort():
    cfg = get_config()
    cfg.merge_from_file("deep_sort/configs/deep_sort.yaml")
    deepsort = DeepSort(cfg.DEEPSORT.REID_CKPT,
                             max_dist=cfg.DEEPSORT.MAX_DIST, min_confidence=cfg.DEEPSORT.MIN_CONFIDENCE,
                             nms_max_overlap=cfg.DEEPSORT.NMS_MAX_OVERLAP,
                             max_iou_distance=cfg.DEEPSORT.MAX_IOU_DISTANCE,
                             max_age=cfg.DEEPSORT.MAX_AGE, n_init=cfg.DEEPSORT.N_INIT, nn_budget=cfg.DEEPSORT.NN_BUDGET,
                             use_cuda=True)
    return deepsort

def load_gender_net():
    genderProto = './model/gender_deploy.prototxt'
    genderModel = './model/gender_net.caffemodel'
    genderNet = cv2.dnn.readNetFromCaffe(genderProto, genderModel)
    return genderNet

def load_yolo_model(weight_choice = 'high'):
    path = './yolov11_weight'
    if weight_choice == 'high':
        weight = 'yolo11m.pt'
    elif weight_choice == 'medium':
        weight = 'yolo11n.pt'
    else:
        weight = 'yolo11l.pt'
    weight_file = os.path.join(path, weight)
    model = YOLO(weight_file)
    return model

def main(weight_choice):
    deepsort = load_deepsort()
    genderNet = load_gender_net()
    model = load_yolo_model(weight_choice)
    return deepsort, genderNet, model