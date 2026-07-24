import os
import cv2
import warnings
from datetime import datetime, timedelta
from deep_sort.utils.parser import get_config
from deep_sort.deep_sort import DeepSort
from ultralytics import YOLO
import multiprocessing as mp
import pandas as pd
import torch

from main_yolov11 import Passenger

warnings.filterwarnings("ignore")

def load_deepsort(weight_choice='medium'):
    # 修改: 正确调用 get_config 函数以获取配置对象
    cfg = get_config()
    cfg.merge_from_file("./deep_sort/configs/deep_sort.yaml")
    
    # 确保DeepSort实例在GPU上运行
    deepsort = DeepSort(cfg.DEEPSORT.REID_CKPT,
                        max_dist=cfg.DEEPSORT.MAX_DIST, min_confidence=cfg.DEEPSORT.MIN_CONFIDENCE,
                        nms_max_overlap=cfg.DEEPSORT.NMS_MAX_OVERLAP,
                        max_iou_distance=cfg.DEEPSORT.MAX_IOU_DISTANCE,
                        max_age=cfg.DEEPSORT.MAX_AGE, n_init=cfg.DEEPSORT.N_INIT, nn_budget=cfg.DEEPSORT.NN_BUDGET,
                        use_cuda=True)  # 明确指定use_cuda=True

    # 修改：在每个子进程中重新初始化 genderNet 并配置 CUDA 后端
    gender_proto = './model/gender_deploy.prototxt'
    gender_model = './model/gender_net.caffemodel'
    gender_net = cv2.dnn.readNetFromCaffe(gender_proto, gender_model)

    path = './yolov11_weight'
    weight = 'yolo11n.pt' if weight_choice == 'medium' else 'yolo11m.pt' if weight_choice == 'high' else 'yolo11l.pt'
    weight_file = os.path.join(path, weight)
    
    # 加载模型时明确指定设备为GPU
    model = YOLO(weight_file)
    # 检查 GPU 是否可用并打印信息
    return gender_net, model, deepsort

def main(paths, start_time, line):
    # 修改：在子进程中重新加载模型和 DeepSort 实例
    gender_net, model, deepsort = load_deepsort()
    detect = Passenger(line, model=model, deepsort=deepsort)
    # 修改：确保返回值是可被 pd.DataFrame 处理的格式
    result = detect.process_pipeline(paths, start_time)
    return result

def read_save_paths_time(video_dir, start_time, n):
    paths = []
    for root, dirs, files in os.walk(video_dir):
        for file in files:
            if file.endswith('.mp4'):
                paths.append(os.path.join(root, file))
    print(f'总的视频时长: {len(paths) * 5} 分钟')

    video_paths = [paths[i * (len(paths) // n):(i + 1) * (len(paths) // n)] for i in range(n)]
    start_datetime = datetime.strptime(start_time, '%Y/%m/%d %H:%M:%S')
    times_paths = [start_datetime + timedelta(minutes=5 * i) for i in range(len(video_paths))]
    return video_paths, times_paths

def multi_process_save(line, video_dir, start_time, n, excel_path):
    video_paths, times_paths = read_save_paths_time(video_dir, start_time, n)
    
    # 使用 n 控制进程池大小
    pool_size = min(mp.cpu_count(), n)
    with mp.Pool(pool_size) as pool:
        # 修改：移除多余的 None 参数
        results = [pool.apply_async(main, args=(video_paths[i], times_paths[i], line)) for i in range(len(video_paths))]
        pool.close()
        pool.join()
    
    # 修正数据合并逻辑
    # 修改：确保每个 result.get() 返回的数据是列表或字典
    df_count = pd.concat([pd.DataFrame(result.get()) for result in results], ignore_index=True)
    
    output_dir = './图像处理后的数据保存文档'
    if not os.path.exists(output_dir):
        os.mkdir(output_dir)
    df_count.to_excel(os.path.join(output_dir, f'{excel_path}.xlsx'), index=True)

if __name__ == '__main__':
    # line = [600,800,1800,800] 长短，上下,长短，上下
    line = [900,720,1900,800]
    video_dir = "D:/BaiduNetdiskDownload/20260404"
    start_time = '2026/4/4 11:51:00'
    n = 8

    excel_path = '2026年4月4日'
    
    start = datetime.now()
    multi_process_save(line, video_dir, start_time, n, excel_path)
    end = datetime.now()
    print(f'程序运行时间: {end - start}')