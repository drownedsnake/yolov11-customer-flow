import os  # 新增：导入 os 模块
import cv2
import torch
from datetime import datetime, timedelta
import warnings
from deep_sort.utils.parser import get_config
from deep_sort.deep_sort import DeepSort
from ultralytics import YOLO
import onnxruntime as ort
from PIL import Image
import torchvision.transforms as transforms
import numpy as np

warnings.filterwarnings("ignore")



# 添加 load_deepsort 函数
def load_deepsort(weight_choice='medium'):
    cfg = get_config()
    cfg.merge_from_file("deep_sort/configs/deep_sort.yaml")

    # 确保 DeepSort 使用 GPU
    deepsort = DeepSort(cfg.DEEPSORT.REID_CKPT,
                        max_dist=cfg.DEEPSORT.MAX_DIST, min_confidence=cfg.DEEPSORT.MIN_CONFIDENCE,
                        nms_max_overlap=cfg.DEEPSORT.NMS_MAX_OVERLAP,
                        max_iou_distance=cfg.DEEPSORT.MAX_IOU_DISTANCE,
                        max_age=cfg.DEEPSORT.MAX_AGE, n_init=cfg.DEEPSORT.N_INIT, nn_budget=cfg.DEEPSORT.NN_BUDGET,
                        use_cuda=True)
    providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
    model_path = './model/resnet50_last.onnx'
    session = ort.InferenceSession(model_path, providers=providers)

    # 检查 GPU 是否可用并打印信息
    if torch.cuda.is_available():
        print(f"GPU is available and will be used: {torch.cuda.get_device_name(0)}")
    else:
        print("GPU is not available. Using CPU instead.")

    path = './yolov11_weight'
    weight = 'yolo11n.pt' if weight_choice == 'medium' else 'yolo11m.pt' if weight_choice == 'high' else 'yolo11l.pt'
    weight_file = os.path.join(path, weight)
    # 确保 YOLO 模型使用 GPU
    model = YOLO(weight_file)
    
    return session, model, deepsort

class Passenger:
    def __init__(self, line, model, deepsort):
        self.line = line
        self.red_color = (0, 0, 255)
        self.blue_color = (255, 0, 0)
        self.big_track = []
        self.small_track = []
        self.male = 0
        self.female = 0
        self.rear = 0

        # 动态加载模型
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.session, _, _ = load_deepsort()  # 仅加载 genderNet，其他模型通过参数传递
        self.model = model.to(self.device)
        self.deepsort = deepsort
        self.input_name = self.session.get_inputs()[0].name
        self.input_shape = self.session.get_inputs()[0].shape
        self.transform = transforms.Compose([
            transforms.Resize((self.input_shape[2], self.input_shape[3])),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])

#判断中心点的方向
    def big_side(self,line, x, y) -> bool:
        x1 = line[0]
        y1 = line[1]
        x2 = line[2]
        y2 = line[3]

        if y1 == y2:
            if y > y1:
                return True
            elif y <= y1:
                return False

        if x1 == x2:
            if x > x1:
                return True
            elif x <= x1:
                return False

        if (x - x1)/(x2 - x1) > (y - y1)/(y2 - y1):
            return True
        else:
            return False


#更新锚框的左上、右下坐标，cls-类别，conf-置信度
    def update_tracker(self,bboxes, image):
        bbox_xywh = []
        confs = []
        clss = []

        for x1, y1, x2, y2, cls_id, conf in bboxes:

            obj = [
                int((x1+x2)/2), int((y1+y2)/2),
                x2-x1, y2-y1
            ]
            bbox_xywh.append(obj)
            confs.append(conf)
            clss.append(cls_id)

        xywhs = torch.Tensor(bbox_xywh)
        confss = torch.Tensor(confs)
    #进入的是中心点的坐标和w，h
        outputs = self.deepsort.update(xywhs, confss, clss, image)

        bboxes2draw = []
        current_ids = []

        for value in list(outputs):
            x1, y1, x2, y2, cls_, track_id = value
            bboxes2draw.append(
                (x1, y1, x2, y2, cls_, track_id)
            )
            current_ids.append(track_id)

        return bboxes2draw

    def preprocess_image(self,image):
        if isinstance(image, np.ndarray):
            image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        image = self.transform(image)
        image = image.unsqueeze(0)
        return image.numpy()


#性别分类
    def detect_gender(self,frame,x1,x2,y1,y2):
        img = frame[y1:y2,x1:x2]
        print(img.shape)
        input_data = self.preprocess_image(img)
        outputs = self.session.run(None, {self.input_name: input_data})
        predictions = outputs[0][0]  # 获取105维输出

        # 提取性别相关维度
        male_prob = predictions[16]  # 第17维（索引16）
        female_prob = predictions[87]  # 第88维（索引87）

        # 判断性别
        if male_prob > female_prob:
            gender = "Male"
        else:
            gender = "Female"
        return  gender


# 计数及显示
    def count(self,frame,track_id,x1,y1,x2,y2):
        center_x1 = int((x1 + x2) // 2)
        center_y1 = int((y1 + y2) // 2)
        if self.big_side(self.line, center_x1, center_y1):# 点此刻位于大侧
            if track_id not in self.big_track:# 若不在大侧list，则加入
                self.big_track.append(track_id)
            if track_id in self.small_track:
                gender = self.detect_gender(frame, x1, x2, y1, y2)
                if gender == 'Male':
                    self.male += 1
                if gender == 'Female':
                   self.female += 1
                self.small_track.remove(track_id)
        else:
            if track_id not in self.small_track:
                self.small_track.append(track_id)
            if track_id in self.big_track:
                self.rear += 1
                self.big_track.remove(track_id)


    def display(self,frame, x1, y1, x2, y2):
        sum = self.female + self.male + self.rear
        cv2.line(frame, (self.line[0], self.line[1]), (self.line[2], self.line[3]), self.blue_color, 2)
        #显示出边框
        cv2.rectangle(frame, (x1, y1), (x2, y2), self.red_color, 2)


    #预测框的位置并更新框的位置 ------> 预测框->deepsort更新框->画出框
    def get_bounding_box_center_frame(self, frame):
        object_class = ['person']
        frame_copy = frame.copy()
        # 确保推理过程使用 GPU
        results = self.model.predict(frame, verbose=False, device=self.device)
        bboxes = []
        for result in results:
            for r in result.boxes.data.tolist():
                x1, y1, x2, y2, score, class_id = r
                x1 = int(x1)
                x2 = int(x2)
                y1 = int(y1)
                y2 = int(y2)
                class_name = self.model.names.get(class_id)
                if class_name in object_class and score > 0.25:
                    bboxes.append((x1, y1, x2, y2, class_id, score))
    #更新框     bboxes为预测框，frame_copy为原始图像
        bboxes_tracker = self.update_tracker(bboxes, frame_copy)
    #更新后的框进入列表
        for r in bboxes_tracker:
            x1, y1, x2, y2, class_id,track_id = r
            x1 = int(x1)
            x2 = int(x2)
            y1 = int(y1)
            y2 = int(y2)
            track_id = int(track_id)
    #画出框并增加类别名和id
            self.count(frame_copy,track_id,x1,y1,x2,y2)
            self.display(frame_copy, x1, y1, x2, y2)
        return  frame_copy   #返回类别属性，更新框的信息，原始图像  bboxes_tracker为检测出来的所有框

    def process_pipeline(self, paths, start_time, skip_frames=3):
        result_dict = {
            '时间': [],
            '总人数': [],
            '背面人数': [],
            '女性人数': [],
            '男性人数': []
        }
        for index, path in enumerate(paths):
            t1 = datetime.now()
            time = start_time + timedelta(minutes=5)*index
            cap = cv2.VideoCapture(path)
            frame_count = 0  # 新增：用于跳帧计数
            while cap.isOpened():
                ret, frame = cap.read()
                # print(frame.shape)
                if ret == False:
                    break
                else:
                    # 新增：跳帧逻辑
                    if frame_count % skip_frames != 0:
                        frame_count += 1
                        continue
                    frame_count += 1

                    # frame = frame[]  #这里更改图像大小  #注意保存视频的大小 #改一下
                    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    frame = self.get_bounding_box_center_frame(frame)
                    cv2.namedWindow('stream of people', 0)
                    cv2.resizeWindow('stream of people', 800, 600)  #调整运行时的窗口大小 这个也需要改下 加下变量，前面又一处
                    cv2.imshow('stream of people', frame[:, :, ::-1])
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
            t2 = datetime.now()
            print((t2 - t1).total_seconds())

            # 将结果添加到字典中
            result_dict['时间'].append(time)
            result_dict['总人数'].append(self.male + self.female + self.rear)
            result_dict['背面人数'].append(self.rear)
            result_dict['女性人数'].append(self.female)
            result_dict['男性人数'].append(self.male)

            # 清零计数器
            self.male = 0
            self.female = 0
            self.rear = 0
        cv2.destroyAllWindows()
        return result_dict