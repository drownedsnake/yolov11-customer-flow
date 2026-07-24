import argparse
from model_loader import load_deepsort, load_gender_net, load_yolo_model, main  # 导入所需函数

def parser():
    parser = argparse.ArgumentParser(description="STREAM OF PEOPLE")

    parser.add_argument("--weight_choice", default='high', type=str, help="Choose weight level: high, medium, or low")
    args = parser.parse_args()

    # 调用 model_loader.py 中的 main 函数加载模型
    deepsort, genderNet, model = main(args.weight_choice)

    return args, deepsort, genderNet, model  # 返回解析后的参数和加载的模型