from ultralytics import YOLO
import torch
import cv2
import os
import shutil
import json
from labelme import utils

"""
//安装yolo8框架
pip install ultralytics -i https://pypi.tuna.tsinghua.edu.cn/simple

//安装cuda-pytorch
pip install torch==2.1.0 torchaudio==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu121

//安装labelme
pip install labelme -i https://pypi.tuna.tsinghua.edu.cn/simple

"""

def write_labelme_json(image,write_image_filepath,write_json_filepath,imagePath,shapes):

    print("write_labelme_json:",imagePath,shapes)

    image_shape = image.shape # (640, 416, 3) h,w,c
    imageHeight = image_shape[0]
    imageWidth = image_shape[1]
    imageData = utils.img_arr_to_b64(image)

    data = {
        "version": "5.5.0",
        "flags": {},
        "shapes": shapes,
        "imagePath": imagePath,
        "imageData": imageData,
        "imageHeight": imageHeight,
        "imageWidth": imageWidth
    }
    f = open(write_json_filepath, 'w', encoding='utf-8')
    json.dump(data, f, indent=4, ensure_ascii=False)
    f.close()
    cv2.imwrite(write_image_filepath, image)

def handle_by_yolo8(model_path, image_dir, output_dir):
    print("model_path:",model_path)
    print("image_dir:",image_dir)
    print("output_dir:",output_dir)

    if not os.path.exists(model_path):
        print("model_path not found")
        return

    if not os.path.exists(image_dir):
        print("image_dir not found")
        return
        
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
        
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    model = YOLO(model_path)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print('device:', device)
    model.to(device)

    saveCount = 1000000 # 7位数
    filenames = os.listdir(image_dir)
    if len(filenames) > 0:
        for filename in filenames:
            if filename.endswith(".jpg") or filename.endswith(".png"):
                image_path = os.path.join(image_dir, filename)
                print("image_path:%s" % image_path)

                image = cv2.imread(image_path)
                if is_play:
                    image_copy = cv2.imread(image_path)

                results = model.predict(source=[image], verbose=False)

                is_contain = False
                shapes = []

                if len(results) > 0:
                    result = results[0]
                    names = result.names
                    cls_array = result.boxes.cls.cpu().numpy()
                    xyxy_array = result.boxes.xyxy.cpu().numpy()
                    conf_array = result.boxes.conf.cpu().numpy()
                    for i in range(len(cls_array)):
                        class_index = int(cls_array[i])
                        class_name = names[class_index]
                        class_score = float("%.9f" % float(conf_array[i]))
                        box = xyxy_array[i]  # 左上角x,y + 右下角x,y
                        # print(i, class_index, class_name, class_score, box)
                        detect = {
                            "x1": float("%.9f"%box[0]),
                            "y1": float("%.9f"%box[1]),
                            "x2": float("%.9f"%box[2]),
                            "y2": float("%.9f"%box[3]),
                            "class_score": class_score,
                            "class_name": class_name
                        }

                        x1 = detect["x1"]
                        y1 = detect["y1"]
                        x2 = detect["x2"]
                        y2 = detect["y2"]
                        class_name = detect["class_name"]
                        class_score = detect["class_score"]
                        if class_name in save_class_names:
                            if class_name in filter_class_names:
                                is_contain = True

                            shapes.append({
                                "label": class_name,
                                "points": [[x1, y1], [x2, y2]],
                                "group_id": None,
                                "description": "",
                                "shape_type": "rectangle",
                                "flags": {},
                                "mask": None
                            })

                            if is_play:
                                cv2.rectangle(image_copy, (int(x1), int(y1), int(x2), int(y2)), color=(0, 0, 255), thickness=1)
                                cv2.putText(image_copy, '%s-%.3f' % (class_name, class_score), (int(x1), int(y1) - 15), 2, 1.2, (0, 0, 255), 2,
                                            cv2.LINE_AA)

                if is_contain:
                    saveCount += 1
                    if is_play:
                        cv2.imshow("image_copy", image_copy)
                        cv2.waitKey(40)  # 1s内每帧延迟时间（毫秒）

                    write_image_filename = "%d.jpg" % saveCount
                    write_image_filepath = os.path.join(output_dir, write_image_filename)
                    write_json_filepath = os.path.join(output_dir, "%d.json" % saveCount)

                    write_labelme_json(image, write_image_filepath, write_json_filepath,
                                       imagePath=write_image_filename,
                                       shapes=shapes)
    else:
        print("文件夹内为空,image_dir:%s" % image_dir)


if __name__ == '__main__':
    is_play = True

    filter_class_names = ["bicycle"]
    save_class_names = ["person","bicycle"]

    # handle_by_yolo8(model_path="models/yolov8s.pt",
    #                 image_dir="E:\\data\\cocos",
    #                 output_dir="E:\\data\\cocos_person")
    handle_by_yolo8(model_path="models/yolov8s.pt",
                    image_dir="/data/tmp/cocos/train2017",
                    output_dir="/data/tmp/cocos/train2017_person_bicycle")
