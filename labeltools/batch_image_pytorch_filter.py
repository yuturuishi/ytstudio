from ultralytics import YOLO
import torch
import cv2
import os
import shutil

"""
pip install ultralytics -i https://pypi.tuna.tsinghua.edu.cn/simple
pip install torch==2.1.2 torchvision==0.16.2 -i https://pypi.tuna.tsinghua.edu.cn/simple
"""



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

    saveCount = 0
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
                detects = []
                if len(results) > 0:
                    result = results[0]
                    names = result.names
                    cls_array = result.boxes.cls.cpu().numpy()
                    xyxy_array = result.boxes.xyxy.cpu().numpy()
                    conf_array = result.boxes.conf.cpu().numpy()
                    for i in range(len(cls_array)):
                        class_index = int(cls_array[i])
                        class_name = names[class_index]
                        class_score = float("%.3f" % float(conf_array[i]))
                        box = xyxy_array[i]  # 左上角x,y + 右下角x,y

                        # print(i, class_index, class_name, class_score, box)
                        detect = {
                            "x1": int(box[0]),
                            "y1": int(box[1]),
                            "x2": int(box[2]),
                            "y2": int(box[3]),
                            "class_score": class_score,
                            "class_name": class_name
                        }
                        # print(detect)
                        detects.append(detect)

                is_contain = False
                for detect in detects:
                    print(detect)

                    x1 = detect["x1"]
                    y1 = detect["y1"]
                    x2 = detect["x2"]
                    y2 = detect["y2"]
                    class_name = detect["class_name"]
                    class_score = detect["class_score"]
                    if class_name == "person" and class_score > 0.9 :
                        is_contain = True
                    if is_play:
                        cv2.rectangle(image_copy, (x1, y1, x2, y2), color=(0, 0, 255), thickness=1)
                        cv2.putText(image_copy, '%s-%.3f' % (class_name, class_score), (x1, y1 - 15), 2, 1.2, (0, 0, 255), 2,
                                    cv2.LINE_AA)

                if is_contain:
                    saveCount += 1
                    print("saveCount: %d" % saveCount)
                    if is_play:
                        cv2.imshow("image_copy", image_copy)
                        cv2.waitKey(40)  # 1s内每帧延迟时间（毫秒）

                    output_filepath = os.path.join(output_dir, "%d.jpg" % saveCount)
                    cv2.imwrite(output_filepath,image)


    else:
        print("文件夹内为空,image_dir:%s" % image_dir)


if __name__ == '__main__':
    is_play = True

    handle_by_yolo8(model_path="models/yolov8s.pt",
                    image_dir="C:\\Users\\78625\\Downloads\\labeltools\\images",
                    output_dir="C:\\Users\\78625\\Downloads\\labeltools\\images_clean")
