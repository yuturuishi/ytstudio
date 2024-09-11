### Train_rk_yolo5
* 作者：北小菜 
* 官网：http://www.beixiaocai.com
* 邮箱：bilibili_bxc@126.com
* QQ：1402990689
* 微信：bilibili_bxc
* 哔哩哔哩主页：https://space.bilibili.com/487906612
* gitee开源地址：https://gitee.com/Vanishi/BXC_AutoML
* github开源地址：https://github.com/beixiaocai/BXC_AutoML


### 基础环境
| 程序         | 版本               |
| ---------- |------------------|
| python     | 3.8+             |
| 依赖库      | requirements.txt |

### 安装

~~~

//下载rk-yolo5官方仓库
https://github.com/ultralytics/yolov5

//下载安装
下载后解压放在根目录下/data目录下

//进入到yolo5的训练环境
cd /data/yolo5

//创建虚拟环境
python3 -m venv venv_yolo5

//激活训练环境
source venv_yolo5/bin/activate

//安装依赖
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

//安装cuda-pytorch
pip install torch==2.1.0 torchaudio==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu121

~~~


### 训练
~~~

//开启训练
python train.py  --weights yolov5n.pt --data /data/datasets/smoke_group/data.yaml --epochs 10  --batch-size 64 --device 0

//测试模型
python detect.py  --weights=yolov5n.pt --source=bus.jpg  --device=cpu
python detect.py  --weights=/data/rk/yolov5-master/runs/train/exp3/weights/best.pt --source=bus.jpg  --device=cpu



~~~

### pt->onnx

~~~

//pt转换为rk设备支持的onnx
//依赖库：pip install onnxruntime==1.9.0 onnx==1.16.1  -i https://pypi.tuna.tsinghua.edu.cn/simple
python export.py --rknpu --weight yolov5n.pt

~~~


### onnx->rknn

~~~
https://gitee.com/Vanishi/BXC_AutoML/tree/master/onnx2rknn

~~~

### 测试转换的rknn模型是否正常

~~~
https://beixiaocai.yuque.com/org-wiki-beixiaocai-vo72oa/xcms/gvs3d1p2yx1iufyd

~~~