### onnx模型转换为rknn模型

### 依赖环境

| 程序         | 版本               |
| ---------- |------------------|
| 架构     | x86             |
| python     | 3.8             |
| 依赖库      | requirements_cp38-2.0.0b0.txt |

### 特别注意
* 通过yolo5或yolo8官方框架训练的pt模型转换为onnx格式后，如果想进一步转换为rknn，在rk设备上使用，大概率会出错的，具体出错原因可以参考下面的文档
* 有关yolo5模型的转换说明：https://github.com/airockchip/yolov5/blob/master/README_rkopt.md
* 有关yolo8模型的转换说明: https://github.com/airockchip/ultralytics_yolov8/blob/main/RKOPT_README.zh-CN.md
* 强烈推荐使用rk版yolo5，单独训练rk版yolo5模型并转换为rknn，训练转换文档：https://gitee.com/Vanishi/BXC_AutoML/tree/master/Train_rk_yolo5

### x86/linux 安装环境
~~~
//环境说明
这里仅提供了x86/linux+python3.8版本的rknn库环境，如需其他环境请自行到rk官网查找

//创建虚拟环境
python -m venv venv

//切换到虚拟环境
source venv/bin/activate

//更新pip
python -m pip install --upgrade pip -i https://pypi.tuna.tsinghua.edu.cn/simple

//安装requirements
python -m pip install --retries 60  -r requirements_cp38-2.0.0b0.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
或
python -m pip install --retries 60 --timeout 120 -r requirements_cp38-2.0.0b0.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

~~~


### 如何使用
* 请根据自己的需要打开onnx2rknn.py，并进行修改
* 执行python onnx2rknn.py进行模型转换
