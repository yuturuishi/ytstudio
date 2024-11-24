### onnx模型转换为rknn模型

### 依赖环境

| 程序         | 版本               |
| ---------- |------------------|
| 架构     | x86             |
| python     | 3.8             |
| 依赖库      | requirements_cp38-2.0.0b0.txt |

### 如何训练支持瑞芯微设备的模型
* 特别注意：如使使用yolo5或yolo8官方方式，将pt模型转换为onnx模型，是无法用于转换rknn模型的，即使能转换，瑞芯微设备也无法正常使用

* 训练rk版yolo5模型请参考：https://gitee.com/Vanishi/BXC_AutoML/tree/master/Train_rk_yolo5
* 训练rk版yolo8模型请参考：https://gitee.com/Vanishi/BXC_AutoML/tree/master/Train_rk_yolo8


### 安装依赖库
~~~
//环境说明
将onnx模型转换为rknn模型，必须在x86架构linux系统的环境下进行转换，请提前准备相关环境


//创建虚拟环境
python -m venv venv

//切换到虚拟环境
source venv/bin/activate

//更新pip
python -m pip install --upgrade pip -i https://pypi.tuna.tsinghua.edu.cn/simple

//安装依赖环境（第一步）特别注意：非常不建议使用代理，如 -i https://pypi.tuna.tsinghua.edu.cn/simple
python -m pip install --retries 60  -r requirements_cp38-2.0.0b0.txt

//安装依赖环境（第二步）
pip install  rknn_toolkit2-2.0.0b0+9bab5682-cp38-cp38-linux_x86_64.whl
~~~


### 如何使用
* 请根据自己的需要打开onnx2rknn.py，并进行修改
* 执行python onnx2rknn.py进行模型转换
