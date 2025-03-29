# onnx模型转换为rknn模型
* 在x86或arm架构的处理器上，将onnx模型转换为rknn模型

### 第一步（开始安装模型转换环境）
* 如下提供三种构建模型转换环境的方式，任选其一

#### 方式1：在x86处理器上构建docker版模型转换环境
~~~

//构建镜像
docker build -f x86-dockerfile -t x86-onnx2rknn:20250329 .

//镜像导出
docker save -o x86-onnx2rknn.20250329.tar  x86-onnx2rknn:20250329

//启动镜像
docker run -d -i -t -u root --privileged -e LANG=C.UTF-8 x86-onnx2rknn:20250329 /bin/bash

//用户你好，如果不想自行构建镜像，可以下载作者上传到网盘中的该镜像文件，下载镜像后，导入到docker，直接启动即可
//镜像下载 （请下载x86-onnx2rknn.20250329.zip，解压后获得x86-onnx2rknn.20250329.tar）
【夸克网盘】下载地址：https://pan.quark.cn/s/a3abced611b7
【百度网盘】下载地址：https://pan.baidu.com/s/1SsDmaGZGer3gLJuWo9c85w 提取码: xcxc 

//镜像导入
docker load -i x86-onnx2rknn.20250329.tar

//启动镜像
docker run -d -i -t -u root --privileged -e LANG=C.UTF-8 x86-onnx2rknn:20250329 /bin/bash

~~~

#### 方式2：在x86处理器编译模型转换环境
~~~
//使用gcc>=9.4的x86-Linux系统（强烈建议使用Ubuntu20.04）

//确保系统Python版本是3.8

//创建虚拟环境
python3 -m venv venv

//切换到虚拟环境
source venv/bin/activate

//在虚拟环境安装依赖库
pip install --retries 60  -r 3rdparty-x86/requirements_cp38-2.3.0.txt
pip install 3rdparty-x86/rknn_toolkit2-2.3.0-cp38-cp38-manylinux_2_17_x86_64.manylinux2014_x86_64.whl

~~~

#### 方式3：在arm处理器编译模型转换环境

~~~
//使用gcc>=9.4的arm-Linux系统（强烈建议使用Ubuntu20.04）

//确保系统Python版本是3.8

//创建虚拟环境
python3 -m venv venv

//切换到虚拟环境
source venv/bin/activate

//在虚拟环境安装依赖库
pip install --retries 60  -r 3rdparty-arm/arm64_requirements_cp38.txt
pip install 3rdparty-arm/rknn_toolkit2-2.3.0-cp38-cp38-manylinux_2_17_aarch64.manylinux2014_aarch64.whl

~~~

### 第二步（开始进行模型转换）
* 首先，看到本文档的你，请务必清楚的知道：用于转换rknn的onnx，并不是通用的onnx，关于这一点，如果你还是不明白，请首先查看如下文档
* 训练rk版yolo5并获得onnx模型文档：https://gitee.com/Vanishi/BXC_AutoML/tree/master/Train_rk_yolo5
* 训练rk版yolo8并获得onnx模型文档：https://gitee.com/Vanishi/BXC_AutoML/tree/master/Train_rk_yolo8
* 训练rk版yolo11并获得onnx模型文档：https://gitee.com/Vanishi/BXC_AutoML/tree/master/Train_rk_yolo11

* 接下来，如果你已经训练并获得了可用于转换rknn的onnx，那就开始进行模型转换吧
~~~
//将yolo5/yolo8/yolo11训练的onnx转换为rknn
python3 onnx2rknn_Yolo.py 

~~~
