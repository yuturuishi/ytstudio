# onnx2openvino

### 介绍
* onnx转openvino模型工具

### 基础环境
| 程序         | 版本               |
| ---------- |------------------|
| python     | 3.8+             |
| 依赖库      | requirements.txt |


### mo命令行案例
~~~
//实用mo命令行的前提是安装 openvino-dev

mo --input_model yolov8n.onnx  --output_dir yolov8n_openvino_model

mo --input_model yolov5n.onnx  --output_dir yolov5n_openvino_model

mo --input_model deepsort.onnx  --output_dir deepsort_openvino_model

mo --input_model yolov5n.onnx  --model_name weights/ir_model   -s 255 --reverse_input_channels --output Conv_294,Conv_245,Conv_196

~~~



