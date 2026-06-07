基于YOLOV8的裂缝检测识别系统 基于深度学习的裂缝检测识别系统
@[toc]
以下文字及代码仅供参考。

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/aa4b830ad50146a3bc13bee4df340aba.png)

项目介绍：
软件：Pycharm+Anaconda
环境：python=3.9 opencv-python PyQt5 torch1.9
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/830f1aa0ad1b45fe852af12c829dc06d.png)


功能： 系统可用于道路裂缝检测识别; 支持图片、视频及摄像头进行检测: 界面可实时显示目标位置、目标总数、置信度等信息: 支持检测结果保存;

### 基于YOLOv8的道路裂缝检测识别系统：从数据准备到模型推理的完整指南



首先需要收集足够的道路裂缝图像数据集，包括不同类型的裂缝（如纵向裂缝、横向裂缝等）。

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/5ef051a797cc4d8a8eafa5e8ac8e3581.png)
#### 数据集示例结构
```
dataset/
├── images/
│   ├── train/
│   │   ├── image1.jpg
│   │   ├── image2.jpg
│   │   └── ...
│   ├── val/
│   │   ├── image1.jpg
│   │   ├── image2.jpg
│   │   └── ...
│   └── test/
│       ├── image1.jpg
│       ├── image2.jpg
│       └── ...
└── labels/
    ├── train/
    │   ├── image1.txt
    │   ├── image2.txt
    │   └── ...
    ├── val/
    │   ├── image1.txt
    │   ├── image2.txt
    │   └── ...
    └── test/
        ├── image1.txt
        ├── image2.txt
        └── ...
```

### 2. 格式转换

确保所有图像和标签文件都符合YOLOv8的要求。标签文件应为`.txt`格式，内容为`<class> <x_center> <y_center> <width> <height>`。

```python
import os

def convert_label_format(src_path, dst_path):
    with open(src_path, 'r') as src_file:
        lines = src_file.readlines()
    
    with open(dst_path, 'w') as dst_file:
        for line in lines:
            parts = line.strip().split(' ')
            class_id = int(parts[0])
            x_center = float(parts[1])
            y_center = float(parts[2])
            width = float(parts[3])
            height = float(parts[4])
            
            dst_file.write(f"{class_id} {x_center} {y_center} {width} {height}\n")

# 示例调用
convert_label_format('path/to/src/label.txt', 'path/to/dst/label.txt')
```

### 3. 数据划分

将数据集划分为训练集、验证集和测试集。

```python
from sklearn.model_selection import train_test_split
import shutil

def split_dataset(image_dir, label_dir, output_dir, test_size=0.2, val_size=0.1):
    image_files = [f for f in os.listdir(image_dir) if f.endswith('.jpg')]
    train_val_images, test_images = train_test_split(image_files, test_size=test_size)
    train_images, val_images = train_test_split(train_val_images, test_size=val_size / (1 - test_size))

    for subset, images in [('train', train_images), ('val', val_images), ('test', test_images)]:
        subset_dir = os.path.join(output_dir, subset)
        os.makedirs(os.path.join(subset_dir, 'images'), exist_ok=True)
        os.makedirs(os.path.join(subset_dir, 'labels'), exist_ok=True)

        for img in images:
            shutil.copy(os.path.join(image_dir, img), os.path.join(subset_dir, 'images', img))
            label_file = img.replace('.jpg', '.txt')
            shutil.copy(os.path.join(label_dir, label_file), os.path.join(subset_dir, 'labels', label_file))

# 示例调用
split_dataset('path/to/images', 'path/to/labels', 'path/to/output')
```

### 4. 环境搭建

确保安装了必要的库：

```bash
conda create -n yolov8 python=3.9
conda activate yolov8
pip install torch torchvision torchaudio opencv-python PyQt5 ultralytics
```

### 5. 数据配置

创建`data.yaml`文件来配置数据集路径：

```yaml
train: path/to/train/images
val: path/to/val/images
test: path/to/test/images

nc: 3  # 类别数量
names: ['longitudinal', 'transverse', 'other']
```

### 6. 模型训练

使用YOLOv8进行模型训练：

```bash
yolo train model=yolov8s.yaml data=data.yaml epochs=100 batch=16
```

### 7. 配置超参数

在训练过程中，可以通过调整`yolov8s.yaml`中的超参数来优化模型性能。

### 8. 模型推理

编写推理代码：

```python
import torch
from PIL import Image
import cv2

model = torch.hub.load('ultralytics/yolov5', 'custom', path='path/to/best.pt')

def detect_image(image_path):
    img = Image.open(image_path)
    results = model(img)
    results.print()
    results.show()

def detect_video(video_path):
    cap = cv2.VideoCapture(video_path)
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        results = model(frame)
        results.render()
        cv2.imshow('Video Detection', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()

# 示例调用
detect_image('path/to/image.jpg')
detect_video('path/to/video.mp4')
```

### 9. 批量推理

对一批图像进行批量推理：

```python
import glob

image_paths = glob.glob('path/to/images/*.jpg')
for image_path in image_paths:
    detect_image(image_path)
```

### 10. 性能评估

评估模型性能：

```python
from sklearn.metrics import classification_report

def evaluate_model(test_images, test_labels):
    true_labels = []
    pred_labels = []

    for img, lbl in zip(test_images, test_labels):
        results = model(img)
        pred_label = results.pandas().xyxy[0]['name'].values[0]
        true_label = lbl.split('.')[0]

        true_labels.append(true_label)
        pred_labels.append(pred_label)

    print(classification_report(true_labels, pred_labels))

# 示例调用
evaluate_model(test_images, test_labels)
```

基于YOLOv8的道路裂缝检测识别系统。

仅供参考，同学

