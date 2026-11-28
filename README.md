# EyeGaze

从普通 RGB 图片或视频中检测人脸和虹膜关键点，拟合 FLAME 人脸及左右眼球，输出每只眼在头部坐标系和相机坐标系中的三维注视方向。

## 创建环境

```powershell
conda env create -f environment.yml
conda activate eyegaze
```

## 运行

第一个参数是图片或视频路径，第二个参数是输出目录。

```powershell
python EyeGaze.py data/input.png outputs/image
python EyeGaze.py data/input.mp4 outputs/video
```

默认使用`cuda:0`，可用`--device`来使用不同设备。

## 输出示例

示例使用 NASA 宇航员 Eileen Collins 的公开肖像，并合成一只手遮住她的右眼。下文的左右都按人物自身区分，人物的右眼在画面左侧。[NASA 原始肖像](https://www.nasa.gov/image-detail/amf-s99-00858/)

### 人脸与眼部关键点

![原图上的人脸、虹膜和眼睑检测点](docs/example-output/face_landmarks.png)

蓝色是 MediaPipe 检测到的人脸点，粉色和黄色分别是通过检测的虹膜点和眼睑点。

### 眼部裁剪图

![左侧是被遮挡的右眼，右侧是带关键点和注视方向的左眼](docs/example-output/eye_crops.png)

粉色是虹膜点，黄色是眼睑点。每只可见眼绘制 19 个虹膜点和 24 个眼睑点，遮挡眼保留裁剪图并标记 `occluded`。

### 重建FLAME脸部和眼球

![FLAME 脸部和眼球网格](docs/example-output/flame_mesh.png)

### 注视方向

![原图注视方向标记](docs/example-output/gaze.png)

### 注视方向CSV

```csv
left_x,left_y,left_z,right_x,right_y,right_z,left_occluded,right_occluded,left_camera_x,left_camera_y,left_camera_z,right_camera_x,right_camera_y,right_camera_z
```

`gaze.csv` 每帧一行。`left_x` 至 `right_z` 是头部坐标系中的分量，`left_camera_x` 至 `right_camera_z` 是用该帧头部旋转换算出的相机坐标系分量。两组方向均为三维单位向量。相机坐标系的 X 轴朝画面右方，Y 轴朝画面下方，Z 轴沿镜头朝向指向场景。

单眼遮挡时，对应标记为 `1`，该眼在两个坐标系中的方向均留空。无人脸的帧整行留空。
