# EyeGaze

EyeGaze 从一段正面 RGB 视频估计双眼相对头部和相机的水平角、俯仰角，生成用于人工复核的视频、九宫格和选帧表。输入可以包含不同方向的注视和左右眼交替遮盖。

## 配置环境
```bash
conda env create -f environment.yml
conda activate eyegaze
```

## 运行

```bash
python EyeGaze.py docs/demo/input.mp4 outputs/demo
```

一次复核处理一个视频。程序用上下眼睑间距与眼角宽度的比值，逐眼估计开合度。开合度大于 22% 且虹膜热图通过置信度筛选时，才拟合该眼的眼位。

九方位从双眼角度齐全的帧中选取，左右眼遮盖基准从同一段视频中选取。缺少候选的位置留空。

## 输出文件

| 文件 | 内容 |
| --- | --- |
| `review.mp4` | 逐帧人脸、眉眼裁图、视线箭头和双眼角度。闭眼侧的角度和箭头留空。 |
| `eyes.png` | 入选方位的眉眼原图 |
| `gaze.png` | 同一组方位的视线标注图 |
| `selected.csv` | 方向帧和遮盖基准帧的原片帧号、时间及双眼角度 |

## 公开示例

### 输入视频

https://github.com/user-attachments/assets/ae4375ca-c6a0-48d6-a18a-0043090fcffc

### 对应的复核输出

https://github.com/user-attachments/assets/f4bf4e0f-7ed1-40ef-877b-24abca4563e6

![EyeGaze 保存的眉眼九宫格](docs/demo/eyes.png)

![EyeGaze 生成的视线九宫格](docs/demo/gaze.png)
