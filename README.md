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

一次复核处理一个视频，从同一段里选取九个方向和左右眼遮盖基准。缺少候选的位置留空。

## 输出文件

| 文件 | 内容 |
| --- | --- |
| `review.mp4` | 逐帧人脸、眉眼裁图、视线和双眼角度 |
| `eyes.png` | 入选方位的眉眼原图 |
| `gaze.png` | 同一组方位的视线标注图 |
| `selected.csv` | 方向帧和遮盖基准帧的原片帧号、时间及双眼角度 |

## 公开示例

[复核视频](docs/demo/review.mp4) · [选帧表](docs/demo/selected.csv)

![EyeGaze 保存的眉眼九宫格](docs/demo/eyes.png)

![EyeGaze 生成的视线九宫格](docs/demo/gaze.png)
