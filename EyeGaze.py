import argparse

from review.pipeline import ReviewPipeline
from src.reconstruction import Reconstruction


# 处理一次眼球运动估计
class EyeGaze:
    def __init__(self):
        self.reconstruction = Reconstruction()
        self.review_pipeline = ReviewPipeline()

    # 重建输入视频，再生成复核结果。
    def __call__(self, video, output):
        result = self.reconstruction(video)
        self.review_pipeline(result, output)

    # 命令行接收一段视频和一个输出目录。
    @staticmethod
    def main():
        parser = argparse.ArgumentParser(description="生成眼球运动复核结果")
        parser.add_argument("video", help="原视频")
        parser.add_argument("output", help="新输出目录")
        args = parser.parse_args()

        eye_gaze = EyeGaze()
        eye_gaze(args.video, args.output)


if __name__ == "__main__":
    EyeGaze.main()
