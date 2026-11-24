import argparse
from contextlib import closing
from pathlib import Path

import cv2
import torch

from Fitting import FlameFitter, FrameFit, TrackingState
from GazeOutput import GazeRenderer, ImageOutput, VideoOutput
from LandmarkDetector import LandmarkDetector


class EyeGaze:
    def __init__(
        self,
        face_model_path,
        eye_model_path,
        flame_model_path,
        embedding_path,
        *,
        device="cuda:0",
        dtype=torch.float32,
    ):
        self.fitter = FlameFitter(
            flame_model_path, embedding_path, device=device, dtype=dtype
        )
        self.detector = LandmarkDetector(
            face_model_path, eye_model_path, device=self.fitter.device
        )
        render_faces_path = Path(flame_model_path).with_name("flame_render_faces.npy")
        self.renderer = GazeRenderer(self.fitter.model, render_faces_path)

    def process_image(self, image_path, output_dir) -> FrameFit | None:
        frame_bgr = cv2.imread(str(image_path))
        if frame_bgr is None:
            raise ValueError(f"无法读取图片 {image_path}")

        landmarks = self.detector.detect_image(frame_bgr)
        fit = self.fitter.fit_frame(landmarks, TrackingState())
        images = self.renderer.render_frame(frame_bgr, fit, landmarks)
        ImageOutput.save(output_dir, images, fit)
        return fit

    def process_video(self, video_path, output_dir) -> list[FrameFit | None]:
        capture = cv2.VideoCapture(str(video_path))
        try:
            fps = capture.get(cv2.CAP_PROP_FPS)
            if not capture.isOpened() or fps <= 0:
                raise ValueError(f"无法读取视频 {video_path}")

            ok, frame_bgr = capture.read()
            if not ok:
                raise ValueError("视频中没有可解码的帧")

            height, width = frame_bgr.shape[:2]
            tracking = TrackingState()
            frames = self.read_video_frames(capture, frame_bgr)
            results = []
            with (
                closing(self.detector.detect_video(frames, fps)) as detections,
                VideoOutput(
                    output_dir,
                    fps,
                    (width, height),
                    eye_crop_frame_size=self.renderer.eye_crop_frame_size,
                ).open() as output,
            ):
                for frame_bgr, landmarks in detections:
                    fit = self.fitter.fit_frame(landmarks, tracking)
                    images = self.renderer.render_frame(frame_bgr, fit, landmarks)
                    output.write_frame(images, fit)
                    results.append(fit)
            return results
        finally:
            capture.release()

    @staticmethod
    def read_video_frames(capture, frame_bgr):
        ok = True
        while ok:
            yield frame_bgr
            ok, frame_bgr = capture.read()


def main():
    parser = argparse.ArgumentParser(
        description="Estimate gaze from an image or video."
    )
    parser.add_argument("input", type=Path, help="Input image or video")
    parser.add_argument(
        "output_dir", type=Path, help="Directory for visualizations and CSV"
    )
    parser.add_argument(
        "--device", default="cuda:0", help="Fitting device (default: cuda:0)"
    )
    args = parser.parse_args()

    assets = Path(__file__).resolve().parent / "assets"
    gaze = EyeGaze(
        assets / "face_landmarker.task",
        assets / "eye_landmarker.onnx",
        assets / "flame_face_model.npz",
        assets / "mediapipe_landmark_embedding.npz",
        device=args.device,
    )
    image_extensions = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
    if args.input.suffix.lower() in image_extensions:
        gaze.process_image(args.input, args.output_dir)
    else:
        gaze.process_video(args.input, args.output_dir)


if __name__ == "__main__":
    main()
