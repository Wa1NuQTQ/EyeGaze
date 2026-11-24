from contextlib import closing
from dataclasses import dataclass

import cv2
import mediapipe as mp
import numpy as np
import onnxruntime
import torch


# 眼部landmark
@dataclass(frozen=True)
class EyeLandmarks:
    iris_xy: np.ndarray
    eyelid_xy: np.ndarray


# 人脸与眼部关键点，以及双眼的裁剪图和原图起点
@dataclass(frozen=True)
class FrameLandmarks:
    face_xy: np.ndarray
    left_eye: EyeLandmarks | None
    right_eye: EyeLandmarks | None
    eye_crops: dict[str, tuple[np.ndarray, tuple[int, int]]]


# 人脸landmark检测器
class FaceLandmarkDetector:
    def __init__(self, face_model_path):
        base_options = mp.tasks.BaseOptions(model_asset_path=str(face_model_path))
        self.image_options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=base_options
        )
        self.video_options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
        )

    # 检测图片
    def detect_image(self, frame_bgr):
        image = self.to_mediapipe_image(frame_bgr)
        with mp.tasks.vision.FaceLandmarker.create_from_options(
            self.image_options
        ) as detector:
            faces = detector.detect(image).face_landmarks
        return self.to_pixel_coordinates(faces, frame_bgr.shape)

    # 检测视频
    def detect_video(self, frames, fps):
        with mp.tasks.vision.FaceLandmarker.create_from_options(
            self.video_options
        ) as detector:
            for frame_index, frame_bgr in enumerate(frames):
                image = self.to_mediapipe_image(frame_bgr)
                timestamp_ms = round(frame_index * 1000 / fps)
                faces = detector.detect_for_video(image, timestamp_ms).face_landmarks
                yield frame_bgr, self.to_pixel_coordinates(faces, frame_bgr.shape)

    # 转换为mediapipe需要的图片格式
    @staticmethod
    def to_mediapipe_image(frame_bgr):
        return mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB),
        )

    # 转为图像像素空间坐标
    @staticmethod
    def to_pixel_coordinates(faces, frame_shape):
        if not faces:
            return None

        height, width = frame_shape[:2]
        return np.array(
            [(point.x * width, point.y * height) for point in faces[0]],
            dtype=np.float64,
        )

# 裁剪出眼部局部图
class EyeCrop:
    def __init__(self):
        connections = mp.tasks.vision.FaceLandmarksConnections
        eye_contours = {
            "left_eye": connections.FACE_LANDMARKS_LEFT_EYE,
            "right_eye": connections.FACE_LANDMARKS_RIGHT_EYE,
        }
        self.eye_contour_indices = {
            side: sorted({i for edge in edges for i in (edge.start, edge.end)})
            for side, edges in eye_contours.items()
        }

    # 裁剪函数，先计算眼部中心，然后根据双眼连线距离的0.33倍作为裁剪框的边长
    def crop(self, frame_bgr, face_xy):
        eye_centers = {}
        for side, contour_indices in self.eye_contour_indices.items():
            contour_xy = face_xy[contour_indices]
            eye_centers[side] = (contour_xy.min(axis=0) + contour_xy.max(axis=0)) / 2

        eye_distance = np.linalg.norm(
            eye_centers["left_eye"] - eye_centers["right_eye"]
        )
        half_size = max(1, round(eye_distance * 0.33))
        crop_size = 2 * half_size

        eye_crops = {}
        for side, center_xy in eye_centers.items():
            origin_x, origin_y = np.rint(center_xy).astype(int) - half_size
            shift = np.float32([[1, 0, -origin_x], [0, 1, -origin_y]])
            crop = cv2.warpAffine(
                frame_bgr,
                shift,
                (crop_size, crop_size),
                flags=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
            )
            eye_crops[side] = (crop, (origin_x, origin_y))
        return eye_crops


# 眼部landmark检测器
class EyeLandmarkDetector:
    def __init__(self, eye_model_path, device="cpu"):
        self.eye_inputs = (
            ("right_eye", "leye_img_flip"),
            ("left_eye", "reye_img"),
        )
        self.eye_input_size = (128, 128)
        self.iris_point_count = 19
        self.iris_score_threshold = 0.4

        device = torch.device(device)
        providers = ["CPUExecutionProvider"]
        if device.type == "cuda":
            providers.insert(
                0, ("CUDAExecutionProvider", {"device_id": device.index or 0})
            )
        self.session = onnxruntime.InferenceSession(
            str(eye_model_path), providers=providers
        )

    # 检测函数
    def detect(self, eye_crops):
        heatmaps = self.predict_heatmaps(eye_crops)
        return self.decode_heatmaps(heatmaps, eye_crops)

    # 先检测热图
    def predict_heatmaps(self, eye_crops):
        model_inputs = {}
        for side, input_name in self.eye_inputs:
            crop, _ = eye_crops[side]
            resized = cv2.resize(crop, self.eye_input_size)
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            if side == "right_eye":
                rgb = cv2.flip(rgb, 1)
            model_inputs[input_name] = (
                rgb.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
            )
        return self.session.run(None, model_inputs)[0]

    # 从热图加权平均得到像素关键点，并且过滤掉没有眼睛的眼部裁剪图
    def decode_heatmaps(self, heatmaps, eye_crops):
        heatmap_height, heatmap_width = heatmaps.shape[-2:]
        heatmap_y, heatmap_x = np.ogrid[:heatmap_height, :heatmap_width]
        peak_radius = 0.1 * (heatmap_height * heatmap_width) ** 0.5

        eye_landmarks = {}
        for eye_index, (side, _) in enumerate(self.eye_inputs):
            crop, (origin_x, origin_y) = eye_crops[side]
            crop_height, crop_width = crop.shape[:2]
            eye_heatmaps = heatmaps[eye_index]
            iris_heatmaps = eye_heatmaps[: self.iris_point_count]
            iris_score = np.median(iris_heatmaps.max(axis=(1, 2)))
            if iris_score < self.iris_score_threshold:
                eye_landmarks[side] = None
                continue

            peak_indices = eye_heatmaps.reshape(len(eye_heatmaps), -1).argmax(axis=1)
            peak_rows, peak_columns = np.divmod(peak_indices, heatmap_width)
            distance_x = heatmap_x - peak_columns[:, None, None]
            distance_y = heatmap_y - peak_rows[:, None, None]
            near_peak = distance_x**2 + distance_y**2 <= peak_radius**2
            weights = np.maximum(eye_heatmaps, 0) * near_peak
            weight_sum = weights.sum(axis=(1, 2), dtype=np.float64)
            center_x = np.divide(
                (weights * heatmap_x).sum(axis=(1, 2)),
                weight_sum,
                out=peak_columns.astype(float),
                where=weight_sum > 0,
            )
            center_y = np.divide(
                (weights * heatmap_y).sum(axis=(1, 2)),
                weight_sum,
                out=peak_rows.astype(float),
                where=weight_sum > 0,
            )

            crop_x = (center_x + 0.5) * crop_width / heatmap_width - 0.5
            crop_y = (center_y + 0.5) * crop_height / heatmap_height - 0.5
            if side == "right_eye":
                crop_x = crop_width - 1 - crop_x

            xy = np.column_stack((crop_x + origin_x, crop_y + origin_y))
            eye_landmarks[side] = EyeLandmarks(
                iris_xy=xy[: self.iris_point_count],
                eyelid_xy=xy[self.iris_point_count :],
            )

        return eye_landmarks


# landmark检测器负责组合脸部和眼部的关键点
class LandmarkDetector:
    def __init__(self, face_model_path, eye_model_path, device="cpu"):
        self.face_detector = FaceLandmarkDetector(face_model_path)
        self.eye_crop = EyeCrop()
        self.eye_detector = EyeLandmarkDetector(eye_model_path, device=device)

    def detect_image(self, frame_bgr: np.ndarray) -> FrameLandmarks | None:
        face_xy = self.face_detector.detect_image(frame_bgr)
        return self.detect_eye_landmarks(frame_bgr, face_xy)

    def detect_video(self, frames, fps):
        with closing(self.face_detector.detect_video(frames, fps)) as detections:
            for frame_bgr, face_xy in detections:
                yield frame_bgr, self.detect_eye_landmarks(frame_bgr, face_xy)

    def detect_eye_landmarks(self, frame_bgr, face_xy):
        if face_xy is None:
            return None

        eye_crops = self.eye_crop.crop(frame_bgr, face_xy)
        eyes = self.eye_detector.detect(eye_crops)
        return FrameLandmarks(face_xy, eyes["left_eye"], eyes["right_eye"], eye_crops)
