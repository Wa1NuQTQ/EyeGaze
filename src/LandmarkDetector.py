from dataclasses import dataclass
from itertools import count
from pathlib import Path
from zipfile import ZipFile

import cv2
import mediapipe as mp
import numpy as np
import onnxruntime as ort
from mediapipe.tasks.python import BaseOptions, vision


# 单帧时间和原图中的人脸、双眼虹膜关键点。
@dataclass
class FrameObservation:
    time_s: float
    face_xy: np.ndarray | None
    left_iris_xy: np.ndarray | None = None
    right_iris_xy: np.ndarray | None = None


# 一段视频的关键点检测结果，按原片帧号存放。
@dataclass
class VideoLandmarks:
    source: Path
    fps: float
    frames: dict[int, FrameObservation]


# 检测人脸关键点
class FaceLandmarkDetector:
    # 检测人脸框用CPU，视频关键点跟踪用GPU。
    def __init__(self, face_model_path):
        model_path = str(face_model_path)
        with ZipFile(model_path) as bundle:
            detector_model = bundle.read("face_detector.tflite")
        detector_base = BaseOptions(
            model_asset_buffer=detector_model,
            delegate=BaseOptions.Delegate.CPU,
        )
        detector_options = vision.FaceDetectorOptions(base_options=detector_base)
        self.box_detector = vision.FaceDetector.create_from_options(detector_options)

        landmarker_base = BaseOptions(
            model_asset_path=model_path,
            delegate=BaseOptions.Delegate.GPU,
        )
        self.landmarker_options = vision.FaceLandmarkerOptions(
            base_options=landmarker_base,
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
        )

    # 逐帧检测人脸框，再在当前裁剪区域内跟踪关键点。
    def __call__(self, video) -> VideoLandmarks:
        source = Path(video)
        video_path = str(source)
        frames = {}
        previous_center = None
        last_timestamp_ms = -1
        with (
            cv2.VideoCapture(video_path) as capture,
            vision.FaceLandmarker.create_from_options(
                self.landmarker_options
            ) as landmarker,
        ):
            fps = capture.get(cv2.CAP_PROP_FPS)
            source_frames = self.readFrames(capture)
            for frame_index, time_s, frame in source_frames:
                crop, previous_center = self.selectFaceCrop(frame, previous_center)

                face_xy = None
                if crop is not None:
                    timestamp_ms = round(time_s * 1000)
                    timestamp_ms = max(timestamp_ms, last_timestamp_ms + 1)
                    last_timestamp_ms = timestamp_ms
                    face_xy = self.trackFrame(landmarker, frame, crop, timestamp_ms)
                observation = FrameObservation(time_s, face_xy)
                frames[frame_index] = observation

        if not frames:
            raise ValueError(f"视频中没有可解码的帧：{source}")
        clip = VideoLandmarks(source, fps, frames)
        return clip

    # 按原片顺序产出零起始帧号、时间（秒）和 BGR 图像。
    @staticmethod
    def readFrames(capture):
        fps = capture.get(cv2.CAP_PROP_FPS)
        frame_count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        frame_count = int(frame_count)

        frame_indices = count()
        for index in frame_indices:
            ok, frame = capture.read()
            if not ok:
                # 解码失败时读取位置可能停在原处，按原帧号跳到下一帧。
                next_index = index + 1
                if next_index >= frame_count:
                    break
                seek_ok = capture.set(cv2.CAP_PROP_POS_FRAMES, next_index)
                if not seek_ok:
                    break
                continue
            time_s = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if index > 0 and time_s == 0:
                time_s = index / fps
            yield index, time_s, frame

    # 首次选最居中的脸，之后选最接近上一次目标中心的框。
    def selectFaceCrop(self, frame_bgr, previous_center=None):
        image = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image)
        result = self.box_detector.detect(mp_image)
        height, width = image.shape[:2]
        reference_center = previous_center
        if reference_center is None:
            reference_center = (width / 2, height / 2)
        reference_x, reference_y = reference_center
        nearest_distance = float("inf")
        crop = None
        selected_center = previous_center
        for detection in result.detections:
            box = detection.bounding_box
            center_x = box.origin_x + box.width / 2
            center_y = box.origin_y + box.height / 2
            distance = (center_x - reference_x) ** 2 + (center_y - reference_y) ** 2
            if distance >= nearest_distance:
                continue

            nearest_distance = distance
            selected_center = (center_x, center_y)
            # 裁剪边长取人脸框长边的两倍，并限制在原图内。
            half_size = max(box.width, box.height)
            x0 = max(0, round(center_x - half_size))
            y0 = max(0, round(center_y - half_size))
            x1 = min(width, round(center_x + half_size))
            y1 = min(height, round(center_y + half_size))
            crop = (x0, y0, x1, y1)
        return crop, selected_center

    # 跟踪裁剪区域内的人脸关键点
    @staticmethod
    def trackFrame(landmarker, frame_bgr, crop, timestamp_ms):
        x0, y0, x1, y1 = crop
        crop_bgr = frame_bgr[y0:y1, x0:x1]
        image = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image)
        result = landmarker.detect_for_video(mp_image, timestamp_ms)
        faces = result.face_landmarks
        if not faces:
            return None

        crop_h, crop_w = image.shape[:2]
        face_xy = np.array(
            [(point.x * crop_w + x0, point.y * crop_h + y0) for point in faces[0]]
        )
        return face_xy


# 检测双眼虹膜关键点
class EyeLandmarkDetector:
    EYE_SIZE = 128
    IRIS_POINTS = 19
    IRIS_THRESHOLD = 0.65
    MIN_EYE_APERTURE = 0.22

    # 左右以受试者为准，轮廓索引沿用 Face Mesh 的点序。
    RIGHT_APERTURE_POINTS = [33, 133, 159, 145]
    LEFT_APERTURE_POINTS = [263, 362, 386, 374]
    RIGHT_CONTOUR = [
        7,
        33,
        133,
        144,
        145,
        153,
        154,
        155,
        157,
        158,
        159,
        160,
        161,
        163,
        173,
        246,
    ]
    LEFT_CONTOUR = [
        249,
        263,
        362,
        373,
        374,
        380,
        381,
        382,
        384,
        385,
        386,
        387,
        388,
        390,
        398,
        466,
    ]

    def __init__(self, model_path, device):
        model_path = str(model_path)
        options = ort.SessionOptions()
        options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        cuda_provider = ("CUDAExecutionProvider", {"device_id": device.index})
        self.model = ort.InferenceSession(
            model_path,
            sess_options=options,
            providers=[cuda_provider],
            enable_fallback=False,
        )

    # 按帧号回读原片，将虹膜关键点填入已有的人脸记录。
    def __call__(self, clip: VideoLandmarks) -> VideoLandmarks:
        video_path = str(clip.source)
        with cv2.VideoCapture(video_path) as capture:
            source_frames = FaceLandmarkDetector.readFrames(capture)
            for frame_index, _, frame in source_frames:
                observation = clip.frames.get(frame_index)
                if observation is None or observation.face_xy is None:
                    continue
                left_iris_xy, right_iris_xy = self.detectFrame(
                    frame, observation.face_xy
                )
                observation.left_iris_xy = left_iris_xy
                observation.right_iris_xy = right_iris_xy
        return clip

    # 逐眼判断眼睑开合，对睁眼侧解码虹膜热图。
    def detectFrame(self, frame_bgr, face_xy):
        right_open = self.isEyeOpen(face_xy, self.RIGHT_APERTURE_POINTS)
        left_open = self.isEyeOpen(face_xy, self.LEFT_APERTURE_POINTS)
        if not right_open and not left_open:
            return None, None

        right_center = self.eyeCenter(face_xy, self.RIGHT_CONTOUR)
        left_center = self.eyeCenter(face_xy, self.LEFT_CONTOUR)

        eye_distance_px = np.linalg.norm(right_center - left_center)
        half_size = max(1, round(eye_distance_px * 0.33))
        size = half_size * 2
        right_origin = np.rint(right_center).astype(int) - half_size
        left_origin = np.rint(left_center).astype(int) - half_size

        right_input = self.cropEye(frame_bgr, right_origin, size, flip=True)
        left_input = self.cropEye(frame_bgr, left_origin, size, flip=False)
        inputs = {"leye_img_flip": right_input, "reye_img": left_input}
        outputs = self.model.run(None, inputs)
        right_heatmaps, left_heatmaps = outputs[0]

        right_iris_xy = None
        left_iris_xy = None
        if right_open:
            right_iris_xy = self.decodeIris(right_heatmaps, size, right_origin, flip=True)
        if left_open:
            left_iris_xy = self.decodeIris(left_heatmaps, size, left_origin, flip=False)
        return left_iris_xy, right_iris_xy

    # 以上下眼睑距离和内外眼角距离的比值判断同一只眼的开合度。
    @classmethod
    def isEyeOpen(cls, face_xy, aperture_points):
        outer, inner, upper, lower = face_xy[aperture_points]
        eye_width = np.linalg.norm(outer - inner)
        lid_gap = np.linalg.norm(upper - lower)
        is_open = eye_width > 0 and lid_gap > cls.MIN_EYE_APERTURE * eye_width
        return is_open

    # 用眼部轮廓框的中心来定位裁片。
    @staticmethod
    def eyeCenter(face_xy, contour):
        points = face_xy[contour]
        top_left = points.min(axis=0)
        bottom_right = points.max(axis=0)
        center = (top_left + bottom_right) / 2
        return center

    # 裁片越出原图时由 warpAffine 补黑，模型接收归一化的 RGB 图像。
    @classmethod
    def cropEye(cls, frame_bgr, origin, size, flip):
        x, y = origin
        shift = np.float32([[1, 0, -x], [0, 1, -y]])
        crop = cv2.warpAffine(frame_bgr, shift, (size, size), flags=cv2.INTER_NEAREST)
        crop = cv2.resize(crop, (cls.EYE_SIZE, cls.EYE_SIZE))
        if flip:
            crop = cv2.flip(crop, 1)
        crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        crop_nchw = crop_rgb.transpose(2, 0, 1)[None]
        model_input = crop_nchw.astype(np.float32) / 255.0
        return model_input

    # 用热图峰值附近的加权质心估计虹膜点位置。
    @classmethod
    def decodeIris(cls, heatmaps, size, origin, flip):
        heatmaps = heatmaps[: cls.IRIS_POINTS]
        flat_heatmaps = heatmaps.reshape(cls.IRIS_POINTS, -1)
        peak = flat_heatmaps.argmax(axis=1)
        # 用关键点峰值的中位数作为整眼的置信度，低分时记为缺测。
        point_indices = np.arange(cls.IRIS_POINTS)
        peak_scores = flat_heatmaps[point_indices, peak]
        confidence = np.median(peak_scores)
        if confidence < cls.IRIS_THRESHOLD:
            return None

        height, width = heatmaps.shape[-2:]
        grid_y, grid_x = np.ogrid[:height, :width]
        peak_y, peak_x = np.divmod(peak, width)
        radius = 0.1 * (height * width) ** 0.5
        distance_x = grid_x - peak_x[:, None, None]
        distance_y = grid_y - peak_y[:, None, None]
        near_peak = distance_x**2 + distance_y**2 <= radius**2
        weights = np.maximum(heatmaps, 0) * near_peak
        weight_sum = weights.sum(axis=(1, 2), dtype=np.float64)
        weighted_x = (weights * grid_x).sum(axis=(1, 2))
        weighted_y = (weights * grid_y).sum(axis=(1, 2))
        x = peak_x.astype(float)
        y = peak_y.astype(float)
        # 局部没有正权重时，保留峰值坐标。
        has_weight = weight_sum > 0
        np.divide(weighted_x, weight_sum, out=x, where=has_weight)
        np.divide(weighted_y, weight_sum, out=y, where=has_weight)
        x = (x + 0.5) * size / width - 0.5
        y = (y + 0.5) * size / height - 0.5
        if flip:
            x = size - 1 - x
        iris_xy = np.column_stack((x, y)) + origin
        return iris_xy
