from pathlib import Path

import torch

from .Fitting import EyeFitter, FaceFitter, FlameModel
from .LandmarkDetector import EyeLandmarkDetector, FaceLandmarkDetector


# 按整段视频依次运行关键点检测和拟合的四个阶段。
class Reconstruction:
    def __init__(self):
        models = Path(__file__).resolve().parents[1] / "models"
        cuda_device = torch.device("cuda:0")
        cpu_device = torch.device("cpu")
        self.face_detector = FaceLandmarkDetector(models / "face_landmarker.task")
        self.eye_detector = EyeLandmarkDetector(models / "eye_landmarker.onnx", cuda_device)
        model = FlameModel(
            models / "flame_face_model.npz",
            models / "mediapipe_landmark_embedding.npz",
            device=cpu_device,
        )
        self.face_fitter = FaceFitter(model)
        self.eye_fitter = EyeFitter(model)

    # 依次检测人脸和虹膜关键点，再拟合人脸和双眼。
    def __call__(self, video):
        face_landmarks = self.face_detector(video)
        landmarks = self.eye_detector(face_landmarks)
        face_fits = self.face_fitter(landmarks)
        result = self.eye_fitter(landmarks, face_fits)
        return result
