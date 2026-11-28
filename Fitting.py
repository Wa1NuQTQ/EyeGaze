from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


# 眼球在头部坐标系中的球心、半径和顶点
@dataclass(frozen=True, eq=False)
class EyeGeometry:
    center_head: torch.Tensor
    radius: torch.Tensor
    vertices_head: torch.Tensor


# 单眼拟合结果，保存头部与相机坐标系的注视方向，遮挡时转角和方向为空
@dataclass(frozen=True, eq=False)
class EyeFit:
    geometry: EyeGeometry
    angles_rad: torch.Tensor | None
    direction_head: torch.Tensor | None
    direction_camera: torch.Tensor | None


# 当前帧的人脸参数与双眼拟合结果
@dataclass(frozen=True, eq=False)
class FrameFit:
    """头姿依次为 XYZ 欧拉角（弧度）、对数尺度、XY 像素平移。"""

    head_pose: torch.Tensor
    shape_coefficients: torch.Tensor
    expression_coefficients: torch.Tensor
    left_eye: EyeFit
    right_eye: EyeFit


# 保存最近一次有效拟合，以及每只眼最近一次有效转角
@dataclass(eq=False)
class TrackingState:
    """每张图片或每段视频独立使用一份，漏检时保留最近的有效参数。"""

    previous_fit: FrameFit | None = None
    last_left_angles: torch.Tensor | None = None
    last_right_angles: torch.Tensor | None = None


# 逐帧拟合入口，先拟合人脸，再分别拟合左右眼
class FlameFitter:
    def __init__(self, model_path, embedding_path, device="cpu", dtype=torch.float32):
        self.model = FlameModel(model_path, embedding_path, device=device, dtype=dtype)
        self.device = self.model.vertices.device
        self.face_fitter = FaceFitter(self.model)
        self.eye_fitter = EyeFitter(self.model)

    # 拟合当前帧，并保存下一帧需要沿用的参数
    @torch.no_grad()
    def fit_frame(self, landmarks, tracking: TrackingState) -> FrameFit | None:
        if landmarks is None:
            return None

        previous = tracking.previous_fit
        head_pose, shape, expression = self.face_fitter.fit_face_parameters(
            landmarks.face_xy, previous
        )
        if previous is None:
            left_geometry = self.eye_fitter.estimate_eye_geometry(
                "left_eye", shape, expression
            )
            right_geometry = self.eye_fitter.estimate_eye_geometry(
                "right_eye", shape, expression
            )
        else:
            left_geometry = previous.left_eye.geometry
            right_geometry = previous.right_eye.geometry

        camera_axes = FlameModel.camera_axes(head_pose[:3])
        scale = head_pose[3].exp()
        translation = head_pose[4:6]
        left_eye = self.eye_fitter.fit_eye(
            "left_eye",
            landmarks.left_eye,
            camera_axes,
            scale,
            translation,
            left_geometry,
            tracking.last_left_angles,
        )
        right_eye = self.eye_fitter.fit_eye(
            "right_eye",
            landmarks.right_eye,
            camera_axes,
            scale,
            translation,
            right_geometry,
            tracking.last_right_angles,
        )
        result = FrameFit(head_pose, shape, expression, left_eye, right_eye)
        tracking.previous_fit = result
        if left_eye.angles_rad is not None:
            tracking.last_left_angles = left_eye.angles_rad
        if right_eye.angles_rad is not None:
            tracking.last_right_angles = right_eye.angles_rad
        return result


# 拟合头姿、脸型和表情
class FaceFitter:
    def __init__(self, model):
        self.model = model
        self.reprojection_tolerance_px = 0.03
        stable_indices = (
            33, 133, 263, 362, 168, 6, 197, 195, 5, 4, 129, 98, 97, 2, 326, 327, 358,
        )
        device = model.vertices.device
        self.anchor_indices = torch.as_tensor(
            np.flatnonzero(np.isin(model.mediapipe_indices, stable_indices)),
            device=device,
        )
        self.anchor_points = model.neutral_landmarks[self.anchor_indices]
        self.rotation_epsilon = 1e-3  # 弧度
        options = {"device": device, "dtype": model.vertices.dtype}
        self.rotation_offsets = torch.eye(3, **options) * self.rotation_epsilon
        self.translation_jacobian = torch.eye(2, **options).expand(
            len(self.anchor_points), 2, 2
        )
        self.landmark_beta = 3.0

    # 首个有效帧初始化人脸参数，之后沿用最近一次有效拟合的脸型和初值
    def fit_face_parameters(self, face_xy, previous: FrameFit | None):
        target_xy = self.model.neutral_landmarks.new_tensor(
            face_xy[self.model.mediapipe_indices]
        )
        if previous is None:
            head_pose = self.estimate_initial_head_pose(target_xy)
            shape = target_xy.new_zeros(self.model.landmark_shape_directions.shape[-1])
            expression = target_xy.new_zeros(
                self.model.landmark_expression_directions.shape[-1]
            )
        else:
            head_pose = previous.head_pose
            shape = previous.shape_coefficients
            expression = previous.expression_coefficients

        head_pose = self.fit_head_pose(target_xy, head_pose)
        if previous is None:
            shape = self.fit_face_shape(target_xy, head_pose, shape, expression)
        expression = self.fit_expression(target_xy, head_pose, shape, expression)
        return head_pose, shape, expression

    # 用眼角和鼻部等锚点估计头姿初值
    def estimate_initial_head_pose(self, target_xy):
        target_anchors = target_xy[self.anchor_indices]
        reference_anchors = FlameModel.transform_to_camera(
            self.anchor_points, target_anchors.new_zeros(6)
        )
        target_center = target_anchors.mean(dim=0)
        reference_center = reference_anchors.mean(dim=0)
        transform = torch.linalg.lstsq(
            reference_anchors - reference_center, target_anchors - target_center
        ).solution.T
        u, scales, vh = torch.linalg.svd(transform, full_matrices=False)
        image_axes = u @ vh
        depth_axis = torch.linalg.cross(image_axes[0], image_axes[1])
        angles = torch.stack(
            (
                torch.atan2(depth_axis[1], depth_axis[2]),
                torch.atan2(-depth_axis[0], torch.linalg.vector_norm(image_axes[:, 0])),
                torch.atan2(image_axes[1, 0], image_axes[0, 0]),
            )
        )
        scale = scales.mean()
        translation = target_center - scale * (image_axes @ reference_center)
        return torch.cat((angles, scale.log().reshape(1), translation))

    # 优化位姿
    def fit_head_pose(self, target_xy, head_pose):
        model_anchors = self.anchor_points
        target_anchors = target_xy[self.anchor_indices]
        for _ in range(8):
            angles = head_pose[:3]
            scale = head_pose[3].exp()
            image_axes = FlameModel.camera_axes(angles)[:2]
            scaled_anchors = scale * (model_anchors @ image_axes.T)
            projected_anchors = scaled_anchors + head_pose[4:6]

            perturbed_axes = FlameModel.camera_axes(angles + self.rotation_offsets)[:, :2]
            rotation_jacobian = scale * torch.einsum(
                "nc,kdc->ndk",
                model_anchors,
                (perturbed_axes - image_axes) / self.rotation_epsilon,
            )
            jacobian = torch.cat(
                (rotation_jacobian, scaled_anchors[..., None], self.translation_jacobian),
                dim=-1,
            ).flatten(0, 1)
            residual = target_anchors - projected_anchors
            step = WeightedLeastSquares.solve_step(
                jacobian, residual.flatten(), self.landmark_beta
            )
            # 限制单次转动和对数尺度更新的幅度。
            step = step / (step[:4].abs().max() / 0.35).clamp_min(1)
            head_pose = head_pose + step
            if (jacobian @ step).abs().max() < self.reprojection_tolerance_px:
                break
        return head_pose

    # 拟合脸型
    def fit_face_shape(self, target_xy, head_pose, shape, expression):
        fixed_landmarks = (
            self.model.neutral_landmarks
            + self.model.landmark_expression_directions @ expression
        )
        return self.fit_landmark_coefficients(
            target_xy, head_pose, fixed_landmarks,
            self.model.landmark_shape_directions, shape, prior=2.0,
        )

    # 拟合表情
    def fit_expression(self, target_xy, head_pose, shape, expression):
        fixed_landmarks = (
            self.model.neutral_landmarks
            + self.model.landmark_shape_directions @ shape
        )
        return self.fit_landmark_coefficients(
            target_xy, head_pose, fixed_landmarks,
            self.model.landmark_expression_directions, expression, prior=3.0,
        )

    # 拟合参数
    def fit_landmark_coefficients(
        self, target_xy, head_pose, fixed_landmarks, directions, coefficients, prior
    ):
        projection_axes = head_pose[3].exp() * FlameModel.camera_axes(head_pose[:3])[:2]
        projected_directions = torch.einsum(
            "dc,nck->ndk", projection_axes, directions
        ).flatten(0, 1)
        projected_landmarks = fixed_landmarks @ projection_axes.T + head_pose[4:6]
        target_offset = (target_xy - projected_landmarks).flatten()
        penalty = 2 * (prior * self.landmark_beta) ** 2
        for _ in range(6):
            residual = target_offset - projected_directions @ coefficients
            step = WeightedLeastSquares.solve_step(
                projected_directions, residual, self.landmark_beta, penalty, coefficients
            )
            coefficients = coefficients + step
            if (projected_directions @ step).abs().max() < self.reprojection_tolerance_px:
                break
        return coefficients


# 用虹膜关键点分别拟合左右眼的转角
class EyeFitter:
    def __init__(self, model):
        self.model = model
        self.reprojection_tolerance_px = 0.03
        self.angle_tolerance_rad = 0.001
        phase = torch.arange(
            19, dtype=model.vertices.dtype, device=model.vertices.device
        ) * (2 * torch.pi / 19)
        self.iris_phase = {"left_eye": torch.pi + phase, "right_eye": -phase}
        self.angle_epsilon = 1e-3  # 弧度
        eps = self.angle_epsilon
        self.angle_offsets = phase.new_tensor([[0.0, 0.0], [eps, 0.0], [0.0, eps]])

    # 用 FLAME 眼球顶点估计球心和半径
    def estimate_eye_geometry(self, side, shape, expression):
        vertices = self.model.deform_vertices(
            self.model.eye_vertex_slices[side], shape, expression
        )
        sphere_system = torch.column_stack((2 * vertices, torch.ones_like(vertices[:, 0])))
        squared_norms = vertices.square().sum(dim=1)
        center = torch.linalg.lstsq(sphere_system, squared_norms).solution[:3]
        radius = torch.linalg.vector_norm(vertices - center, dim=1).mean()
        return EyeGeometry(center, radius, vertices)

    # 有虹膜关键点时拟合单眼并计算三维注视方向
    def fit_eye(
        self, side, landmarks, camera_axes, scale, translation, geometry, initial_angles
    ):
        if landmarks is None:
            return EyeFit(geometry, None, None, None)
        projection_axes = scale * camera_axes[:2]
        angles = self.fit_eye_rotation(
            side, landmarks.iris_xy, projection_axes, translation, geometry, initial_angles
        )
        direction_head = self.angles_to_head_direction(angles)
        direction_camera = direction_head @ camera_axes.T
        return EyeFit(geometry, angles, direction_head, direction_camera)

    # 固定头姿，让虹膜圆环的投影贴合检测到的虹膜点
    def fit_eye_rotation(self, side, iris_xy, axes, translation, geometry, initial_angles):
        target_xy = axes.new_tensor(iris_xy)
        projected_eye_center = geometry.center_head @ axes.T + translation
        target_local = target_xy - projected_eye_center
        angles = axes.new_zeros(2) if initial_angles is None else initial_angles
        for _ in range(12):
            iris_rings = self.iris_ring_offsets(
                side, geometry.radius, angles + self.angle_offsets
            )
            projected_rings = iris_rings @ axes.T
            projected_iris = projected_rings[0]
            # 分别微调水平角和俯仰角，用投影差分估计雅可比矩阵。
            jacobian = (
                (projected_rings[1:] - projected_iris) / self.angle_epsilon
            ).flatten(1).T
            residual = (target_local - projected_iris).flatten()
            step = WeightedLeastSquares.solve_step(jacobian, residual, beta=1.0)
            step = step / (step.abs().max() / 0.35).clamp_min(1)
            angles = angles + step
            # 侧视时投影变化很小，仍需检查角度是否收敛。
            pixel_change = (jacobian @ step).abs().max()
            angle_change = step.abs().max()
            if (pixel_change < self.reprojection_tolerance_px) & (
                angle_change < self.angle_tolerance_rad
            ):
                break
        return angles

    # 根据转角计算虹膜圆环各点相对于眼球中心的位置
    def iris_ring_offsets(self, side, radius, angles_rad):
        direction = self.angles_to_head_direction(angles_rad)
        yaw = angles_rad[..., 0]
        horizontal = torch.stack((yaw.cos(), torch.zeros_like(yaw), -yaw.sin()), dim=-1)
        vertical = torch.linalg.cross(direction, horizontal)
        phase = self.iris_phase[side][:, None]
        circle = (
            phase.cos() * horizontal[..., None, :]
            + phase.sin() * vertical[..., None, :]
        )
        return radius * (
            np.cos(self.model.iris_angle) * direction[..., None, :]
            + np.sin(self.model.iris_angle) * circle
        )

    # 将水平角和俯仰角换算为头部坐标系里的单位向量
    @staticmethod
    def angles_to_head_direction(angles_rad):
        yaw, pitch = angles_rad.unbind(-1)
        return torch.stack(
            (yaw.sin() * pitch.cos(), pitch.sin(), yaw.cos() * pitch.cos()), dim=-1
        )


# FLAME 模型的变形、关键点映射和投影
class FlameModel:
    # 加载模型和关键点映射，准备拟合所用的变形基底
    def __init__(self, model_path, embedding_path, device="cpu", dtype=torch.float32):
        self.eye_vertex_slices = {
            "left_eye": slice(3931, 4477),
            "right_eye": slice(4477, 5023),
        }
        self.iris_angle = 0.42  # 弧度

        options = {"dtype": dtype, "device": device}
        with np.load(model_path) as model:
            self.vertices = torch.as_tensor(model["template_head"], **options)
            self.shape_directions = torch.as_tensor(model["shape_directions"], **options)
            self.expression_directions = torch.as_tensor(
                model["expression_directions"], **options
            )
            faces = torch.as_tensor(model["faces"], dtype=torch.long, device=device)

        with np.load(embedding_path) as mapping:
            self.mediapipe_indices = mapping["landmark_indices"]
            face_indices = torch.as_tensor(
                mapping["lmk_face_idx"], dtype=torch.long, device=device
            )
            landmark_triangles = faces[face_indices]
            weights = torch.as_tensor(mapping["lmk_b_coords"], **options)

        self.neutral_landmarks = torch.einsum(
            "nv,nv...->n...", weights, self.vertices[landmark_triangles]
        )
        self.landmark_shape_directions = torch.einsum(
            "nv,nv...->n...", weights, self.shape_directions[landmark_triangles]
        )
        self.landmark_expression_directions = torch.einsum(
            "nv,nv...->n...", weights, self.expression_directions[landmark_triangles]
        )

    # 根据脸型和表情系数，计算指定顶点变形后的位置
    def deform_vertices(self, indices, shape_coefficients, expression_coefficients):
        return (
            self.vertices[indices]
            + self.shape_directions[indices] @ shape_coefficients
            + self.expression_directions[indices] @ expression_coefficients
        )

    # 计算变形后的人脸三维关键点
    def face_landmarks_3d(self, shape_coefficients, expression_coefficients):
        return (
            self.neutral_landmarks
            + self.landmark_shape_directions @ shape_coefficients
            + self.landmark_expression_directions @ expression_coefficients
        )

    # 将头部坐标系中的三维点投影到原图
    @staticmethod
    def project_to_image(points_head, head_pose):
        points_camera = FlameModel.transform_to_camera(points_head, head_pose)
        return FlameModel.camera_to_image(points_camera, head_pose)

    # 将三维点旋转到相机坐标系
    @staticmethod
    def transform_to_camera(points_head, head_pose):
        return points_head @ FlameModel.camera_axes(head_pose[:3]).T

    # 用弱透视的尺度和平移把相机坐标转换为图像像素
    @staticmethod
    def camera_to_image(points_camera, head_pose):
        return head_pose[3].exp() * points_camera[:, :2] + head_pose[4:6]

    # 按 XYZ 欧拉角构造从头部到相机的旋转矩阵
    @staticmethod
    def camera_axes(angles_rad):
        # Rz @ Ry @ Rx，列符号将 FLAME 的正面坐标转换到相机坐标。
        x, y, z = angles_rad.unbind(-1)
        sx, sy, sz = x.sin(), y.sin(), z.sin()
        cx, cy, cz = x.cos(), y.cos(), z.cos()
        rows = (
            cz * cy,
            sz * cx - cz * sy * sx,
            -sz * sx - cz * sy * cx,
            sz * cy,
            -cz * cx - sz * sy * sx,
            cz * sx - sz * sy * cx,
            -sy,
            -cy * sx,
            -cy * cx,
        )
        return torch.stack(rows, dim=-1).reshape(*angles_rad.shape[:-1], 3, 3)


# 加权最小二乘求解器
class WeightedLeastSquares:
    @staticmethod
    def solve_step(jacobian, residual, beta, penalty=0.0, parameters=None):
        # SmoothL1 的局部加权最小二乘。阻尼用于稳定近退化的线性系统。
        weights = beta / residual.abs().clamp_min(beta)
        weighted_transpose = jacobian.T * weights
        normal_matrix = weighted_transpose @ jacobian
        right_hand_side = weighted_transpose @ residual
        if parameters is not None:
            right_hand_side = right_hand_side - penalty * parameters
        diagonal = normal_matrix.diagonal()
        diagonal.add_(diagonal * 1e-5 + 1e-6 + penalty)
        return torch.linalg.solve_ex(normal_matrix, right_hand_side).result
