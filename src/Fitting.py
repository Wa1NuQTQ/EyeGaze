from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .LandmarkDetector import VideoLandmarks


# 头部坐标系中的眼球球心和半径。
@dataclass(frozen=True, eq=False)
class EyeGeometry:
    center_head: torch.Tensor
    radius: torch.Tensor


# 单眼几何、水平和俯仰转角（弧度），以及头部和相机坐标系中的单位注视方向。
@dataclass(frozen=True, eq=False)
class EyeFit:
    geometry: EyeGeometry
    angles_rad: torch.Tensor | None
    direction_head: torch.Tensor | None
    direction_camera: torch.Tensor | None


# 当前帧的头姿和表情，以及首个有效帧标定的脸型。
@dataclass(frozen=True, eq=False)
class FaceFit:
    head_pose: torch.Tensor
    shape_coefficients: torch.Tensor
    expression_coefficients: torch.Tensor


# 单帧的人脸和双眼拟合结果。
@dataclass(frozen=True, eq=False)
class FrameFit(FaceFit):
    left_eye: EyeFit
    right_eye: EyeFit


# 单帧时间（秒）、原图人脸像素坐标和眼位拟合结果。
@dataclass
class FrameResult:
    time_s: float
    face_xy: np.ndarray | None
    fit: FrameFit | None


# 一段视频的重建结果，按原片帧号存放。
@dataclass
class VideoResult:
    source: Path
    fps: float
    iris_angle_rad: float
    frames: dict[int, FrameResult]


# 拟合头姿、脸型和表情。
class FaceFitter:
    # 选取眼角和鼻部等关键点作为头姿拟合的固定锚点。
    def __init__(self, model):
        self.model = model
        stable_indices = (
            33,
            133,
            263,
            362,
            168,
            6,
            197,
            195,
            5,
            4,
            129,
            98,
            97,
            2,
            326,
            327,
            358,
        )
        device = model.vertices.device
        anchor_mask = np.isin(model.mediapipe_indices, stable_indices)
        self.anchor_indices = torch.as_tensor(
            np.flatnonzero(anchor_mask), device=device
        )
        self.anchor_points = model.neutral_landmarks[self.anchor_indices]
        self.landmark_beta = 3.0

    # 逐帧拟合头姿和表情，在首个有效帧标定脸型。
    def __call__(self, clip: "VideoLandmarks") -> dict[int, FaceFit]:
        fits = {}
        previous = None
        for index, frame in clip.frames.items():
            if frame.face_xy is None:
                continue
            face_fit = self.fitFace(frame.face_xy, previous)
            fits[index] = face_fit
            previous = face_fit
        return fits

    # 首帧拟合头姿、脸型和表情，后续沿用脸型并更新头姿和表情。
    @torch.inference_mode()
    def fitFace(self, face_xy: np.ndarray, previous: FaceFit | None) -> FaceFit:
        mapped_landmarks = face_xy[self.model.mediapipe_indices]
        target_xy = self.anchor_points.new_tensor(mapped_landmarks)
        target_anchors = target_xy[self.anchor_indices]
        shape = None
        initial_expression = None
        if previous is None:
            initial_pose = self.estimateInitialHeadPose(target_anchors)
        else:
            initial_pose = previous.head_pose
            shape = previous.shape_coefficients
            initial_expression = previous.expression_coefficients

        head_pose = self.fitHeadPose(target_anchors, initial_pose)
        camera_axes, scale, translation = FlameModel.projectionParameters(head_pose)
        projection_axes = scale * camera_axes[:2]

        neutral = self.model.neutral_landmarks
        shape_basis = self.model.landmark_shape_directions
        if shape is None:
            shape = self.fitCoefficients(
                target_xy, projection_axes, translation, neutral, shape_basis, prior=2.0
            )

        fixed_landmarks = neutral + shape_basis @ shape
        expression_basis = self.model.landmark_expression_directions
        expression = self.fitCoefficients(
            target_xy,
            projection_axes,
            translation,
            fixed_landmarks,
            expression_basis,
            prior=3.0,
            initial_coefficients=initial_expression,
        )
        face_fit = FaceFit(head_pose, shape, expression)
        return face_fit

    # 用眼角和鼻部等稳定锚点估计头姿初值。
    def estimateInitialHeadPose(self, target_anchors):
        neutral_axes = self.anchor_points.new_tensor((1, -1, -1))
        reference_anchors = self.anchor_points * neutral_axes
        target_center = target_anchors.mean(dim=0)
        reference_center = reference_anchors.mean(dim=0)
        centered_target = target_anchors - target_center
        centered_reference = reference_anchors - reference_center
        transform = torch.linalg.lstsq(centered_reference, centered_target).solution.T
        u, scales, vh = torch.linalg.svd(transform, full_matrices=False)
        image_axes = u @ vh
        depth_axis = torch.linalg.cross(image_axes[0], image_axes[1])
        x_angle = torch.atan2(depth_axis[1], depth_axis[2])
        y_angle = torch.atan2(
            -depth_axis[0], torch.linalg.vector_norm(image_axes[:, 0])
        )
        z_angle = torch.atan2(image_axes[1, 0], image_axes[0, 0])
        angles = torch.stack((x_angle, y_angle, z_angle))
        scale = scales.mean()
        translation = target_center - scale * (image_axes @ reference_center)
        log_scale = scale.log().reshape(1)
        head_pose = torch.cat((angles, log_scale, translation))
        return head_pose

    # 用中性脸的稳定锚点细化头部旋转、尺度和原图平移。
    def fitHeadPose(self, target_anchors, head_pose):
        def linearize(pose):
            projected_anchors, jacobian = self.projectAnchors(pose)
            residual = (target_anchors - projected_anchors).flatten()
            return residual, jacobian

        head_pose = WeightedLeastSquares.fit(
            head_pose,
            linearize,
            beta=self.landmark_beta,
            iterations=8,
            bounded_parameters=4,
        )
        return head_pose

    # 投影锚点并计算 XYZ 欧拉角、对数尺度和 XY 平移的解析导数。
    def projectAnchors(self, head_pose):
        angles = head_pose[:3]
        camera_axes, scale, translation = FlameModel.projectionParameters(head_pose)
        camera_points = self.anchor_points @ camera_axes.T
        scaled_points = scale * camera_points
        image_anchors = scaled_points[:, :2]
        projected_anchors = image_anchors + translation

        x, y, z = self.anchor_points.unbind(-1)
        x_tangent = torch.stack((torch.zeros_like(x), -z, y), dim=-1)
        camera_x_tangent = x_tangent @ camera_axes.T
        x_derivative = scale * camera_x_tangent[:, :2]
        z_angle = angles[2]
        y_direction = torch.stack((z_angle.cos(), z_angle.sin()))
        y_derivative = scaled_points[:, 2:3] * y_direction
        z_derivative = torch.stack((-image_anchors[:, 1], image_anchors[:, 0]), dim=-1)
        pose_derivatives = torch.stack(
            (x_derivative, y_derivative, z_derivative, image_anchors),
            dim=-1,
        )
        translation_derivatives = torch.eye(2, dtype=angles.dtype, device=angles.device)
        translation_derivatives = translation_derivatives.expand(
            len(image_anchors), 2, 2
        )
        jacobian = torch.cat((pose_derivatives, translation_derivatives), dim=-1)
        jacobian = jacobian.flatten(0, 1)
        return projected_anchors, jacobian

    # 固定头姿和另一组形变，沿用传入的初值或从零开始拟合系数。
    def fitCoefficients(
        self,
        target_xy,
        projection_axes,
        translation,
        fixed_landmarks,
        directions,
        prior,
        initial_coefficients=None,
    ):
        jacobian = projection_axes @ directions
        jacobian = jacobian.flatten(0, 1)
        projected_landmarks = fixed_landmarks @ projection_axes.T + translation
        target_offset = (target_xy - projected_landmarks).flatten()
        penalty = 2 * (prior * self.landmark_beta) ** 2
        coefficients = initial_coefficients
        if coefficients is None:
            coefficients = target_xy.new_zeros(directions.shape[-1])

        def linearize(values):
            residual = target_offset - jacobian @ values
            return residual, jacobian

        coefficients = WeightedLeastSquares.fit(
            coefficients,
            linearize,
            beta=self.landmark_beta,
            iterations=6,
            penalty=penalty,
        )
        return coefficients


# 用虹膜关键点拟合单眼转角。
class EyeFitter:
    # 按虹膜检测点的顺序生成左右眼的单位圆环。
    def __init__(self, model):
        self.model = model
        phase = torch.arange(
            19, dtype=model.vertices.dtype, device=model.vertices.device
        ) * (2 * torch.pi / 19)
        # 采样相位与检测点顺序一致，单位圆环的半径和前向偏移由虹膜半张角确定。
        iris_phases = {"left_eye": torch.pi + phase, "right_eye": -phase}
        ring_radius = np.sin(model.iris_angle)
        ring_depth = torch.full_like(phase, np.cos(model.iris_angle))
        self.iris_rings = {}
        for side, phase in iris_phases.items():
            ring_x = ring_radius * phase.cos()
            ring_y = ring_radius * phase.sin()
            ring = torch.stack((ring_x, ring_y, ring_depth), dim=-1)
            self.iris_rings[side] = ring

    # 首个有效人脸帧标定眼球，上一次有效眼位作为下一次拟合的初值。
    @torch.inference_mode()
    def __call__(
        self, clip: "VideoLandmarks", face_fits: dict[int, FaceFit]
    ) -> VideoResult:
        frames = {}
        eye_geometries = {}
        last_angles = {}
        for index, frame in clip.frames.items():
            frame_result = FrameResult(frame.time_s, frame.face_xy, None)
            frames[index] = frame_result
            face_fit = face_fits.get(index)
            if face_fit is None:
                continue

            shape = face_fit.shape_coefficients
            expression = face_fit.expression_coefficients
            head_pose = face_fit.head_pose
            observations = (
                ("left_eye", frame.left_iris_xy),
                ("right_eye", frame.right_iris_xy),
            )
            eyes = []
            for side, iris_xy in observations:
                geometry = eye_geometries.get(side)
                if geometry is None:
                    geometry = self.estimateEyeGeometry(side, shape, expression)
                    eye_geometries[side] = geometry
                initial_angles = last_angles.get(side)
                eye = self.fitEye(side, iris_xy, head_pose, geometry, initial_angles)
                if eye.angles_rad is not None:
                    last_angles[side] = eye.angles_rad
                eyes.append(eye)
            left_eye, right_eye = eyes
            frame_result.fit = FrameFit(
                head_pose, shape, expression, left_eye, right_eye
            )
        result = VideoResult(clip.source, clip.fps, self.model.iris_angle, frames)
        return result

    # 从形变后的眼球顶点求球心，再以顶点到球心的平均距离为半径。
    def estimateEyeGeometry(self, side, shape, expression):
        vertices = self.model.deformVertices(
            self.model.eye_vertex_slices[side], shape, expression
        )
        # 展开球面方程，将半径平方与球心平方范数之差合并为常数项。
        constant_column = torch.ones_like(vertices[:, 0])
        sphere_system = torch.column_stack((2 * vertices, constant_column))
        squared_norms = vertices.square().sum(dim=1)
        center = torch.linalg.lstsq(sphere_system, squared_norms).solution[:3]
        radius = torch.linalg.vector_norm(vertices - center, dim=1).mean()
        geometry = EyeGeometry(center, radius)
        return geometry

    # 拟合可见眼的转角，并把视线从头部坐标转换到相机坐标。
    def fitEye(self, side, iris_xy, head_pose, geometry, initial_angles):
        if iris_xy is None:
            eye = EyeFit(geometry, None, None, None)
            return eye

        camera_axes, scale, translation = FlameModel.projectionParameters(head_pose)
        projection_axes = scale * camera_axes[:2]
        angles = self.fitEyeRotation(
            side, iris_xy, projection_axes, translation, geometry, initial_angles
        )
        eye_axes = self.eyeAxes(angles)
        direction_head = eye_axes[2]
        direction_camera = direction_head @ camera_axes.T
        eye = EyeFit(geometry, angles, direction_head, direction_camera)
        return eye

    # 固定头姿，求出让虹膜圆环投影贴合检测点的转角。
    def fitEyeRotation(
        self, side, iris_xy, axes, translation, geometry, initial_angles
    ):
        target_xy = axes.new_tensor(iris_xy)
        projected_eye_center = geometry.center_head @ axes.T + translation
        target_local = target_xy - projected_eye_center
        angles = initial_angles
        if angles is None:
            angles = axes.new_zeros(2)

        def linearize(angles):
            projected_iris, jacobian = self.projectIris(
                side, geometry.radius, angles, axes
            )
            residual = (target_local - projected_iris).flatten()
            return residual, jacobian

        # 侧视时投影变化很小，仍需检查角度是否收敛。
        angles = WeightedLeastSquares.fit(
            angles,
            linearize,
            beta=1.0,
            iterations=12,
            bounded_parameters=2,
            parameter_tolerance=0.001,
        )
        return angles

    # 投影虹膜圆环和两项解析导数，平移已在拟合目标中扣除。
    def projectIris(self, side, radius, angles_rad, axes):
        rotation = self.eyeAxes(angles_rad)
        ring = self.iris_rings[side]
        ring_x, ring_y, ring_z = ring.unbind(-1)
        pitch_tangent = torch.stack((torch.zeros_like(ring_x), ring_z, -ring_y), dim=-1)
        ring_head = radius * (ring @ rotation)
        pitch_tangent_head = radius * (pitch_tangent @ rotation)

        # 水平角绕头部 Y 轴，俯仰角绕单眼局部负 X 轴。
        head_x, head_y, head_z = ring_head.unbind(-1)
        yaw_tangent_head = torch.stack(
            (head_z, torch.zeros_like(head_y), -head_x), dim=-1
        )
        iris = ring_head @ axes.T
        yaw_derivative = yaw_tangent_head @ axes.T
        pitch_derivative = pitch_tangent_head @ axes.T
        jacobian = torch.stack((yaw_derivative, pitch_derivative), dim=-1)
        jacobian = jacobian.flatten(0, 1)
        return iris, jacobian

    # 构造眼球局部水平、竖直和视线三个轴，按行存放在头部坐标系中。
    @staticmethod
    def eyeAxes(angles_rad):
        sin_yaw, sin_pitch = angles_rad.sin().unbind(-1)
        cos_yaw, cos_pitch = angles_rad.cos().unbind(-1)
        horizontal = torch.stack((cos_yaw, torch.zeros_like(sin_yaw), -sin_yaw))
        vertical = torch.stack((-sin_yaw * sin_pitch, cos_pitch, -cos_yaw * sin_pitch))
        direction = torch.stack((sin_yaw * cos_pitch, sin_pitch, cos_yaw * cos_pitch))
        axes = torch.stack((horizontal, vertical, direction))
        return axes


# 管理 FLAME 的变形基底、关键点映射和投影。
class FlameModel:
    # 在指定设备上加载模型并计算关键点的中性位置和形变基底。
    def __init__(self, model_path, embedding_path, device):
        self.eye_vertex_slices = {
            "left_eye": slice(3931, 4477),
            "right_eye": slice(4477, 5023),
        }
        self.iris_angle = 0.42  # 弧度

        options = {"dtype": torch.float32, "device": device}
        with np.load(model_path) as model:
            self.vertices = torch.as_tensor(model["template_head"], **options)
            self.shape_directions = torch.as_tensor(
                model["shape_directions"], **options
            )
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

        self.neutral_landmarks = self.interpolateLandmarks(
            self.vertices, landmark_triangles, weights
        )
        self.landmark_shape_directions = self.interpolateLandmarks(
            self.shape_directions, landmark_triangles, weights
        )
        self.landmark_expression_directions = self.interpolateLandmarks(
            self.expression_directions, landmark_triangles, weights
        )

    # 用三角形的重心坐标插值关键点，模板和形变基底共用权重。
    @staticmethod
    def interpolateLandmarks(vertex_values, triangles, weights):
        triangle_values = vertex_values[triangles]
        landmarks = torch.einsum("nv,nv...->n...", weights, triangle_values)
        return landmarks

    # 将脸型和表情各自产生的偏移加到所选模板顶点上。
    def deformVertices(self, indices, shape_coefficients, expression_coefficients):
        shape_offset = self.shape_directions[indices] @ shape_coefficients
        expression_offset = (
            self.expression_directions[indices] @ expression_coefficients
        )
        vertices = self.vertices[indices] + shape_offset + expression_offset
        return vertices

    # 缩放相机坐标的 XY 分量并加上像素平移，得到原图坐标。
    @staticmethod
    def projectToImage(points_head, head_pose):
        camera_axes, scale, translation = FlameModel.projectionParameters(head_pose)
        points_camera = points_head @ camera_axes.T
        points_image = scale * points_camera[:, :2] + translation
        return points_image

    # 将头姿拆为弱透视投影共用的旋转、尺度和像素平移。
    @staticmethod
    def projectionParameters(head_pose):
        angles = head_pose[:3]
        camera_axes = FlameModel.cameraAxes(angles)
        scale = head_pose[3].exp()
        translation = head_pose[4:6]
        return camera_axes, scale, translation

    # 构造从头部到相机的旋转矩阵，零角时翻转 Y 和 Z 轴。
    @staticmethod
    def cameraAxes(angles_rad):
        sines, cosines = angles_rad.sin(), angles_rad.cos()
        # 欧拉旋转使用 Rz @ Ry @ Rx，列符号把 FLAME 的正面坐标对齐到相机坐标。
        sx, sy, sz = sines.unbind(-1)
        cx, cy, cz = cosines.unbind(-1)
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
        flat_axes = torch.stack(rows, dim=-1)
        axes = flat_axes.reshape(3, 3)
        return axes


# 人脸和虹膜拟合共用的加权最小二乘求解器。
class WeightedLeastSquares:
    REPROJECTION_TOLERANCE_PX = 0.03
    MAX_PARAMETER_STEP = 0.35

    # 共用残差加权、步长限制和收敛检查，线性化由各投影模型提供。
    @staticmethod
    def fit(
        parameters,
        linearize,
        *,
        beta,
        iterations,
        penalty=0.0,
        bounded_parameters=0,
        parameter_tolerance=None,
    ):
        for _ in range(iterations):
            residual, jacobian = linearize(parameters)
            prior_parameters = parameters if penalty else None
            step = WeightedLeastSquares.solveStep(
                jacobian, residual, beta, penalty, prior_parameters
            )
            if bounded_parameters:
                max_step = step[:bounded_parameters].abs().max()
                max_allowed_step = WeightedLeastSquares.MAX_PARAMETER_STEP
                step_scale = (max_step / max_allowed_step).clamp_min(1)
                step = step / step_scale
            parameters = parameters + step

            pixel_change = jacobian @ step
            pixel_tolerance = WeightedLeastSquares.REPROJECTION_TOLERANCE_PX
            converged = pixel_change.abs().max() < pixel_tolerance
            if parameter_tolerance is not None:
                parameters_converged = step.abs().max() < parameter_tolerance
                converged = converged & parameters_converged
            if converged:
                break
        return parameters

    # 根据残差求解带阻尼的更新量，传入当前参数时加入正则项。
    @staticmethod
    def solveStep(jacobian, residual, beta, penalty=0.0, parameters=None):
        # SmoothL1 权重降低大残差的影响，正则项将当前系数拉向零。
        weights = beta / residual.abs().clamp_min(beta)
        weighted_transpose = jacobian.T * weights
        normal_matrix = weighted_transpose @ jacobian
        right_hand_side = weighted_transpose @ residual
        if parameters is not None:
            right_hand_side = right_hand_side - penalty * parameters
        diagonal = normal_matrix.diagonal()
        damping = diagonal * 1e-5 + 1e-6
        diagonal.add_(damping + penalty)
        step = torch.linalg.solve(normal_matrix, right_hand_side)
        return step
