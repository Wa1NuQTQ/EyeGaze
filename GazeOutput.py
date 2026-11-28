import csv
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np
import torch

from Fitting import FlameModel, FrameFit


# 一帧的可视化图
class RenderedFrame(NamedTuple):
    face_landmarks: np.ndarray
    gaze: np.ndarray
    flame_mesh: np.ndarray
    eye_crops: np.ndarray


# 根据拟合结果绘制关键点、注视方向和 FLAME 网格
class GazeRenderer:
    # 加载脸部三角面，并找出左右眼球对应的面
    def __init__(self, model: FlameModel, render_faces_path: str | Path):
        self.model = model
        self.render_faces = np.load(render_faces_path)
        self.eye_faces = {
            side: np.flatnonzero(
                (
                    (self.render_faces >= indices.start)
                    & (self.render_faces < indices.stop)
                ).all(axis=1)
            )
            for side, indices in model.eye_vertex_slices.items()
        }
        self.light_direction = np.array([-0.36, -0.48, -0.8])
        self.pupil_angle = 0.2  # 弧度
        self.eye_crop_frame_size = (512, 256)  # 像素，宽 × 高
        self.detected_face_color = (235, 170, 110)
        self.iris_landmark_color = (220, 75, 235)
        self.eyelid_landmark_color = (72, 214, 255)

    # 生成当前帧的可视化，无脸时以空白眼部视图保留视频帧
    @torch.no_grad()
    def render_frame(self, frame_bgr, fit, landmarks):
        images = RenderedFrame(
            frame_bgr.copy(),
            frame_bgr.copy(),
            np.full_like(frame_bgr, 24),
            self.render_eye_crops(landmarks, fit),
        )
        if fit is None:
            return images

        head_pose = fit.head_pose
        self.draw_landmark_points(
            images.face_landmarks, landmarks.face_xy, self.detected_face_color, 1
        )
        vertices_head = self.model.deform_vertices(
            slice(None), fit.shape_coefficients, fit.expression_coefficients
        )
        eyes = (("left_eye", fit.left_eye), ("right_eye", fit.right_eye))
        for eye_index, (side, eye) in enumerate(eyes):
            vertex_slice = self.model.eye_vertex_slices[side]
            vertices_head[vertex_slice] = eye.geometry.vertices_head
            eye_landmarks = getattr(landmarks, side)
            if eye_landmarks is not None:
                self.draw_eye_landmarks(
                    images.face_landmarks, eye_landmarks, (0, 0), (1, 1), 2
                )
            self.draw_eye_gaze(images.gaze, head_pose, eye, side, eye_index)

        self.render_mesh(images.flame_mesh, vertices_head, head_pose, eyes)
        return images

    # 并排显示眼部裁剪图、检测到的关键点和注视方向
    def render_eye_crops(self, landmarks, fit):
        width, height = self.eye_crop_frame_size
        view = np.full((height, width, 3), 24, dtype=np.uint8)
        if landmarks is None:
            return view

        panel_width = width // 2
        panels = (("right_eye", "Right eye"), ("left_eye", "Left eye"))
        for index, (side, label) in enumerate(panels):
            crop, origin_xy = landmarks.eye_crops[side]
            panel = cv2.resize(crop, (panel_width, height))
            scale_xy = (panel_width / crop.shape[1], height / crop.shape[0])
            eye_landmarks = getattr(landmarks, side)
            if eye_landmarks is not None:
                self.draw_eye_landmarks(panel, eye_landmarks, origin_xy, scale_xy, 3)

            eye = getattr(fit, side)
            text_color = (245, 245, 245)
            if eye.direction_head is None:
                label += ": occluded"
                text_color = (0, 180, 255)
            else:
                arrow_xy = self.project_gaze_arrow(fit.head_pose, eye)
                crop_xy = arrow_xy - arrow_xy.new_tensor(origin_xy)
                # 先减去裁剪原点，再按缩放后的像素中心换算箭头坐标。
                panel_xy = (crop_xy + 0.5) * arrow_xy.new_tensor(scale_xy) - 0.5
                self.draw_gaze_arrow(panel, panel_xy, side)

            cv2.putText(
                panel, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (24, 24, 24), 3, cv2.LINE_AA,
            )
            cv2.putText(
                panel, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                text_color, 1, cv2.LINE_AA,
            )
            panel_x = index * panel_width
            view[:, panel_x : panel_x + panel_width] = panel
        return view

    # 将眼睑和虹膜点从原图坐标转换到当前视图后分别绘制
    def draw_eye_landmarks(self, image, eye_landmarks, origin_xy, scale_xy, radius):
        groups = (
            (eye_landmarks.eyelid_xy, self.eyelid_landmark_color),
            (eye_landmarks.iris_xy, self.iris_landmark_color),
        )
        for points_xy, color in groups:
            view_xy = (points_xy - origin_xy + 0.5) * scale_xy - 0.5
            self.draw_landmark_points(image, view_xy, color, radius)

    # 按像素坐标逐点绘制
    @staticmethod
    def draw_landmark_points(image, points_xy, color, radius):
        for x, y in np.rint(points_xy).astype(int).tolist():
            cv2.circle(image, (x, y), radius, color, -1, cv2.LINE_AA)

    # 将单眼的三维注视方向画成箭头，遮挡时标注文字
    def draw_eye_gaze(self, image, head_pose, eye, side, index):
        if eye.direction_head is None:
            label = "Left eye" if side == "left_eye" else "Right eye"
            cv2.putText(
                image,
                f"{label}: occluded",
                (10, 25 + index * 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 180, 255),
                2,
                cv2.LINE_AA,
            )
            return

        arrow_xy = self.project_gaze_arrow(head_pose, eye)
        self.draw_gaze_arrow(image, arrow_xy, side)

    # 将虹膜中心和注视向量端点投影到原图像素坐标
    def project_gaze_arrow(self, head_pose, eye):
        gaze_direction = eye.direction_head
        radius = eye.geometry.radius
        iris_center = (
            eye.geometry.center_head
            + radius * np.cos(self.model.iris_angle) * gaze_direction
        )
        arrow_points = torch.stack(
            (iris_center, iris_center + 4 * radius * gaze_direction)
        )
        return self.model.project_to_image(arrow_points, head_pose)

    # 根据所在画面的像素坐标绘制注视箭头
    def draw_gaze_arrow(self, image, arrow_xy, side):
        start, end = arrow_xy.round().int().tolist()
        color = (255, 205, 50) if side == "left_eye" else (65, 150, 255)
        cv2.circle(image, tuple(start), 3, color, -1, cv2.LINE_AA)
        cv2.arrowedLine(image, tuple(start), tuple(end), color, 2, cv2.LINE_AA)

    # 按光照计算三角面颜色，再按深度从远到近绘制网格
    def render_mesh(self, image, vertices_head, head_pose, eyes):
        vertices_camera = self.model.transform_to_camera(vertices_head, head_pose)
        vertex_pixels = (
            self.model.camera_to_image(vertices_camera, head_pose)
            .round()
            .int()
            .cpu()
            .numpy()
        )
        triangles_camera = vertices_camera.cpu().numpy()[self.render_faces]

        normals = np.cross(
            triangles_camera[:, 1] - triangles_camera[:, 0],
            triangles_camera[:, 2] - triangles_camera[:, 0],
        )
        normal_lengths = np.linalg.norm(normals, axis=1)
        brightness = np.abs(normals @ self.light_direction) / np.maximum(
            normal_lengths, 1e-12
        )
        shades = (45 + 190 * np.clip(brightness, 0, 1)).astype(int)
        face_colors = np.repeat(shades[:, None], 3, axis=1)
        self.color_irises_and_pupils(face_colors, vertices_head, eyes)

        face_depths = triangles_camera[:, :, 2].mean(axis=1)
        for face_index in np.argsort(face_depths)[::-1]:
            polygon = vertex_pixels[self.render_faces[face_index]]
            cv2.fillConvexPoly(image, polygon, face_colors[face_index].tolist())

    # 按注视方向与眼球三角面中心的夹角给虹膜和瞳孔着色
    def color_irises_and_pupils(self, face_colors, vertices_head, eyes):
        vertices = vertices_head.cpu().numpy()
        for side, eye in eyes:
            if eye.direction_head is None:
                continue
            eye_face_indices = self.eye_faces[side]
            face_centers = vertices[self.render_faces[eye_face_indices]].mean(axis=1)
            center_offsets = face_centers - eye.geometry.center_head.cpu().numpy()
            gaze_direction = eye.direction_head.cpu().numpy()
            cos_angles = (center_offsets @ gaze_direction) / np.linalg.norm(
                center_offsets, axis=1
            )
            iris_faces = eye_face_indices[cos_angles >= np.cos(self.model.iris_angle)]
            pupil_faces = eye_face_indices[cos_angles >= np.cos(self.pupil_angle)]
            face_colors[iris_faces] = (68, 82, 92)
            face_colors[pupil_faces] = (16, 16, 16)


# 逐帧记录左右眼在头部与相机坐标系中的注视方向和遮挡标记
class GazeCsv:
    columns = (
        "left_x",
        "left_y",
        "left_z",
        "right_x",
        "right_y",
        "right_z",
        "left_occluded",
        "right_occluded",
        "left_camera_x",
        "left_camera_y",
        "left_camera_z",
        "right_camera_x",
        "right_camera_y",
        "right_camera_z",
    )

    # 创建写入器并写入固定列名
    def __init__(self, file):
        self.writer = csv.writer(file)
        self.writer.writerow(self.columns)

    # 保留原有列顺序，在末尾追加相机坐标方向。无人脸时整行留空
    def write_frame(self, fit: FrameFit | None) -> None:
        if fit is None:
            self.writer.writerow([None] * len(self.columns))
            return

        eyes = (fit.left_eye, fit.right_eye)
        row = []
        for eye in eyes:
            direction = eye.direction_head
            row.extend(direction.tolist() if direction is not None else [None] * 3)
        row.extend(int(eye.direction_head is None) for eye in eyes)
        for eye in eyes:
            direction = eye.direction_camera
            row.extend(direction.tolist() if direction is not None else [None] * 3)
        self.writer.writerow(row)


# 保存单张照片的可视化结果
class ImageOutput:
    # 写出可视化 PNG 和一行注视方向数据
    @staticmethod
    def save(
        output_dir: str | Path, images: RenderedFrame, fit: FrameFit | None
    ) -> None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        for name, image in zip(RenderedFrame._fields, images):
            path = output_dir / f"{name}.png"
            ok, encoded = cv2.imencode(".png", image)
            if not ok:
                raise OSError(f"无法编码图片 {path}")
            path.write_bytes(encoded.tobytes())

        csv_path = output_dir / "gaze.csv"
        with csv_path.open("w", encoding="utf-8", newline="") as csv_file:
            GazeCsv(csv_file).write_frame(fit)


# 按帧写出可视化视频及对应的注视方向数据
class VideoOutput:
    # 根据输入指定帧率，并把输出宽高补齐到偶数
    def __init__(
        self,
        output_dir: str | Path,
        fps: float,
        frame_size: tuple[int, int],
        *,
        eye_crop_frame_size: tuple[int, int],
    ):
        self.output_dir = Path(output_dir)
        self.fps = fps
        self.eye_crop_frame_size = eye_crop_frame_size
        width, height = frame_size
        self.pad_right = width % 2
        self.pad_bottom = height % 2
        self.frame_size = (width + self.pad_right, height + self.pad_bottom)

    # 打开视频和 CSV，退出 with 时统一关闭
    @contextmanager
    def open(self):
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.video_writers = {}
        with ExitStack() as stack:
            codec = cv2.VideoWriter_fourcc(*"mp4v")
            for name in RenderedFrame._fields:
                size = self.eye_crop_frame_size if name == "eye_crops" else self.frame_size
                path = self.output_dir / f"{name}.mp4"
                writer = cv2.VideoWriter(str(path), codec, self.fps, size)
                stack.callback(writer.release)
                if not writer.isOpened():
                    raise OSError(f"无法写入视频 {path}")
                self.video_writers[name] = writer

            csv_path = self.output_dir / "gaze.csv"
            csv_file = stack.enter_context(
                csv_path.open("w", encoding="utf-8", newline="")
            )
            self.gaze_csv = GazeCsv(csv_file)
            yield self

    # 写出同一帧的所有视图和一行注视方向数据
    def write_frame(self, images: RenderedFrame, fit: FrameFit | None) -> None:
        for name, writer in self.video_writers.items():
            image = getattr(images, name)
            if name != "eye_crops" and (self.pad_bottom or self.pad_right):
                image = cv2.copyMakeBorder(
                    image, 0, self.pad_bottom, 0, self.pad_right, cv2.BORDER_CONSTANT
                )
            writer.write(image)
        self.gaze_csv.write_frame(fit)
