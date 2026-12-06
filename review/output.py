import csv
import math

import cv2
import numpy as np
import torch

from src.Fitting import FlameModel
from src.LandmarkDetector import FaceLandmarkDetector

from .selection import EyeMeasurements, GridSelector


# 从原片和拟合结果提取角度与遮盖测量值。
class FrameMeasurements:
    # 左右均指受试者自身。每只眼分别记录头部与相机坐标下的水平角和俯仰角。
    ANGLE_FIELDS = tuple(
        f"{eye}_{space}_{axis}_deg"
        for eye in EyeMeasurements.SIDES
        for space in ("head", "camera")
        for axis in ("yaw", "pitch")
    )
    OCCLUSION_FIELDS = tuple(f"{side}_occluded" for side in EyeMeasurements.SIDES)

    # 汇总当前帧的角度、眼区亮度和原片位置。
    def __call__(self, index, frame, frame_result, eye_bounds):
        fit = frame_result.fit
        row = self.eyeAngles(fit)
        right_luma, left_luma = self.coverLevels(frame, eye_bounds)
        row["frame_index"] = index
        row["time_s"] = frame_result.time_s
        row["target_valid"] = fit is not None
        row["eye_bounds"] = eye_bounds
        row["right_eye_luma"] = right_luma
        row["left_eye_luma"] = left_luma
        return row

    # 将视线单位向量换算为角度，受试者向右和向上为正。
    @staticmethod
    def angles(direction, camera):
        x, y, z = direction
        if not all(map(math.isfinite, direction)):
            return None, None
        # 在正面未镜像的约定下，受试者右方对应负 X。头部坐标的正 Y 朝上、
        # 正 Z 朝向正脸前方。相机的正 Y 朝图像下方，正 Z 由镜头指向场景。
        forward = -z if camera else z
        up = -y if camera else y
        # 水平角由 XZ 平面确定，俯仰角以 XZ 平面内的投影长度衡量高低。
        yaw_rad = math.atan2(-x, forward)
        horizontal_length = math.hypot(x, z)
        pitch_rad = math.atan2(up, horizontal_length)
        yaw = math.degrees(yaw_rad)
        pitch = math.degrees(pitch_rad)
        return yaw, pitch

    # 提取双眼在头部和相机坐标系下的角度，单眼视线缺失时标记遮盖。
    # 人脸未拟合时，角度和遮盖标记均留空。
    def eyeAngles(self, fit):
        row = dict.fromkeys((*self.ANGLE_FIELDS, *self.OCCLUSION_FIELDS))
        if fit is None:
            return row
        eyes = (("right", fit.right_eye), ("left", fit.left_eye))
        for side, eye in eyes:
            occluded = eye.direction_head is None
            row[f"{side}_occluded"] = int(occluded)
            if occluded:
                continue
            directions = (("head", eye.direction_head), ("camera", eye.direction_camera))
            for basis, direction in directions:
                components = direction.tolist()
                yaw, pitch = self.angles(components, camera=basis == "camera")
                row[f"{side}_{basis}_yaw_deg"] = yaw
                row[f"{side}_{basis}_pitch_deg"] = pitch
        return row

    # 在随眉眼框缩放的方形区域采样左右眼亮度。
    # 取灰度的第 75 百分位，减小瞳孔和细镜框等局部暗色的影响。
    @staticmethod
    def coverLevels(frame, eye_bounds):
        if eye_bounds is None:
            return None, None
        x0, y0, x1, y1 = eye_bounds
        width, height = x1 - x0, y1 - y0
        center_y = round(y0 + height * 0.66)
        radius = max(2, round(width * 0.105))
        image_h, image_w = frame.shape[:2]
        top = max(0, center_y - radius)
        bottom = min(image_h, center_y + radius + 1)
        levels = []
        # 未镜像正面图中，受试者右眼在画面左侧。
        for fraction in (0.26, 0.74):
            center_x = round(x0 + width * fraction)
            left = max(0, center_x - radius)
            right = min(image_w, center_x + radius + 1)
            patch = frame[top:bottom, left:right]
            gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
            level = float(np.percentile(gray, 75))
            levels.append(level)
        right_luma, left_luma = levels
        return right_luma, left_luma


# 整理方位和遮盖基准记录，写出选帧表。
class ReviewTables:
    SUMMARY_FIELDS = (
        "subject", "source_video", "position",
        "frame_index", "time_s", *FrameMeasurements.ANGLE_FIELDS,
    )

    # 按固定列顺序写出选帧 CSV。
    def __call__(self, path, rows):
        with path.open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=self.SUMMARY_FIELDS)
            writer.writeheader()
            writer.writerows(rows)

    # 根据原片帧号整理每个选帧位置的记录，缺测字段留空。
    @staticmethod
    def selectedRows(source, selections, by_index):
        selected_frames = selections.items()
        for position, index in selected_frames:
            record = {
                "subject": source.stem,
                "source_video": source.name,
                "position": position,
                "frame_index": index,
            }
            if index is not None:
                row = by_index[index]
                record["time_s"] = f"{row['time_s']:.3f}"
                for field in FrameMeasurements.ANGLE_FIELDS:
                    record[field] = row[field]
            yield record


# 绘制复核视频和九宫格共用的眉眼画面及标注。
class GazeRenderer:
    VIEW_WIDTH = 768
    EYE_HEIGHT = 224
    ANGLE_HEIGHT = 88
    ANNOTATED_EYE_HEIGHT = EYE_HEIGHT + ANGLE_HEIGHT
    FACE_HEIGHT = 520
    REVIEW_HEIGHT = ANNOTATED_EYE_HEIGHT + FACE_HEIGHT
    BACKGROUND = 26
    TEXT = (238, 238, 238)
    EYES = (("right", "R", (65, 150, 255)), ("left", "L", (255, 205, 50)))

    # MediaPipe 眉眼关键点，用同一个框裁出双眼和鼻梁。
    EYE_BROW_INDICES = [
        33, 133, 159, 145, 153, 144, 70, 63, 105, 66, 107, 46, 53, 52, 65, 55,
        263, 362, 386, 374, 380, 373, 300, 293, 334, 296, 336, 276, 283, 282, 295, 285,
    ]

    # 绘制一帧复核画面，上方是眉眼和双眼角度，下方是整脸。
    def __call__(self, frame, face_bounds, row):
        _, eyes = self.renderEyes(frame, row)
        panel = self.canvas(self.VIEW_WIDTH, self.REVIEW_HEIGHT)
        panel[:self.ANNOTATED_EYE_HEIGHT] = eyes

        if face_bounds is not None:
            face = panel[self.ANNOTATED_EYE_HEIGHT:]
            self.placeCrop(face, frame, face_bounds, inset=0)
        caption = f"Source #{row['frame_index']}   {row['time_s']:.2f}s"
        self.text(panel, caption, 12, self.REVIEW_HEIGHT - 12, (245, 245, 245), thickness=2)
        return panel

    # 创建指定尺寸的复核画布。
    @classmethod
    def canvas(cls, width, height):
        image = np.full((height, width, 3), cls.BACKGROUND, dtype=np.uint8)
        return image

    # 用统一字体在指定基线绘制复核文字。
    @staticmethod
    def text(image, label, x, baseline_y, color, thickness=1):
        cv2.putText(
            image, label, (x, baseline_y), cv2.FONT_HERSHEY_SIMPLEX,
            0.65, color, thickness, cv2.LINE_AA,
        )

    # 按关键点包围框的宽度计算留白，并将裁剪框限制在图像内。
    @staticmethod
    def cropBounds(shape, points, margin_x, margin_y):
        lower = points.min(axis=0)
        upper = points.max(axis=0)
        width = upper[0] - lower[0]
        margin = width * np.array([margin_x, margin_y])
        image_height, image_width = shape[:2]
        lower_px = np.floor(lower - margin)
        x0, y0 = np.maximum(0, lower_px).astype(int)
        upper_px = np.ceil(upper + margin) + 1
        x1, y1 = np.minimum((image_width, image_height), upper_px).astype(int)
        if x1 <= x0 or y1 <= y0:
            return None
        bounds = tuple(map(int, (x0, y0, x1, y1)))
        return bounds

    # 从原片关键点计算眉眼框和人脸框，右边界和下边界不含在裁切内。
    @classmethod
    def reviewBounds(cls, face_xy, shape):
        if face_xy is None:
            return None, None
        eye_points = face_xy[cls.EYE_BROW_INDICES]
        eye_bounds = cls.cropBounds(shape, eye_points, 0.08, 0.055)
        face_bounds = cls.cropBounds(shape, face_xy, 0.08, 0.08)
        return eye_bounds, face_bounds

    # 将裁图等比缩放并居中，返回叠加视线所需的缩放比例和平移。
    @staticmethod
    def placeCrop(panel, frame, bounds, inset):
        x0, y0, x1, y1 = bounds
        width, height = x1 - x0, y1 - y0
        panel_height, panel_width = panel.shape[:2]
        width_scale = (panel_width - 2 * inset) / width
        height_scale = (panel_height - 2 * inset) / height
        scale = min(width_scale, height_scale)
        resized_w = max(1, round(width * scale))
        resized_h = max(1, round(height * scale))
        x, y = (panel_width - resized_w) // 2, (panel_height - resized_h) // 2
        interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        crop = frame[y0:y1, x0:x1]
        resized = cv2.resize(crop, (resized_w, resized_h), interpolation=interpolation)
        panel[y : y + resized_h, x : x + resized_w] = resized
        scale_xy = np.array([resized_w / width, resized_h / height])
        offset = np.array([x, y])
        return scale_xy, offset

    # 格式化一只眼在指定坐标系下的水平角和俯仰角。
    @staticmethod
    def angleText(angles, side, basis):
        yaw = angles[f"{side}_{basis}_yaw_deg"]
        pitch = angles[f"{side}_{basis}_pitch_deg"]
        yaw_text = "--" if yaw is None else f"{yaw:+.1f}"
        pitch_text = "--" if pitch is None else f"{pitch:+.1f}"
        caption = f"{basis.title()}: H {yaw_text}   V {pitch_text} deg"
        return caption

    # 把原片上的视线投影点转换到眉眼面板，限制箭头在面板内。
    @classmethod
    def drawEyeArrows(cls, panel, arrows, eye_bounds, scale_xy, offset):
        x0, y0, x1, y1 = eye_bounds
        height, width = panel.shape[:2]
        arrow_bounds = (4, 4, width - 8, height - 8)
        for side, _, color in cls.EYES:
            source = arrows.get(side)
            if source is None or not np.isfinite(source).all():
                continue
            iris_x, iris_y = source[0]
            if not (x0 <= iris_x < x1 and y0 <= iris_y < y1):
                continue

            # 投影点从原帧转成眉眼面板坐标，半像素偏移使缩放按像素中心对齐。
            crop_points = source - [x0, y0] + 0.5
            points = crop_points * scale_xy + offset - 0.5
            pixels = np.rint(points).astype(int)
            origin, tip = map(tuple, pixels)
            cv2.circle(panel, origin, 3, color, -1, cv2.LINE_AA)
            visible, start, end = cv2.clipLine(arrow_bounds, origin, tip)
            if not visible:
                continue
            length = math.dist(start, end)
            if length >= 4:
                tip_length = min(0.35, 10 / length)
                cv2.arrowedLine(panel, start, end, color, 2, cv2.LINE_AA, tipLength=tip_length)

    # 生成同一张眉眼裁图的原图版和视线标注版。
    def renderEyes(self, frame, row):
        annotated = self.canvas(self.VIEW_WIDTH, self.ANNOTATED_EYE_HEIGHT)
        eye_panel = annotated[:self.EYE_HEIGHT]
        eye_bounds = row["eye_bounds"]
        transform = None
        if eye_bounds is None:
            self.text(eye_panel, "Eyes unavailable", 12, self.EYE_HEIGHT // 2, self.TEXT)
        else:
            # 留出 8 像素，让靠近边缘的虹膜也能画出箭尖。
            transform = self.placeCrop(eye_panel, frame, eye_bounds, inset=8)
        plain = eye_panel.copy()
        self.annotateEyes(annotated, row, transform)
        return plain, annotated

    # 在眉眼面板叠加视线箭头、左右眼标签和双坐标系角度。
    @classmethod
    def annotateEyes(cls, panel, row, transform):
        if transform is not None:
            scale_xy, offset = transform
            eye_panel = panel[:cls.EYE_HEIGHT]
            cls.drawEyeArrows(eye_panel, row["arrows"], row["eye_bounds"], scale_xy, offset)

        for i, (side, label, color) in enumerate(cls.EYES):
            x = i * (cls.VIEW_WIDTH // 2) + 12
            cls.text(panel, label, x, cls.EYE_HEIGHT + 20, color)
            for line, basis in enumerate(("head", "camera")):
                baseline_y = cls.EYE_HEIGHT + 46 + line * 26
                caption = cls.angleText(row, side, basis)
                cls.text(panel, caption, x, baseline_y, color)

    # 将拟合虹膜中心和沿视线延长的端点投影为原片像素坐标。
    @staticmethod
    def gazeArrows(fit, iris_angle_rad):
        if fit is None:
            return {}
        arrows = {}
        eyes = (("right", fit.right_eye), ("left", fit.left_eye))
        iris_depth_ratio = np.cos(iris_angle_rad)
        for side, eye in eyes:
            direction = eye.direction_head
            if direction is None:
                continue
            radius = eye.geometry.radius
            # 球心沿视线移到模型虹膜圆环所在的平面中心，作为箭头起点。
            center_offset = radius * iris_depth_ratio * direction
            center = eye.geometry.center_head + center_offset
            tip = center + 4 * radius * direction
            points = torch.stack((center, tip))
            image_points = FlameModel.projectToImage(points, fit.head_pose)
            image_points = image_points.cpu()
            arrows[side] = image_points.numpy()
        return arrows


# 回读入选原帧并导出两张九方位图。
class ReviewGrid:
    # 复用与逐帧复核视频相同的绘制器。
    def __init__(self, renderer):
        self.renderer = renderer

    # 按原片帧号回读入选帧，为每个方位生成画面和帧号标题。
    def readTiles(self, video, selections, by_index):
        selected_indices = selections.values()
        wanted = {index for index in selected_indices if index is not None}
        if not wanted:
            return {}

        # 复用检测时的帧号读取方式，跨过坏帧后仍按原帧定位。
        views = {}
        video_path = str(video)
        with cv2.VideoCapture(video_path) as capture:
            source_frames = FaceLandmarkDetector.readFrames(capture)
            for index, _, frame in source_frames:
                if index not in wanted:
                    continue
                measurements = by_index[index]
                views[index] = self.renderer.renderEyes(frame, measurements)
                if len(views) == len(wanted):
                    break

        tiles = {}
        selected_frames = selections.items()
        for position, index in selected_frames:
            if index not in views:
                continue
            plain, annotated = views[index]
            time_s = by_index[index]["time_s"]
            label = position.replace("_", " ")
            caption = f"{label} | {time_s:.2f}s #{index}"
            tiles[position] = plain, annotated, caption
        return tiles

    # 按固定方位顺序排成九宫格，缺少入选帧的位置显示缺测。
    def makeGrid(self, tiles, annotated):
        renderer = self.renderer
        image_height = renderer.ANNOTATED_EYE_HEIGHT if annotated else renderer.EYE_HEIGHT
        caption_height = 32
        cell_width = renderer.VIEW_WIDTH
        cell_height = image_height + caption_height
        gap = 4
        grid_width = cell_width * 3 + gap * 2
        grid_height = cell_height * 3 + gap * 2
        result = renderer.canvas(grid_width, grid_height)
        grid_positions = enumerate(GridSelector.GRID_POSITIONS)
        for index, position in grid_positions:
            row, col = divmod(index, 3)
            x, y = col * (cell_width + gap), row * (cell_height + gap)
            cell = result[y : y + cell_height, x : x + cell_width]
            tile = tiles.get(position)
            if tile is None:
                caption = position.replace("_", " ")
                label_y = caption_height + image_height // 2
                renderer.text(cell, "Missing", 12, label_y, renderer.TEXT)
            else:
                plain, gaze, caption = tile
                cell[caption_height:] = gaze if annotated else plain
            renderer.text(cell, caption, 12, 23, renderer.TEXT)
        return result

    # 用同一组选帧写出眉眼原图版和视线标注版。
    def __call__(self, output, tiles):
        for filename, annotated in (("eyes.png", False), ("gaze.png", True)):
            grid = self.makeGrid(tiles, annotated)
            image_path = str(output / filename)
            ok = cv2.imwrite(image_path, grid)
            if not ok:
                raise OSError(f"无法编码九宫格：{filename}")


# 逐帧提取测量值并写出复核视频。
class ReviewVideo:
    # 复用复核绘制器，并初始化逐帧测量器。
    def __init__(self, renderer):
        self.renderer = renderer
        self.measurements = FrameMeasurements()

    # 按原片标称帧率写出复核视频，按原片帧号返回用于选帧的测量值。
    # 跳过坏帧后，标注、CSV 和九宫格仍可按原片帧号和时间回查。
    def __call__(self, result, output_path):
        rows = {}
        size = self.renderer.VIEW_WIDTH, self.renderer.REVIEW_HEIGHT
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        source_path = str(result.source)
        target_path = str(output_path)
        with (
            cv2.VideoCapture(source_path) as capture,
            cv2.VideoWriter(target_path, fourcc, result.fps, size) as writer,
        ):
            if not writer.isOpened():
                raise OSError(f"无法创建复核视频：{output_path}")

            source_frames = FaceLandmarkDetector.readFrames(capture)
            for index, _, frame in source_frames:
                frame_result = result.frames.get(index)
                if frame_result is None:
                    continue
                face_xy = frame_result.face_xy
                eye_bounds, face_bounds = self.renderer.reviewBounds(face_xy, frame.shape)
                row = self.measurements(index, frame, frame_result, eye_bounds)
                fit = frame_result.fit
                row["arrows"] = self.renderer.gazeArrows(fit, result.iris_angle_rad)
                panel = self.renderer(frame, face_bounds, row)
                writer.write(panel)
                rows[index] = row

        if not rows:
            raise ValueError(f"复核时没有读到可用帧：{result.source}")
        return rows
