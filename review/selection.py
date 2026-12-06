import math
from dataclasses import dataclass
from itertools import groupby, pairwise
from operator import itemgetter
from statistics import median


# 约定逐帧眼部测量的左右眼顺序，并读取眼位角度。
class EyeMeasurements:
    SIDES = ("right", "left")

    # 读取一只眼相对头部的水平角和俯仰角，两轴齐全时才返回。
    @staticmethod
    def headAngles(row, side):
        yaw = row[f"{side}_head_yaw_deg"]
        pitch = row[f"{side}_head_pitch_deg"]
        if yaw is None or pitch is None:
            return None
        return yaw, pitch


# 保存一段连续的同侧遮盖及其原片时间和对应帧。
@dataclass(frozen=True)
class CoverHold:
    sequence: int
    covered_side: int
    start_s: float
    end_s: float
    rows: list[dict]


# 从交替遮盖中为可见眼选取基准帧。
class BaselineSelector:
    BASELINES = ("baseline_right", "baseline_left")

    # 亮度相对本段各眼的中位数，减少镜框和肤色的影响。
    MAX_COVER_LEVEL = 0.62
    MIN_VISIBLE_LEVEL = 0.65
    MAX_SIDE_RATIO = 0.70

    # 时序阈值均以原片秒数计，MIN_OCCLUDED_SHARE 是帧数占比。
    MIN_HOLD_S = 0.55
    MAX_SWITCH_S = 1.25
    MAX_SAMPLE_GAP_S = 0.2
    MIN_VISIBLE_SPAN_S = 0.2
    MIN_OCCLUDED_SHARE = 0.20

    # 以当前视频各眼的亮度中位数为参考，从连续变暗的时段中寻找左右换侧。
    # 返回按可见眼命名的基准帧。
    def __call__(self, rows):
        valid_levels = []
        for row in rows:
            levels = self.eyeLevels(row)
            if levels is not None:
                valid_levels.append(levels)
        if not valid_levels:
            return {}
        right_levels, left_levels = zip(*valid_levels)
        right_reference = median(right_levels)
        left_reference = median(left_levels)
        reference = right_reference, left_reference
        minimum_reference = min(reference)
        if minimum_reference <= 0:
            return {}

        holds = self.coverHolds(rows, reference)
        hold_pairs = pairwise(holds)
        # 比较每组里较短的一次停留时长，优先选两侧都停留较久的一组。
        switch = None
        best_duration = 0.0
        for first, second in hold_pairs:
            if first.sequence != second.sequence or first.covered_side == second.covered_side:
                continue
            if second.start_s - first.end_s > self.MAX_SWITCH_S:
                continue

            first_duration = first.end_s - first.start_s
            second_duration = second.end_s - second.start_s
            shorter_duration = min(first_duration, second_duration)
            if shorter_duration > best_duration:
                switch = first, second
                best_duration = shorter_duration

        if switch is None:
            return {}
        first, second = switch
        result = {}
        for hold in (first, second):
            visible_side = EyeMeasurements.SIDES[1 - hold.covered_side]
            frame = self.visibleFrame(hold, visible_side)
            if frame is not None:
                result[f"baseline_{visible_side}"] = frame
        return result

    # 人脸拟合有效且双眼亮度齐全时返回亮度。
    @staticmethod
    def eyeLevels(row):
        if not row["target_valid"]:
            return None
        right_luma = row["right_eye_luma"]
        left_luma = row["left_eye_luma"]
        if right_luma is None or left_luma is None:
            return None
        return right_luma, left_luma

    # 从遮盖时段中间一半挑选可见眼的代表帧。
    @classmethod
    def visibleFrame(cls, hold, side):
        # 中间一半远离遮盖开始和结束时的动作。
        center_s = (hold.start_s + hold.end_s) / 2
        half_window_s = (hold.end_s - hold.start_s) / 4
        samples = []
        for row in hold.rows:
            time_s = row["time_s"]
            if abs(time_s - center_s) > half_window_s:
                continue
            angles = EyeMeasurements.headAngles(row, side)
            if angles is not None:
                samples.append((row["frame_index"], time_s, *angles))
        if not samples:
            return None
        visible_span_s = samples[-1][1] - samples[0][1]
        if visible_span_s < cls.MIN_VISIBLE_SPAN_S:
            return None

        _, _, yaws, pitches = zip(*samples)
        median_yaw = median(yaws)
        median_pitch = median(pitches)

        # 先比较与双轴中位角度的距离，同分时选更靠近时段中点的一帧。
        def distance(sample):
            _, time_s, yaw, pitch = sample
            angle_distance = math.hypot(yaw - median_yaw, pitch - median_pitch)
            time_distance = abs(time_s - center_s)
            return angle_distance, time_distance

        closest = min(samples, key=distance)
        frame_index = closest[0]
        return frame_index

    # 用各眼归一化亮度和两眼亮度比判定疑似遮盖侧。
    @classmethod
    def coveredSide(cls, levels, reference):
        normalized = [value / base for value, base in zip(levels, reference)]
        darker = 0 if normalized[0] < normalized[1] else 1
        covered, visible = normalized[darker], normalized[1 - darker]
        dark_enough = covered <= cls.MAX_COVER_LEVEL
        other_eye_visible = visible >= cls.MIN_VISIBLE_LEVEL
        enough_contrast = covered <= cls.MAX_SIDE_RATIO * visible
        if dark_enough and other_eye_visible and enough_contrast:
            return darker
        return None

    # 按原片时间标记连续区间，并给出每帧的疑似遮盖侧。
    @classmethod
    def coverStates(cls, rows, reference):
        # 跳过坏帧后用原片时间判断连续性。测量缺失或间隔过长时另起一段。
        sequence = 0
        previous_time_s = -1.0
        for row in rows:
            time_s = row["time_s"]
            levels = cls.eyeLevels(row)
            if levels is None:
                sequence += 1
                previous_time_s = time_s
                continue
            gap_s = time_s - previous_time_s
            if not 0 < gap_s <= cls.MAX_SAMPLE_GAP_S:
                sequence += 1
            previous_time_s = time_s
            covered_side = cls.coveredSide(levels, reference)
            yield (sequence, covered_side), row

    # 合并连续的同侧遮盖帧，按时长和遮挡标记占比筛选停留段。
    @classmethod
    def coverHolds(cls, rows, reference):
        states = cls.coverStates(rows, reference)
        group_key = itemgetter(0)
        groups = groupby(states, key=group_key)
        for (sequence, side), group in groups:
            if side is None:
                continue
            samples = [row for _, row in group]
            start_s, end_s = samples[0]["time_s"], samples[-1]["time_s"]
            flag = f"{EyeMeasurements.SIDES[side]}_occluded"
            occluded_count = sum(row[flag] == 1 for row in samples)
            # 连续变暗还需有遮挡标记支持，允许个别帧漏检。
            duration_s = end_s - start_s
            required_occluded = len(samples) * cls.MIN_OCCLUDED_SHARE
            if duration_s >= cls.MIN_HOLD_S and occluded_count >= required_occluded:
                hold = CoverHold(sequence, side, start_s, end_s, samples)
                yield hold


# 用逐帧的双眼平均角度选取九方位原帧。
class GridSelector:
    # 九宫格每排依次放置向右、居中、向左的方位。
    GRID_POSITIONS = (
        "up_right", "up", "up_left",
        "right", "center", "left",
        "down_right", "down", "down_left",
    )

    # 对双眼水平角和俯仰角齐全的帧取同轴均值，按方位返回原片帧号。
    # 同一原帧可以入选多个方位。
    def __call__(self, rows):
        candidates = []
        for row in rows:
            right = EyeMeasurements.headAngles(row, "right")
            left = EyeMeasurements.headAngles(row, "left")
            if right is None or left is None:
                continue
            right_yaw, right_pitch = right
            left_yaw, left_pitch = left
            yaw = (right_yaw + left_yaw) / 2
            pitch = (right_pitch + left_pitch) / 2
            candidates.append((row["frame_index"], yaw, pitch))
        if not candidates:
            return {}

        # 中心取离零角度最近的帧，斜向取对应两个轴带符号的角度和的最大值。
        center = min(candidates, key=lambda sample: sample[1] ** 2 + sample[2] ** 2)
        by_yaw = itemgetter(1)
        by_pitch = itemgetter(2)
        right = max(candidates, key=by_yaw)
        left = min(candidates, key=by_yaw)
        up = max(candidates, key=by_pitch)
        down = min(candidates, key=by_pitch)
        up_right = max(candidates, key=lambda sample: sample[1] + sample[2])
        up_left = max(candidates, key=lambda sample: -sample[1] + sample[2])
        down_right = max(candidates, key=lambda sample: sample[1] - sample[2])
        down_left = max(candidates, key=lambda sample: -sample[1] - sample[2])
        selected = {
            "up_right": up_right[0],
            "up": up[0],
            "up_left": up_left[0],
            "right": right[0],
            "center": center[0],
            "left": left[0],
            "down_right": down_right[0],
            "down": down[0],
            "down_left": down_left[0],
        }
        return selected
