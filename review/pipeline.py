from pathlib import Path

from .output import GazeRenderer, ReviewGrid, ReviewTables, ReviewVideo
from .selection import BaselineSelector, GridSelector


# 用逐帧重建结果选帧并导出复核文件。
class ReviewPipeline:
    # 创建选帧器和输出器，复核视频与九方位图共用渲染器。
    def __init__(self):
        renderer = GazeRenderer()
        self.video_output = ReviewVideo(renderer)
        self.grid_output = ReviewGrid(renderer)
        self.csv_output = ReviewTables()
        self.grid_selector = GridSelector()
        self.baseline_selector = BaselineSelector()

    # 生成复核视频，再按原片帧号导出选帧表和九方位图。
    def __call__(self, result, output):
        source = result.source
        output = Path(output)
        output.mkdir(parents=True)
        video_path = output / "review.mp4"
        by_frame = self.video_output(result, video_path)
        rows = by_frame.values()

        # 在同一段视频中选取九方位和左右眼遮盖基准，缺测位置保留空行。
        grid_frames = dict.fromkeys(GridSelector.GRID_POSITIONS)
        direction_frames = self.grid_selector(rows)
        grid_frames.update(direction_frames)

        baselines = self.baseline_selector(rows)
        baseline_frames = dict.fromkeys(BaselineSelector.BASELINES)
        baseline_frames.update(baselines)
        selected = grid_frames | baseline_frames
        summary = self.csv_output.selectedRows(source, selected, by_frame)
        tiles = self.grid_output.readTiles(source, grid_frames, by_frame)

        csv_path = output / "selected.csv"
        self.csv_output(csv_path, summary)
        self.grid_output(output, tiles)
