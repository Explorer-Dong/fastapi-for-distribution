from pathlib import Path

import torch

from wan.utils.utils import save_video


def save_video_file(video: torch.Tensor, save_dir: Path, fps: int) -> str:
    """save video locally"""
    save_dir.mkdir(parents=True, exist_ok=True)
    video_path = save_dir / "video.mp4"

    save_video(
        tensor=video[None],
        save_file=str(video_path),
        fps=fps,
        nrow=1,
        normalize=True,
        value_range=(-1, 1),
    )
    return str(video_path)
