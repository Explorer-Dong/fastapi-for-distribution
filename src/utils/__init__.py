"""
Customized Tools
"""

import io
import os
from pathlib import Path

import requests
import torch
from fastapi import HTTPException
from PIL import Image

from wan.utils.utils import save_video


def get_dist_env() -> tuple[int, int, int]:
    """获取分布式环境"""
    return (
        int(os.getenv("RANK", 0)),
        int(os.getenv("WORLD_SIZE", 1)),
        int(os.getenv("LOCAL_RANK", 0)),
    )


def download_image(url: str, save_path: str) -> Image.Image:
    """下载图片"""
    try:
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        img = Image.open(io.BytesIO(response.content)).convert("RGB")
        img.save(save_path)
        return img
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"图片下载失败: {str(e)}")


def save_video_file(video: torch.Tensor, save_dir: str, fps: int) -> str:
    """保存视频"""
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    video_path = save_path / "video.mp4"

    save_video(
        tensor=video[None],
        save_file=str(video_path),
        fps=fps,
        nrow=1,
        normalize=True,
        value_range=(-1, 1),
    )
    return str(video_path)
