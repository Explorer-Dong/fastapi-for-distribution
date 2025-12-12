"""
Customized Tools
"""

import argparse
import io
import logging
import os
from pathlib import Path

import requests
import torch
from fastapi import Header, HTTPException, status
from PIL import Image

from config import API_KEY
from wan.utils.utils import save_video


def parse_args() -> argparse.Namespace:
    """parse args

    Returns:
        argparse.Namespace: configurable args
    """

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--t2v_ckpt_dir",
        type=str,
        default="/data/models/text-or-image-to-video-models/Wan2.2-T2V-A14B",
    )
    parser.add_argument(
        "--t2v_lora_dir",
        type=str,
        default="/data/models/text-or-image-to-video-models/Wan2.2-Lightning/Wan2.2-T2V-A14B-4steps-lora-rank64-Seko-V2.0",
    )
    parser.add_argument(
        "--i2v_ckpt_dir",
        type=str,
        default="/data/models/text-or-image-to-video-models/Wan2.2-I2V-A14B",
    )
    parser.add_argument(
        "--i2v_lora_dir",
        type=str,
        default="/data/models/text-or-image-to-video-models/Wan2.2-Lightning/Wan2.2-I2V-A14B-4steps-lora-rank64-Seko-V1",
    )
    parser.add_argument("--save_dir", type=str, default="/codespace/generate_results")
    parser.add_argument("--use_sp", action="store_true")
    parser.add_argument("--t5_fsdp", action="store_true")
    parser.add_argument("--dit_fsdp", action="store_true")
    parser.add_argument("--t5_cpu", action="store_true")
    parser.add_argument("--convert_model_dtype", action="store_true", help="Works without FSDP.")
    parser.add_argument("--sample_steps", type=int, default=4)
    parser.add_argument("--base_seed", type=int, default=42)
    parser.add_argument("--api_host", type=str, default="127.0.0.1")
    parser.add_argument("--api_port", type=int, default=8000)
    return parser.parse_args()


def config_logging_format(rank: int) -> None:
    """config logging format

    Args:
        rank (int): process rank
    """

    logging.basicConfig(
        level=logging.INFO if rank == 0 else logging.ERROR,
        format=f"Rank[{rank}] %(asctime)s %(levelname)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def verify_bearer_token(authorization: str = Header(None)) -> bool:
    """auth method"""

    if not authorization:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="Missing Authorization header."
        )

    if not authorization.startswith("Bearer "):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="Wrong Authorization method."
        )

    input_api_key = authorization.split("Bearer ")[1]
    if input_api_key != API_KEY:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail=f"Invalid API Key: [{input_api_key}]."
        )

    return True


def get_dist_env() -> tuple[int, int, int]:
    """get distribution environment variable"""
    return (
        int(os.getenv("RANK", 0)),
        int(os.getenv("WORLD_SIZE", 1)),
        int(os.getenv("LOCAL_RANK", 0)),
    )


def download_image(url: str, save_dir: Path) -> Path:
    """download image (blocking)"""
    try:
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        img = Image.open(io.BytesIO(response.content)).convert("RGB")
        image_path = save_dir / "input_image.png"
        img.save(image_path)
        return image_path
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=f"Download image failed: {str(e)}"
        )


def save_video_file(video: torch.Tensor, save_dir: str, fps: int) -> str:
    """save video locally"""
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
