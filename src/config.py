"""
Global Config
"""

import argparse
import logging
import os

from dotenv import load_dotenv
from fastapi import Header, HTTPException

load_dotenv()

# api key
API_KEY = os.getenv("API_KEY")
if not API_KEY:
    raise RuntimeError("Missing environment variable: API_KEY")

# valid t2v output resolution
valid_t2v_size = [
    "720*1280",
    "1280*720",
    "480*832",
    "832*480",
    "704*1280",
    "1280*704",
]

# object storage prefix
OBJECT_STORAGE_PREFIX = os.getenv("OBJECT_STORAGE_PREFIX", "videos")


def parse_args() -> argparse.Namespace:
    """parse args

    Returns:
        argparse.Namespace: configurable args
    """

    # 单卡运行默认配置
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
    parser.add_argument("--convert_model_dtype", action="store_true", help="works without FSDP")
    parser.add_argument("--sample_steps", type=int, default=4)
    parser.add_argument("--base_seed", type=int, default=42)
    parser.add_argument("--api_host", type=str, default="127.0.0.1")
    parser.add_argument("--api_port", type=int, default=8000)
    parser.add_argument("--max_workers", type=int, default=8)
    return parser.parse_args()


def config_logging_format(rank: int) -> None:
    """config logging format

    Args:
        rank (int): process rank
    """
    level = logging.INFO if rank == 0 else logging.ERROR
    logging.basicConfig(
        level=level,
        format=f"Rank[{rank}] %(asctime)s %(levelname)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def verify_bearer_token(authorization: str = Header(None)) -> bool:
    """鉴权

    Args:
        authorization (str, optional): 鉴权方法

    Raises:
        HTTPException: 鉴权失败 401

    Returns:
        bool: 是否鉴权成功
    """
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing Authorization header")

    token = authorization.split("Bearer ")[1]
    if token != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid Token")

    return True
