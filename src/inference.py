"""
Inference Logic
"""

import argparse
import logging
from pathlib import Path

import torch
from easydict import EasyDict

import wan
from utils import download_image
from wan.configs import MAX_AREA_CONFIGS, SIZE_CONFIGS, WAN_CONFIGS


class VideoGenerator:
    """视频生成器"""

    def __init__(
        self, t2v_pipe: wan.WanT2V, i2v_pipe: wan.WanI2V, args: argparse.Namespace, rank: int
    ):
        self.t2v_pipe = t2v_pipe
        self.i2v_pipe = i2v_pipe
        self.args = args
        self.rank = rank

    def generate(
        self,
        service_type: str,
        prompt: str,
        t2v_size: str | None,
        save_root: str,
        image_url: str | None = None,
    ) -> torch.Tensor:
        """generate interface"""

        torch.manual_seed(self.args.base_seed)

        if service_type == "t2v":
            return self._generate_t2v(prompt, t2v_size)
        elif service_type == "i2v":
            return self._generate_i2v(prompt, image_url, save_root)
        else:
            raise ValueError(f"Unsupported service type: [{service_type}].")

    def _generate_t2v(self, prompt: str, t2v_size: str) -> torch.Tensor:
        """Text to Video"""

        cfg: EasyDict = WAN_CONFIGS["t2v-A14B"]
        logging.info(f"T2V is running, prompt is: [{prompt}].")

        video = self.t2v_pipe.generate(
            prompt,
            size=SIZE_CONFIGS[t2v_size],
            frame_num=cfg.frame_num,
            shift=cfg.sample_shift,
            sample_solver="euler",
            sampling_steps=self.args.sample_steps,
            guide_scale=cfg.sample_guide_scale,
            seed=self.args.base_seed,
        )
        return video

    def _generate_i2v(self, prompt: str, image_url: str, save_root: str) -> torch.Tensor:
        """Image to Video"""

        cfg: EasyDict = WAN_CONFIGS["i2v-A14B"]
        img = download_image(image_url, str(Path(save_root) / "input_image.jpg"))
        logging.info(f"I2V is running, prompt is: [{prompt}], image_url is: [{image_url}].")

        video = self.i2v_pipe.generate(
            prompt,
            img,
            max_area=MAX_AREA_CONFIGS["1280*720"],
            frame_num=cfg.frame_num,
            shift=cfg.sample_shift,
            sample_solver="euler",
            sampling_steps=self.args.sample_steps,
            guide_scale=cfg.sample_guide_scale,
            seed=self.args.base_seed,
        )
        return video


def build_pipelines(
    args: argparse.Namespace, rank: int, local_rank: int
) -> tuple[wan.WanI2V, wan.WanI2V]:
    """build wan2.2 generate pipelinen

    Args:
        args (argparse.Namespace): all args
        rank (int): process number
        local_rank (int): process number on local machine [0,7]

    Returns:
        tuple[wan.WanI2V, wan.WanI2V]: pipeline
    """

    common_kwargs = {
        "device_id": local_rank,
        "rank": rank,
        "t5_fsdp": args.t5_fsdp,
        "dit_fsdp": args.dit_fsdp,
        "use_sp": args.use_sp,
        "t5_cpu": args.t5_cpu,
        "convert_model_dtype": args.convert_model_dtype,
    }

    logging.info("Init T2V Pipeline...")
    # t2v_pipe = wan.WanT2V(
    #     config=WAN_CONFIGS["t2v-A14B"],
    #     checkpoint_dir=args.t2v_ckpt_dir,
    #     lora_dir=args.t2v_lora_dir,
    #     **common_kwargs,
    # )
    t2v_pipe = None

    logging.info("Init I2V Pipeline...")
    # i2v_pipe = wan.WanI2V(
    #     config=WAN_CONFIGS["i2v-A14B"],
    #     checkpoint_dir=args.i2v_ckpt_dir,
    #     lora_dir=args.i2v_lora_dir,
    #     **common_kwargs,
    # )
    i2v_pipe = None

    return t2v_pipe, i2v_pipe
