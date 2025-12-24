import logging
import os
import time
import warnings
from pathlib import Path

import torch
import torch.distributed as dist
from easydict import EasyDict
from redis import Redis

import wan
from redis_vars import SEM_KEY, TASK_KEY
from utils.parse_args import parse_args
from utils.save_video import save_video_file
from utils.schema import Task
from wan.configs import SIZE_CONFIGS, WAN_CONFIGS

warnings.filterwarnings("ignore")
rds_gpu = Redis(host="127.0.0.1", port=6379, db=0, decode_responses=False)
args = parse_args()


def _fetch_task() -> Task | None:
    try:
        res = rds_gpu.blpop([TASK_KEY], timeout=2)  # FIFO with API's RPUSH
        if res is None:
            return None
        key, raw = res
    except Exception as e:
        logging.error(f"Error fetching task from Redis: {e}.")
        return None

    task: Task = Task.model_validate_json(raw)
    return task


def init() -> tuple[int, wan.WanT2V]:
    """init torch dist backend
    Returns: (rank, wan_pipe)
    """

    # init dist env
    rank = int(os.getenv("RANK", 0))
    local_rank = int(os.getenv("LOCAL_RANK", 0))
    world_size = int(os.getenv("WORLD_SIZE", 1))
    torch.cuda.set_device(local_rank)
    if world_size > 1:
        dist.init_process_group(
            backend="nccl",
            init_method="env://",
            rank=rank,
            world_size=world_size,
            device_id=torch.device(f"cuda:{local_rank}"),
        )

    # init logging format
    logging.basicConfig(
        level=logging.DEBUG if rank == 0 else logging.ERROR,
        format=f"Rank[{rank}] %(asctime)s %(levelname)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # init pipeline
    common_kwargs = {
        "device_id": local_rank,
        "rank": rank,
        "t5_fsdp": args.t5_fsdp,
        "dit_fsdp": args.dit_fsdp,
        "use_sp": args.use_sp,
        "t5_cpu": args.t5_cpu,
        "convert_model_dtype": args.convert_model_dtype,
    }
    logging.debug("Init T2V Pipeline Start.")
    pipe_start_time = time.perf_counter()
    pipe = wan.WanT2V(
        config=WAN_CONFIGS["t2v-A14B"],
        checkpoint_dir=args.t2v_ckpt_dir,
        lora_dir=args.t2v_lora_dir,
        **common_kwargs,
    )
    pipe_end_time = time.perf_counter()
    logging.debug(f"Init T2V Pipeline Done. Cost [{pipe_end_time - pipe_start_time:.1f}] s.")

    return rank, pipe


def inference(rank: int, pipe):
    try:
        while True:
            # ==============================
            # fetch task from redis
            # ==============================

            # fetch task
            if rank == 0:
                task: Task | None = _fetch_task()
            else:
                task = None

            # sync task
            obj_list = [task]
            if dist.is_initialized():
                dist.broadcast_object_list(obj_list, src=0)
            task = obj_list[0]
            if task is None:
                continue

            # parse task metadata
            task_id = task.task_id
            prompt = task.payload.prompt
            seed = task.payload.seed

            # ==============================
            # generate
            # ==============================

            cfg: EasyDict = WAN_CONFIGS["t2v-A14B"]

            logging.debug(f"T2V task [{task_id}] start, prompt is: [{prompt}].")
            gen_start_time = time.perf_counter()

            video = pipe.generate(
                prompt,
                size=SIZE_CONFIGS["1280*720"],
                frame_num=cfg.frame_num,
                shift=cfg.sample_shift,
                sample_solver="euler",
                sampling_steps=args.sample_steps,
                guide_scale=cfg.sample_guide_scale,
                seed=seed,
            )

            gen_end_time = time.perf_counter()
            logging.debug(
                f"T2V task [{task_id}] done, cost [{gen_end_time - gen_start_time:.1f}] s."
            )

            if rank == 0:
                # save video
                task_save_dir: Path = Path(args.save_dir) / task_id
                local_video_path: str = save_video_file(video, task_save_dir, cfg.sample_fps)
                logging.debug(f"Save task [{task_id}] to [{local_video_path}].")

                # release source
                rds_gpu.incrby(SEM_KEY, 1)

                # upload video TODO

    except KeyboardInterrupt:
        logging.debug("Stopping...")

    finally:
        torch.cuda.synchronize()
        if dist.is_initialized():
            dist.barrier()
            dist.destroy_process_group()


if __name__ == "__main__":
    rank, pipe = init()
    inference(rank, pipe)
