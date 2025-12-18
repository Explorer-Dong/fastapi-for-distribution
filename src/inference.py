import logging
import os
import time

import torch
import torch.distributed as dist
from redis import Redis

from redis_vars import SEM_KEY, TASK_KEY
from utils.logging_format import config_logging_format

rds_gpu = Redis(host="127.0.0.1", port=6379, db=0, decode_responses=False)


def init() -> tuple[int, int, int]:
    # init dist env
    rank = int(os.getenv("RANK", 0))
    local_rank = int(os.getenv("LOCAL_RANK", 0))
    world_size = int(os.getenv("WORLD_SIZE", 1))
    torch.cuda.set_device(local_rank)
    if world_size > 1:
        dist.init_process_group(
            backend="nccl", init_method="env://", rank=rank, world_size=world_size
        )

    # init logging format
    config_logging_format(rank=rank)

    return rank, local_rank, world_size


def build_pipeline(service_type: str = "t2v"):
    # TODO
    return "pipe"


def inference(pipe):
    # TODO
    try:
        while True:
            # get task info
            if rank == 0:
                task = rds_gpu.blpop(TASK_KEY, timeout=2)
            else:
                task = None

            obj = [task]
            if dist.is_initialized():
                dist.broadcast_object_list(obj, src=0)
            task = obj[0]

            if task is None:
                logging.info("no task")
                time.sleep(10)
                continue

            logging.info(f"rank: [{rank}], task: [{task}]")

            # generate
            time.sleep(10)
            rds_gpu.incrby(SEM_KEY, 1)

            # save and upload video (rank 0)

    except KeyboardInterrupt:
        logging.info("Stopping...")

    finally:
        torch.cuda.synchronize()
        if dist.is_initialized():
            dist.barrier()
            dist.destroy_process_group()


if __name__ == "__main__":
    rank, local_rank, world_size = init()
    pipe = build_pipeline("t2v")
    inference(pipe=pipe)
