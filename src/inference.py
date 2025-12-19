import logging
import os
import time

import torch
import torch.distributed as dist
from redis import Redis

from redis_vars import SEM_KEY, TASK_KEY
from utils.schema import Task

rds_gpu = Redis(host="127.0.0.1", port=6379, db=0, decode_responses=False)


def _fetch_task() -> Task | None:
    try:
        res = rds_gpu.blpop(TASK_KEY, timeout=2)  # FIFO with API's RPUSH
        if res is None:
            return None
        key, raw = res
    except Exception as e:
        logging.error(f"Error fetching task from Redis: {e}.")
        return None

    task: Task = Task.model_validate_json(raw)
    return task


def init():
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
        level=logging.DEBUG,
        format=f"Rank[{rank}] %(asctime)s %(levelname)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # init pipeline TODO
    pipe = None

    return rank, pipe


def inference(rank: int, pipe):
    try:
        while True:
            # ==============================
            # fetch task from redis
            # ==============================

            if rank == 0:
                task: Task | None = _fetch_task()
            else:
                task = None

            obj_list = [task]
            if dist.is_initialized():
                dist.broadcast_object_list(obj_list, src=0)
            task = obj_list[0]

            if task is None:
                logging.info("no task")
                time.sleep(10)
                continue

            # ==============================
            # generate TODO
            # ==============================

            logging.info(f"task_type: {type(task)}, \ntask: {task}")
            time.sleep(10)

            # release source
            if rank == 0:
                rds_gpu.incrby(SEM_KEY, 1)

            # ==============================
            # save and upload video TODO
            # ==============================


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
