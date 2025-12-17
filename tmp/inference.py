import os
import time

import torch
import torch.distributed as dist
from redis import Redis

rds_gpu = Redis(host="127.0.0.1", port=6379, db=0, decode_responses=False)


def run_torch_backend():
    # initialize distributed environment
    rank = int(os.getenv("RANK", 0))
    local_rank = int(os.getenv("LOCAL_RANK", 0))
    world_size = int(os.getenv("WORLD_SIZE", 1))
    torch.cuda.set_device(local_rank)
    if world_size > 1:
        dist.init_process_group(
            backend="nccl", init_method="env://", rank=rank, world_size=world_size
        )

    # build pipeline

    # inference
    try:
        while True:
            # get task info
            if rank == 0:
                task = rds_gpu.blpop("task", timeout=2)
            else:
                task = None

            obj = [task]
            if dist.is_initialized():
                dist.broadcast_object_list(obj, src=0)
            task = obj[0]

            if task is None:
                print(f"rank{rank}: no task")
                time.sleep(10)
                continue

            print(f"rank: [{rank}], task: [{task}]")

            # generate
            # rank 0 save and upload video

    except KeyboardInterrupt:
        print("Stopping...")

    finally:
        torch.cuda.synchronize()
        if dist.is_initialized():
            dist.barrier()
            dist.destroy_process_group()


if __name__ == "__main__":
    run_torch_backend()
