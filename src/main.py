import logging

import torch
import torch.distributed as dist
import uvicorn

from inference import build_pipelines
from server import create_app
from utils import config_logging_format, get_dist_env, parse_args


def main():
    # setup
    args = parse_args()
    rank, world_size, local_rank = get_dist_env()
    config_logging_format(rank)
    torch.cuda.set_device(local_rank)

    # init distributed torch backend
    if world_size > 1:
        dist.init_process_group(
            backend="nccl",
            init_method="env://",
            rank=rank,
            world_size=world_size,
            device_id=torch.device(f"cuda:{local_rank}"),
        )

    # build inference pipeline
    t2v_pipe, i2v_pipe = build_pipelines(args, rank, local_rank)

    # start FastAPI server
    app = create_app(t2v_pipe, i2v_pipe, args, rank, world_size)
    port = args.api_port + rank
    logging.info(f"Start server at: [{args.api_host}:{port}]")
    uvicorn.run(app, host=args.api_host, port=port, log_level="error", access_log=False)


if __name__ == "__main__":
    main()
