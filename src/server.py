"""
FastAPI Server Backend
"""

import argparse
import asyncio
import json
import logging
import os
import time
import uuid
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
import torch
import torch.distributed as dist
from easydict import EasyDict
from fastapi import Depends, FastAPI, HTTPException, status

import wan
from config import OBJECT_STORAGE_PREFIX, valid_t2v_size
from inference import VideoGenerator
from schema import (
    InternalRequestData,
    InternalResponseData,
    MetaData,
    RequestData,
    ResponseData,
    TaskStatus,
)
from utils import download_image, save_video_file, verify_bearer_token
from utils.object_uploader.uploader import Uploader
from wan.configs import WAN_CONFIGS

warnings.filterwarnings("ignore")
uploader = Uploader()


class TaskManager:
    """task manager"""

    def __init__(self, save_dir: str):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.file_lock = asyncio.Lock()
        self.resource_lock = asyncio.Lock()
        self.free: bool = True  # whether inference is available

    @staticmethod
    def blocking_read_json(path: Path) -> dict[str, Any]:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return data

    @staticmethod
    def blocking_write_json(path: Path, json_data: dict[str, Any]) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(json_data, f, ensure_ascii=False, indent=2)

    async def create_task(
        self,
        task_id: str,
        service_type: str,
        prompt: str,
        t2v_size: str | None,
        image_url: str | None = None,
    ) -> None:
        """create new task"""

        # create persistent folder
        task_dir = self.save_dir / task_id
        task_dir.mkdir(parents=True, exist_ok=True)

        # create persistent metadata
        metadata = MetaData(
            service_type=service_type,
            prompt=prompt,
            t2v_size=t2v_size,
            image_url=image_url,
            task_id=task_id,
            status=TaskStatus.CREATED,
            created_at=datetime.now().isoformat(),
        )
        await self.write_metadata(task_id=task_id, data=metadata)

    async def read_metadata(self, task_id: str) -> MetaData | None:
        """read metadata file (coroutine safe & async)"""
        async with self.file_lock:
            path = Path(self.save_dir) / task_id / "meta.json"
            if not path.exists():
                return None
            data = await asyncio.to_thread(self.blocking_read_json, path)
            return MetaData(**data)

    async def write_metadata(self, task_id: str, data: MetaData) -> None:
        """write metadata file (coroutine safe & async)"""
        async with self.file_lock:
            path = Path(self.save_dir) / task_id / "meta.json"
            if not path.exists():
                # first write (create)
                await asyncio.to_thread(self.blocking_write_json, path, data.model_dump())
            else:
                # update data (merge)
                origin_data: MetaData = MetaData(
                    **await asyncio.to_thread(self.blocking_read_json, path)
                )
                merged_data = origin_data.model_copy(update=data.model_dump())
                await asyncio.to_thread(self.blocking_write_json, path, merged_data.model_dump())

    async def try_acquire_resource(self) -> bool:
        """try to acquire inference resource"""
        async with self.resource_lock:
            if self.free:
                self.free = False
                return True
            return False

    async def release_resource(self) -> None:
        """release inference resource"""
        async with self.resource_lock:
            self.free = True


def execute_generation(
    generator: VideoGenerator,
    service_type: str,
    prompt: str,
    t2v_size: str | None,
    image_path: str | None,
    task_save_dir: str,
):
    """video generation (blocking due to depend on GPU)"""

    try:
        # generate
        video = generator.generate(service_type, prompt, t2v_size, image_path)

        # sync GPU to support FSDP
        torch.cuda.synchronize()
        if dist.is_initialized():
            dist.barrier()

        # persist generated video
        local_video_path = None
        if generator.rank == 0:
            cfg: EasyDict = WAN_CONFIGS[f"{service_type}-A14B"]
            save_start_time = time.perf_counter()
            local_video_path: str = save_video_file(video, task_save_dir, cfg.sample_fps)
            save_time = time.perf_counter() - save_start_time
            logging.info(f"Saving video locally cost: [{round(save_time, 2)}]s")

        # clear cache
        del video
        torch.cuda.empty_cache()

        return InternalResponseData(
            status=TaskStatus.SUCCESS,
            rank=generator.rank,
            local_video_path=local_video_path,
        )
    except Exception as e:
        error_msg = str(e)
        return InternalResponseData(
            status=TaskStatus.FAILED,
            error_msg=error_msg,
            rank=generator.rank,
        )


async def control_generation(
    task_id: str,
    service_type: str,
    prompt: str,
    t2v_size: str | None,
    image_url: str | None,
    world_size: int,
    args: argparse.Namespace,
    task_manager: TaskManager,
) -> None:
    """control generation task

    Args:
        task_id (str): unique task id
        service_type (str): service type (t2v or i2v)
        prompt (str): text prompt
        t2v_size (str | None): t2v resolution (necessary when t2v)
        image_url (str | None): image url (necessary when i2v)
        world_size (int): process/GPU number
        args (argparse.Namespace): args object
        task_manager (TaskManager): task manager object

    Raises:
        RuntimeError: internal error
    """

    task_start_moment: float = time.perf_counter()

    task_save_dir: Path = Path(args.save_dir) / task_id
    os.makedirs(task_save_dir, exist_ok=True)

    # download image
    image_path = None
    download_time = None
    if image_url:
        doanload_start_moment = time.perf_counter()
        image_path: Path = download_image(url=image_url, save_dir=task_save_dir)
        download_time = round(time.perf_counter() - doanload_start_moment, 2)

    async def post_to_rank(rank: int) -> InternalResponseData:
        """post to all worker process

        Args:
            rank (int): process number

        Returns:
            InternalResponseData: internal response data
        """

        internal_url = f"http://127.0.0.1:{args.api_port + rank}/internal_generate"

        payload = InternalRequestData(
            task_id=task_id,
            service_type=service_type,
            prompt=prompt,
            t2v_size=t2v_size,
            image_path=None if not image_path else str(image_path),
            task_save_dir=str(task_save_dir),
        )

        async with httpx.AsyncClient(timeout=600) as client:
            resp = await client.post(internal_url, json=payload.model_dump())
            return InternalResponseData(**resp.json())

    try:
        # start generating
        gen_start_moment = time.perf_counter()
        gen_tasks: list[asyncio.Task] = []
        for rank in range(world_size):
            gen_tasks.append(asyncio.create_task(post_to_rank(rank)))
        gen_results: list[InternalResponseData] = []
        for gen_task in gen_tasks:
            gen_results.append(await gen_task)
        gen_time = round(time.perf_counter() - gen_start_moment, 2)

        # error response
        error_results: list[InternalResponseData] = []
        for gen_result in gen_results:
            if gen_result.status == TaskStatus.FAILED:
                error_results.append(gen_result)
        if error_results:
            error_msg = ""
            for error_result in error_results:
                error_msg += f"Rank[{error_result.rank}] error: {error_result.error_msg}"
            error_metadata = MetaData(
                task_id=task_id,
                status=TaskStatus.FAILED,
                error_msg=error_msg,
                failed_at=datetime.now().isoformat(),
            )
            await task_manager.write_metadata(task_id=task_id, data=error_metadata)
            raise RuntimeError(error_msg)

        # upload generated video
        local_video_path: str = gen_results[0].local_video_path
        remote_video_path: str = str(Path(OBJECT_STORAGE_PREFIX) / f"{uuid.uuid4().hex[:8]}.mp4")

        upload_start_moment = time.perf_counter()
        video_url = uploader.upload_file(local_video_path, remote_video_path)
        upload_time = round(time.perf_counter() - upload_start_moment, 2)

        total_time = round(time.perf_counter() - task_start_moment, 2)

        correct_metadata = MetaData(
            task_id=task_id,
            status=TaskStatus.SUCCESS,
            video_url=video_url,
            total_time=total_time,
            download_time=download_time,
            generation_time=gen_time,
            upload_time=upload_time,
            finished_at=datetime.now().isoformat(),
        )

        await task_manager.write_metadata(task_id=task_id, data=correct_metadata)
        logging.info(
            f"Task [{task_id}] finished, "
            f"total time (include saving locally): [{total_time}] s, "
            f"download time: [{download_time}] s, "
            f"generation time: [{gen_time}] s, "
            f"upload time: [{upload_time}] s."
        )

    finally:
        # release inference resource
        await task_manager.release_resource()


def create_app(
    t2v_pipe: wan.WanT2V, i2v_pipe: wan.WanI2V, args: argparse.Namespace, rank: int, world_size: int
) -> FastAPI:
    """create FastAPI applicaiton

    Args:
        t2v_pipe (wan.WanT2V): Wan2.2 T2V A14B model
        i2v_pipe (wan.WanI2V): Wan2.2 I2V A14B model
        args (argparse.Namespace): all args
        rank (int): process number
        world_size (int): process count

    Returns:
        FastAPI: FastAPI object
    """

    # init all objects
    app = FastAPI()
    generator = VideoGenerator(t2v_pipe, i2v_pipe, args, rank)
    task_manager = TaskManager(args.save_dir)

    # all process (compute)
    @app.post("/internal_generate", response_model=InternalResponseData)
    async def internal_generate(req: InternalRequestData) -> InternalResponseData:
        """internal generate routing

        Args:
            req (InternalRequestData): internal request data

        Returns:
            InternalResponseData: internal response data
        """

        # parse request field
        task_id = req.task_id
        service_type = req.service_type
        prompt = req.prompt
        t2v_size = req.t2v_size
        image_path = req.image_path
        task_save_dir = req.task_save_dir

        # save running metadata status
        if rank == 0:
            await task_manager.write_metadata(
                task_id=task_id,
                data=MetaData(
                    task_id=task_id,
                    status=TaskStatus.RUNNING,
                    started_at=datetime.now().isoformat(),
                ),
            )

        # start generating
        result: InternalResponseData = await asyncio.to_thread(
            execute_generation, generator, service_type, prompt, t2v_size, image_path, task_save_dir
        )

        # return processing result
        return result

    # master process (routing)
    if rank == 0:

        @app.post("/generate", response_model=ResponseData, status_code=status.HTTP_202_ACCEPTED)
        async def generate(
            req: RequestData, api_key: bool = Depends(verify_bearer_token)
        ) -> ResponseData:
            """generate routing

            Args:
                req (RequestData): request data
                api_key (bool, optional): auth. Defaults to Depends(verify_bearer_token).

            Raises:
                HTTPException: 400 (invalid param)
                HTTPException: 503 (busy server)

            Returns:
                ResponseData: response data
            """

            # ==============================
            # check params
            # ==============================

            # service type
            if req.service_type not in ("t2v", "i2v"):
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Service_type only support t2v or i2v.",
                )

            # T2V need resolution param
            if req.service_type == "t2v" and req.t2v_size not in valid_t2v_size:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Invalid t2v resolution, now support {valid_t2v_size}",
                )

            # I2V need image url param
            if req.service_type == "i2v" and not req.image_url:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Param image_url is necessary if task is i2v.",
                )

            # ==============================
            # acquire resource
            # ==============================

            if not await task_manager.try_acquire_resource():
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="Inference resource is not enought, please try again later.",
                )

            # ==============================
            # start generating (async)
            # ==============================

            # create task (save metadata)
            task_id = f"{req.service_type}_{time.strftime('%Y%m%d-%H%M%S')}_{uuid.uuid4().hex[:8]}"
            await task_manager.create_task(
                task_id,
                req.service_type,
                req.prompt,
                req.t2v_size,
                req.image_url,
            )
            logging.info(f"Create [{req.service_type}] task, task_id: {task_id}.")

            # commit async task to event loop
            asyncio.create_task(
                control_generation(
                    task_id,
                    req.service_type,
                    req.prompt,
                    req.t2v_size,
                    req.image_url,
                    world_size,
                    args,
                    task_manager,
                )
            )

            # ==============================
            # return task id immediately
            # ==============================

            metadata: MetaData | None = await task_manager.read_metadata(task_id)

            return ResponseData(
                task_id=task_id,
                status=TaskStatus.CREATED,
                created_at=metadata.created_at,
            )

        @app.get("/query/{task_id}", response_model=ResponseData, status_code=status.HTTP_200_OK)
        async def query(task_id: str, api_key: bool = Depends(verify_bearer_token)) -> ResponseData:
            """query task progress

            Args:
                task_id (str): task id
                api_key (bool, optional): auth. Defaults to Depends(verify_bearer_token).

            Raises:
                HTTPException: 404 (invalid task id)

            Returns:
                ResponseData: response data
            """

            metadata: MetaData | None = await task_manager.read_metadata(task_id)

            if not metadata:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Task [{task_id}] does not exist, please validate task_id",
                )

            # init ResponseData with MetaData
            response = ResponseData.model_validate(metadata.model_dump())

            return response

        @app.get("/health", status_code=status.HTTP_200_OK)
        async def health():
            """health check

            Returns:
                dict: healthy info
            """
            return {"status": "healthy", "rank": rank, "world_size": world_size}

    return app
