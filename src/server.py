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

import httpx
import torch
import torch.distributed as dist
from easydict import EasyDict
from fastapi import Depends, FastAPI, HTTPException, status

import wan
from config import OBJECT_STORAGE_PREFIX, valid_t2v_size, verify_bearer_token
from inference import VideoGenerator
from schema import (
    InternalRequestData,
    InternalResponseData,
    MetaData,
    RequestData,
    ResponseData,
    TaskStatus,
)
from utils import save_video_file
from utils.object_uploader.uploader import Uploader
from wan.configs import WAN_CONFIGS

warnings.filterwarnings("ignore")
uploader = Uploader()


class TaskManager:
    """任务管理"""

    def __init__(self, save_dir: str):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self._lock = asyncio.Lock()  # 异步锁
        self.free: bool = True  # 是否空闲

    def _get_metadata_filepath(self, task_id: str) -> Path:
        """返回 metadata 文件路径"""
        return self.save_dir / task_id / "meta.json"

    @staticmethod
    def _read_metadata(path: Path) -> MetaData:
        """读取 metadata 文件信息"""
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return MetaData(**data)

    @staticmethod
    def _write_metadata(path: Path, data: MetaData) -> None:
        """写入 metadata 文件"""
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data.model_dump(), f, ensure_ascii=False, indent=2)

    async def create_task(
        self,
        task_id: str,
        service_type: str,
        prompt: str,
        t2v_size: str | None,
        image_url: str | None = None,
    ) -> None:
        """创建任务"""
        task_dir = self.save_dir / task_id
        task_dir.mkdir(parents=True, exist_ok=True)

        metadata = MetaData(
            service_type=service_type,
            prompt=prompt,
            t2v_size=t2v_size,
            image_url=image_url,
            task_id=task_id,
            status=TaskStatus.CREATED,
            created_at=datetime.now().isoformat(),
        )

        async with self._lock:
            await asyncio.to_thread(
                self._write_metadata,
                self._get_metadata_filepath(task_id),
                metadata,
            )

    async def update_metadata(self, task_id: str, status: str, **kwargs) -> None:
        """更新状态"""
        metadata_filepath = self._get_metadata_filepath(task_id)
        if not metadata_filepath.exists():
            return

        async with self._lock:
            metadata = await asyncio.to_thread(self._read_metadata, metadata_filepath)
            kwargs["status"] = status
            updated_metadata = metadata.model_copy(update=kwargs)
            await asyncio.to_thread(self._write_metadata, metadata_filepath, updated_metadata)

    async def get_metadata(self, task_id: str) -> MetaData | None:
        """获取状态"""
        metadata_filepath = self._get_metadata_filepath(task_id)
        if not metadata_filepath.exists():
            return None

        return await asyncio.to_thread(self._read_metadata, metadata_filepath)

    async def try_acquire_resource(self) -> bool:
        """try to acquire inference resource

        Returns:
            bool: whether acquired resource
        """
        async with self._lock:
            if self.free:
                self.free = False
                return True
            return self.free

    async def release_resource(self) -> None:
        """release inference resource"""
        async with self._lock:
            self.free = True


def execute_generation(
    generator: VideoGenerator,
    args: argparse.Namespace,
    task_id: str,
    service_type: str,
    prompt: str,
    t2v_size: str | None,
    image_url: str | None,
):
    """video generation"""
    save_root = str(Path(args.save_dir) / Path(task_id))
    try:
        # 生成视频
        video = generator.generate(service_type, prompt, t2v_size, save_root, image_url)

        # 显卡同步
        torch.cuda.synchronize()
        if dist.is_initialized():
            dist.barrier()

        # 保存结果（本地持久化到统一的数据卷）
        local_video_path = None
        if generator.rank == 0:
            cfg: EasyDict = WAN_CONFIGS[f"{service_type}-A14B"]
            local_video_path: str = save_video_file(video, save_root, cfg.sample_fps)

        # 清空缓存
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
            status_msg=error_msg,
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

    gen_start_time = time.perf_counter()
    task_save_dir = Path(args.save_dir) / task_id
    os.makedirs(task_save_dir, exist_ok=True)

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
            image_url=image_url,
        )

        async with httpx.AsyncClient(timeout=600) as client:
            resp = await client.post(internal_url, json=payload.model_dump())
            return InternalResponseData(**resp.json())

    try:
        # ==============================
        # start generating
        # ==============================

        gen_tasks: list[asyncio.Task] = []
        for rank in range(world_size):
            gen_tasks.append(asyncio.create_task(post_to_rank(rank)))

        gen_results: list[InternalResponseData] = []
        for gen_task in gen_tasks:
            gen_results.append(await gen_task)

        # ==============================
        # process response
        # ==============================

        error_results: list[InternalResponseData] = []
        for gen_result in gen_results:
            if gen_result.status == TaskStatus.FAILED:
                error_results.append(gen_result)

        # error response
        if error_results:
            error_msg = ""
            for error_result in error_results:
                error_msg += f"Rank[{error_result.rank}] error: {error_result.status_msg}"
            await task_manager.update_metadata(
                task_id=task_id,
                status=TaskStatus.FAILED,
                status_msg=error_msg,
                failed_at=datetime.now().isoformat(),
            )
            raise RuntimeError(error_msg)

        # correct response
        local_video_path: str = gen_results[0].local_video_path
        remote_video_path: str = str(Path(OBJECT_STORAGE_PREFIX) / f"{uuid.uuid4().hex[:8]}.mp4")
        upload_start_time = time.perf_counter()
        video_url = uploader.upload_file(local_video_path, remote_video_path)
        generation_time = round(time.perf_counter() - gen_start_time, 2)
        upload_time = round(time.perf_counter() - upload_start_time, 2)
        await task_manager.update_metadata(
            task_id=task_id,
            status=TaskStatus.SUCCESS,
            video_url=video_url,
            generation_time=generation_time,
            upload_time=upload_time,
            finished_at=datetime.now().isoformat(),
        )
        logging.info(
            f"Task [{task_id}] finished, "
            f"inference time: [{generation_time}] s, "
            f"video upload time: [{upload_time}] s"
        )

    finally:
        # ==============================
        # release inference resource
        # ==============================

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

    # ==============================
    # init all objects
    # ==============================

    app = FastAPI()
    generator = VideoGenerator(t2v_pipe, i2v_pipe, args, rank)
    task_manager = TaskManager(args.save_dir)

    # ==============================
    # all process (compute)
    # ==============================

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
        image_url = req.image_url

        # save running metadata status
        await task_manager.update_metadata(
            task_id=task_id, status=TaskStatus.RUNNING, started_at=datetime.now().isoformat()
        )

        # start generating
        result: InternalResponseData = await asyncio.to_thread(
            execute_generation,
            generator,
            args,
            task_id,
            service_type,
            prompt,
            t2v_size,
            image_url,
        )

        # return processing result
        return result

    # ==============================
    # master process (routing)
    # ==============================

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

            task_info: MetaData | None = await task_manager.get_metadata(task_id)

            return ResponseData(
                task_id=task_id,
                status=TaskStatus.CREATED,
                created_at=task_info.created_at,
                status_msg="Your task has been created.",
            )

        @app.get("/query/{task_id}", response_model=ResponseData, status_code=status.HTTP_200_OK)
        async def query(task_id: str, api_key: bool = Depends(verify_bearer_token)):
            """查询任务"""
            task_info: MetaData | None = await task_manager.get_metadata(task_id)

            if not task_info:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Task [{task_id}] does not exist, please validate your input",
                )

            # 用 MetaData 完整初始化 ResponseData
            response = ResponseData.model_validate(task_info.model_dump())

            if task_info.status == TaskStatus.CREATED:
                response.status_code = 202  # Accepted - 请求已接受但尚未处理
                response.status_msg = "等待处理中..."
            elif task_info.status == TaskStatus.RUNNING:
                response.status_code = 202  # Accepted - 正在处理中
                response.status_msg = "正在生成中..."
            elif task_info.status == TaskStatus.FAILED:
                response.status_code = 500  # Internal Server Error - 处理失败
                response.status_msg = task_info.status_msg
            elif task_info.status == TaskStatus.SUCCESS:
                response.status_code = 200  # OK - 成功完成
                response.status_msg = "生成成功"
                response.video_url = task_info.video_url
                response.generation_time = task_info.generation_time

            return response

        @app.get("/health", status_code=status.HTTP_200_OK)
        async def health():
            """health check

            Returns:
                dict: healthy info
            """
            return {"status": "healthy", "rank": rank, "world_size": world_size}

    return app
