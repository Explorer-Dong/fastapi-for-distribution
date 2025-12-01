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
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import requests
import torch
import torch.distributed as dist
from dotenv import load_dotenv
from easydict import EasyDict
from fastapi import Depends, FastAPI, HTTPException, Request, status

from config import remote_storage_path_prefix, valid_t2v_size, verify_bearer_token
from inference import VideoGenerator
from schema import InternalRequestData, InternalResponseData, MetaData, RequestData, ResponseData
from utils import save_video_file
from utils.uploader import upload_file
from wan.configs import WAN_CONFIGS

load_dotenv()
warnings.filterwarnings("ignore")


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
            status="pending",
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


def execute_generation_internal(
    generator: VideoGenerator,
    args: argparse.Namespace,
    task_id: str,
    service_type: str,
    prompt: str,
    t2v_size: str | None,
    image_url: str | None,
):
    """worker 进程异步生成逻辑"""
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
            status="success",
            rank=generator.rank,
            local_video_path=local_video_path,
        )
    except Exception as e:
        error_msg = str(e)
        logging.error(f"[RANK {generator.rank}] 生成失败: {error_msg}", exc_info=True)
        return InternalResponseData(
            status="failed",
            status_msg=error_msg,
            rank=generator.rank,
        )


async def execute_generation(
    task_id: str,
    service_type: str,
    prompt: str,
    t2v_size: str | None,
    image_url: str | None,
    world_size: int,
    args: argparse.Namespace,
    task_manager: TaskManager,
) -> None:
    """master 进程异步生成逻辑"""

    # 开始生成
    gen_start_time = time.perf_counter()
    save_root = os.path.join(args.save_dir, task_id)
    os.makedirs(save_root, exist_ok=True)

    async def post_to_rank(rank: int) -> InternalResponseData:
        """向所有进程发送请求"""
        internal_url = f"http://127.0.0.1:{args.api_port + rank}/internal_generate"
        payload = InternalRequestData(
            task_id=task_id,
            service_type=service_type,
            prompt=prompt,
            t2v_size=t2v_size,
            image_url=image_url,
        )
        # 使用 asyncio.to_thread 避免阻塞
        return await asyncio.to_thread(
            lambda: InternalResponseData(
                **requests.post(internal_url, json=payload.model_dump(), timeout=600).json()
            )
        )

    results: list[InternalResponseData] = await asyncio.gather(
        *[post_to_rank(rank) for rank in range(world_size)]
    )

    # error response
    errors = [res for res in results if res.status == "failed"]
    if errors:
        error_msg = errors[0].status_msg
        await task_manager.update_metadata(
            task_id,
            "failed",
            status_msg=error_msg,
            failed_at=datetime.now().isoformat(),
        )
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=error_msg)

    # correct response
    local_video_path = results[0].local_video_path
    remote_video_path: str = str(Path(remote_storage_path_prefix) / f"{uuid.uuid4().hex[:8]}.mp4")
    upload_start_time = time.perf_counter()
    video_url = upload_file(local_video_path, remote_video_path)
    end_time = time.perf_counter()

    generation_time = round(end_time - gen_start_time, 2)
    upload_time = round(end_time - upload_start_time, 2)

    await task_manager.update_metadata(
        task_id,
        "success",
        video_url=video_url,
        generation_time=generation_time,
        upload_time=upload_time,
        finished_at=datetime.now().isoformat(),
    )
    logging.info(
        f"task [{task_id}] finished, "
        f"inference time: [{generation_time}] s, "
        f"video upload time: [{upload_time}] s"
    )

    # release inference resource
    await task_manager.release_resource()


def create_app(t2v_pipe, i2v_pipe, args: argparse.Namespace, rank: int, world_size: int) -> FastAPI:
    """创建应用，实现具体的路由逻辑"""

    # 实例化对象
    app = FastAPI()
    generator = VideoGenerator(t2v_pipe, i2v_pipe, args, rank)
    task_manager = TaskManager(args.save_dir)
    thread_pool = ThreadPoolExecutor(max_workers=args.max_workers)

    # 内部进程服务路由（避免所有耗时和不必要的任务）
    @app.post("/internal_generate", response_model=InternalResponseData)
    async def internal_generate(req: Request):
        """内部生成接口（在独立线程中执行）"""
        data = await req.json()

        task_id = data.get("task_id")
        service_type = data.get("service_type", "t2v")
        prompt = data.get("prompt")
        t2v_size = data.get("t2v_size")
        image_url = data.get("image_url")

        if rank == 0:
            await task_manager.update_metadata(
                task_id, "running", started_at=datetime.now().isoformat()
            )

        # 在线程池中执行（避免阻塞事件循环）
        loop = asyncio.get_event_loop()
        result: InternalResponseData = await loop.run_in_executor(
            thread_pool,
            execute_generation_internal,
            generator,
            args,
            task_id,
            service_type,
            prompt,
            t2v_size,
            image_url,
        )

        if result.status == "failed" and rank == 0:
            await task_manager.update_metadata(
                task_id,
                "failed",
                error_message=result.status_msg,
                failed_at=datetime.now().isoformat(),
            )

        return result

    # 主进程控制路由（控制所有计算和 I/O 任务）
    if rank == 0:

        @app.post("/generate", response_model=ResponseData)
        async def generate(req: RequestData, api_key: bool = Depends(verify_bearer_token)):
            """生成视频"""

            # check params
            if req.service_type not in ("t2v", "i2v"):
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Service_type only support t2v or i2v.",
                )
            if req.service_type == "t2v" and req.t2v_size not in valid_t2v_size:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Invalid t2v resolution, now support {valid_t2v_size}",
                )
            if req.service_type == "i2v" and not req.image_url:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Param image_url is necessary if task is i2v.",
                )

            # try to acquire resource
            if not await task_manager.try_acquire_resource():
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="Inference resource is not enought, please try again later.",
                )

            # create task (save metadata)
            timestamp = time.strftime("%Y%m%d-%H%M%S")
            task_id = f"{req.service_type}_{timestamp}_{uuid.uuid4().hex[:8]}"
            await task_manager.create_task(
                task_id,
                req.service_type,
                req.prompt,
                req.t2v_size,
                req.image_url,
            )
            logging.info(f"create [{req.service_type}] task, task_id: {task_id}")

            # run generation (async)
            asyncio.create_task(
                execute_generation(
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

            # return task_id
            return ResponseData(task_id=task_id, status="pending", status_msg="pending task")

        @app.get("/query/{task_id}", response_model=ResponseData)
        async def query(task_id: str, api_key: bool = Depends(verify_bearer_token)):
            """查询任务"""
            task_info: MetaData | None = await task_manager.get_metadata(task_id)

            if not task_info:
                raise HTTPException(status_code=404, detail=f"任务不存在: {task_id}")

            # 用 MetaData 完整初始化 ResponseData
            response = ResponseData.model_validate(task_info.model_dump())

            if task_info.status == "pending":
                response.status_code = 202  # Accepted - 请求已接受但尚未处理
                response.status_msg = "等待处理中..."
            elif task_info.status == "running":
                response.status_code = 202  # Accepted - 正在处理中
                response.status_msg = "正在生成中..."
            elif task_info.status == "failed":
                response.status_code = 500  # Internal Server Error - 处理失败
                response.status_msg = task_info.status_msg
            elif task_info.status == "success":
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
