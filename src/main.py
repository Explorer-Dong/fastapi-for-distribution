import argparse
import asyncio
import io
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
import uvicorn
from dotenv import load_dotenv
from easydict import EasyDict
from fastapi import Depends, FastAPI, Header, HTTPException, Request, status
from PIL import Image
from pydantic import BaseModel

import wan
from utils.uploader import upload_file
from wan.configs import MAX_AREA_CONFIGS, SIZE_CONFIGS, WAN_CONFIGS
from wan.utils.utils import save_video

load_dotenv()
warnings.filterwarnings("ignore")


# ==============================
# Global Config
# ==============================

# valid t2v output resolution
valid_t2v_size = [
    "720*1280",
    "1280*720",
    "480*832",
    "832*480",
    "704*1280",
    "1280*704",
]


# ==============================
# API Key
# ==============================

API_KEY = os.getenv("API_KEY")


def verify_bearer_token(authorization: str = Header(None)):
    """鉴权"""
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing Authorization header")

    token = authorization.split("Bearer ")[1]
    if token != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid Token")

    return True


# ==============================
# 数据模型
# ==============================


class RequestData(BaseModel):
    """数据模型 - 请求"""

    service_type: str  # 服务类型：t2v / i2v
    prompt: str  # 文本提示词
    t2v_size: str | None = None  # 文生视频的分辨率
    image_url: str | None = None  # 图片 URL


class ResponseData(BaseModel):
    """数据模型 - 响应"""

    task_id: str | None = None  # 任务 ID
    status: str | None = None  # 任务状态：pending / running / success / failed
    status_code: int | None = None  # 任务响应码：
    status_msg: str | None = None  # 任务执行后的详细描述
    generation_time: float | None = None  # 推理时间
    upload_time: float | None = None  # 视频上传时间
    video_url: str | None = None  # 视频存储 URL
    created_at: str | None = None  # 任务创建时刻
    started_at: str | None = None  # 任务开始时间
    failed_at: str | None = None  # 任务失败时间
    finished_at: str | None = None  # 任务完成时间


class MetaData(RequestData, ResponseData):
    """数据模型 - 保留全部字段用于持久化"""


class InternalRequestData(RequestData):
    """数据模型 - 内部请求"""

    task_id: str | None = None  # 任务 ID


class InternalResponseData(ResponseData):
    """数据模型 - 内部响应"""

    rank: int | None = None  # 进程编号
    local_video_path: str | None = None  # 本地视频持久化路径


# ==============================
# 辅助工具
# ==============================


def parse_args() -> argparse.Namespace:
    """解析参数"""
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
    parser.add_argument("--ulysses_size", type=int, default=8)
    parser.add_argument("--t5_fsdp", action="store_true", default=True)
    parser.add_argument("--dit_fsdp", action="store_true", default=True)
    parser.add_argument("--t5_cpu", action="store_true", default=False)
    parser.add_argument("--sample_steps", type=int, default=4)
    parser.add_argument("--convert_model_dtype", action="store_true")
    parser.add_argument("--base_seed", type=int, default=42)
    parser.add_argument("--api_host", type=str, default="127.0.0.1")
    parser.add_argument("--api_port", type=int, default=8000)
    parser.add_argument("--max_workers", type=int, default=8)
    return parser.parse_args()


def init_logging(rank: int) -> None:
    """初始化日志"""
    level = logging.INFO if rank == 0 else logging.ERROR
    logging.basicConfig(
        level=level,
        format=f"[RANK {rank}] %(asctime)s %(levelname)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def get_dist_env() -> tuple[int, int, int]:
    """获取分布式环境"""
    return (
        int(os.getenv("RANK")),
        int(os.getenv("WORLD_SIZE")),
        int(os.getenv("LOCAL_RANK")),
    )


def download_image(url: str, save_path: str) -> Image.Image:
    """下载图片"""
    try:
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        img = Image.open(io.BytesIO(response.content)).convert("RGB")
        img.save(save_path)
        return img
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"图片下载失败: {str(e)}")


def save_video_file(video: torch.Tensor, save_dir: str, fps: int) -> str:
    """保存视频"""
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    video_path = save_path / "video.mp4"

    save_video(
        tensor=video[None],
        save_file=str(video_path),
        fps=fps,
        nrow=1,
        normalize=True,
        value_range=(-1, 1),
    )
    return str(video_path)


# ==============================
# 推理逻辑
# ==============================


def build_pipelines(args: argparse.Namespace, rank: int, local_rank: int) -> tuple:
    """构建 Pipeline"""
    torch.cuda.set_device(local_rank)

    common_kwargs = {
        "device_id": local_rank,
        "rank": rank,
        "t5_fsdp": args.t5_fsdp,
        "dit_fsdp": args.dit_fsdp,
        "use_sp": args.ulysses_size > 1,
        "t5_cpu": args.t5_cpu,
        "convert_model_dtype": args.convert_model_dtype,
    }

    logging.info("Init T2V Pipeline...")
    t2v_pipe = wan.WanT2V(
        config=WAN_CONFIGS["t2v-A14B"],
        checkpoint_dir=args.t2v_ckpt_dir,
        lora_dir=args.t2v_lora_dir,
        **common_kwargs,
    )
    # t2v_pipe = None

    logging.info("Init I2V Pipeline...")
    i2v_pipe = wan.WanI2V(
        config=WAN_CONFIGS["i2v-A14B"],
        checkpoint_dir=args.i2v_ckpt_dir,
        lora_dir=args.i2v_lora_dir,
        **common_kwargs,
    )
    # i2v_pipe = None

    return t2v_pipe, i2v_pipe


class VideoGenerator:
    """视频生成器"""

    def __init__(self, t2v_pipe, i2v_pipe, args: argparse.Namespace, rank: int):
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
        """统一生成接口"""
        torch.manual_seed(self.args.base_seed)

        if service_type == "t2v":
            return self._generate_t2v(prompt, t2v_size)
        elif service_type == "i2v":
            return self._generate_i2v(prompt, image_url, save_root)
        else:
            raise ValueError(f"不支持的服务类型: {service_type}")

    def _generate_t2v(self, prompt: str, t2v_size: str) -> torch.Tensor:
        """T2V 生成"""
        cfg: EasyDict = WAN_CONFIGS["t2v-A14B"]
        logging.info(f"[RANK {self.rank}] T2V生成: {prompt}")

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

    def _generate_i2v(self, prompt: str, img_url: str, save_root: str) -> torch.Tensor:
        """I2V 生成"""
        cfg: EasyDict = WAN_CONFIGS["i2v-A14B"]

        # 下载图片
        image_path = os.path.join(save_root, "input_image.jpg")
        img = download_image(img_url, image_path)

        logging.info(f"[RANK {self.rank}] I2V生成: {img_url}")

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


# ==============================
# 服务逻辑
# ==============================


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

    async def can_accept_task(self) -> bool:
        """检查是否可以接受新任务"""
        async with self._lock:
            return self.free

    async def change_status(self) -> None:
        """改变活跃状态"""
        async with self._lock:
            self.free ^= True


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
        internal_url = f"http://{args.api_host}:{args.api_port + rank}/internal_generate"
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

    # 错误响应
    errors = [res for res in results if res.status == "failed"]
    if errors:
        error_msg = errors[0].status_msg
        await task_manager.update_metadata(
            task_id,
            "failed",
            status_msg=error_msg,
            failed_at=datetime.now().isoformat(),
        )
        logging.error(f"任务 {task_id} 失败: {error_msg}")
        return

    # 正确响应
    local_video_path = results[0].local_video_path
    remote_video_path: str = str(Path("video") / f"{uuid.uuid4().hex[:8]}.mp4")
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
        f"任务 [{task_id}] 完成，推理耗时: [{generation_time}] 秒，视频上传耗时：[{upload_time}] 秒"
    )

    # 切换为空闲
    await task_manager.change_status()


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

            # 验证参数
            if req.service_type not in ("t2v", "i2v"):
                raise HTTPException(status_code=400, detail="service_type 必须为 't2v' 或 'i2v'")
            if req.service_type == "t2v" and req.t2v_size not in valid_t2v_size:
                raise HTTPException(
                    status_code=400,
                    detail=f"invalid t2v resolution, now support {valid_t2v_size}",
                )
            if req.service_type == "i2v" and not req.image_url:
                raise HTTPException(status_code=400, detail="i2v 必须提供 image_url")

            # 检查是否可以接受新任务
            if not await task_manager.can_accept_task():
                raise HTTPException(status_code=503, detail="推理资源不足，请稍后再试。")

            # 创建任务
            timestamp = time.strftime("%Y%m%d-%H%M%S")
            task_id = f"{req.service_type}_{timestamp}_{uuid.uuid4().hex[:8]}"
            await task_manager.create_task(
                task_id,
                req.service_type,
                req.prompt,
                req.t2v_size,
                req.image_url,
            )
            logging.info(f"创建任务: {task_id}, 类型: {req.service_type}")

            # 切换为繁忙
            await task_manager.change_status()

            # 异步执行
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

            return ResponseData(task_id=task_id, status="pending", status_msg="任务处理中")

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


# ==============================
# 全局入口
# ==============================


def main():
    """主程序"""
    args = parse_args()
    rank, world_size, local_rank = get_dist_env()

    init_logging(rank)

    # 检查 API Key 配置（仅主进程检查）
    if rank == 0:
        if not os.getenv("API_KEY"):
            logging.warning("警告: 未设置 API_KEY 环境变量，服务将无法正常使用！")
            logging.warning("请设置环境变量: export API_KEY='your-secret-key'")
        else:
            logging.info("已加载 API Key 配置")

    # 初始化分布式
    if world_size > 1:
        dist.init_process_group(
            backend="nccl",
            init_method="env://",
            rank=rank,
            world_size=world_size,
            device_id=torch.device(f"cuda:{local_rank}"),
        )
        torch.cuda.set_device(local_rank)

    # 构建 Pipeline 和 FastAPI 应用
    t2v_pipe, i2v_pipe = build_pipelines(args, rank, local_rank)
    app = create_app(t2v_pipe, i2v_pipe, args, rank, world_size)

    # 启动服务
    port = args.api_port + rank
    logging.info(f"[RANK {rank}] 启动服务: {args.api_host}:{port}")
    uvicorn.run(app, host=args.api_host, port=port, log_level="error", access_log=False)


if __name__ == "__main__":
    main()
