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
from typing import Any, Dict, Optional, Tuple

import requests
import torch
import torch.distributed as dist
import uvicorn
from PIL import Image
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

import wan
from wan.configs import MAX_AREA_CONFIGS, SIZE_CONFIGS, WAN_CONFIGS
from wan.utils.utils import save_video

warnings.filterwarnings("ignore")


# ====================== 数据模型 ======================
class GenerateRequest(BaseModel):
    """生成请求"""
    service_type: str = Field(..., description="t2v 或 i2v")
    prompt: str = Field(..., description="提示词")
    image_url: Optional[str] = Field(None, description="图片URL(i2v必需)")
    
    class Config:
        extra = "allow"


class TaskResponse(BaseModel):
    """统一响应模型"""
    task_id: str
    status: str
    message: Optional[str] = None
    video_path: Optional[str] = None
    generation_time: Optional[float] = None
    error_message: Optional[str] = None


# ====================== 任务管理器 ======================
class TaskManager:
    """任务管理（线程安全）"""
    
    def __init__(self, save_dir: str):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self._lock = asyncio.Lock()  # 异步锁
    
    def _status_file(self, task_id: str) -> Path:
        """状态文件路径"""
        return self.save_dir / task_id / "status.json"
    
    async def create_task(self, task_id: str, service_type: str, prompt: str,
                          image_url: Optional[str] = None) -> None:
        """创建任务"""
        task_dir = self.save_dir / task_id
        task_dir.mkdir(parents=True, exist_ok=True)
        
        task_info = {
            "task_id": task_id,
            "service_type": service_type,
            "prompt": prompt,
            "image_url": image_url,
            "status": "pending",
            "created_at": datetime.now().isoformat(),
        }
        
        async with self._lock:
            await asyncio.to_thread(
                self._write_status, self._status_file(task_id), task_info
            )
    
    async def update_status(self, task_id: str, status: str, **kwargs) -> None:
        """更新状态"""
        status_file = self._status_file(task_id)
        if not status_file.exists():
            return
        
        async with self._lock:
            task_info = await asyncio.to_thread(self._read_status, status_file)
            if task_info:
                task_info.update(status=status, updated_at=datetime.now().isoformat(), **kwargs)
                await asyncio.to_thread(self._write_status, status_file, task_info)
    
    async def get_status(self, task_id: str) -> Optional[Dict[str, Any]]:
        """获取状态"""
        status_file = self._status_file(task_id)
        if not status_file.exists():
            return None
        
        return await asyncio.to_thread(self._read_status, status_file)
    
    @staticmethod
    def _read_status(path: Path) -> Optional[Dict[str, Any]]:
        """读取状态文件"""
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None
    
    @staticmethod
    def _write_status(path: Path, data: Dict[str, Any]) -> None:
        """写入状态文件"""
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)


# ====================== 配置解析 ======================
def parse_args() -> argparse.Namespace:
    """解析参数"""
    parser = argparse.ArgumentParser(description="WAN 视频生成服务")
    parser.add_argument("--t2v_ckpt_dir", type=str, default="./Wan2.2-T2V-A14B")
    parser.add_argument("--t2v_lora_dir", type=str,
                        default="./Wan2.2-Lightning/Wan2.2-T2V-A14B-4steps-lora-rank64-Seko-V2.0")
    parser.add_argument("--i2v_ckpt_dir", type=str, default="./Wan2.2-I2V-A14B")
    parser.add_argument("--i2v_lora_dir", type=str,
                        default="./Wan2.2-Lightning/Wan2.2-I2V-A14B-4steps-lora-rank64-Seko-V1")
    parser.add_argument("--save_dir", type=str, default="test")
    parser.add_argument("--ulysses_size", type=int, default=8)
    parser.add_argument("--t5_fsdp", action="store_true", default=True)
    parser.add_argument("--dit_fsdp", action="store_true", default=True)
    parser.add_argument("--t5_cpu", action="store_true", default=False)
    parser.add_argument("--sample_steps", type=int, default=4)
    parser.add_argument("--convert_model_dtype", action="store_true")
    parser.add_argument("--base_seed", type=int, default=42)
    parser.add_argument("--api_host", type=str, default="127.0.0.1")
    parser.add_argument("--api_port", type=int, default=8000)
    parser.add_argument("--max_workers", type=int, default=2)  # 线程池大小
    return parser.parse_args()


# ====================== 工具函数 ======================
def init_logging(rank: int) -> None:
    """初始化日志"""
    level = logging.INFO if rank == 0 else logging.ERROR
    logging.basicConfig(
        level=level,
        format=f"[RANK {rank}] %(asctime)s %(levelname)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )


def get_dist_env() -> Tuple[int, int, int]:
    """获取分布式环境"""
    return (int(os.getenv("RANK", 0)),
            int(os.getenv("WORLD_SIZE", 1)),
            int(os.getenv("LOCAL_RANK", 0)))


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
        value_range=(-1, 1)
    )
    return str(video_path)


# ====================== Pipeline初始化 ======================
def build_pipelines(args: argparse.Namespace, rank: int, local_rank: int) -> Tuple:
    """构建Pipeline"""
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
        **common_kwargs
    )
    
    logging.info("Init I2V Pipeline...")
    # i2v_pipe = wan.WanI2V(
    #     config=WAN_CONFIGS["i2v-A14B"],
    #     checkpoint_dir=args.i2v_ckpt_dir,
    #     lora_dir=args.i2v_lora_dir,
    #     **common_kwargs
    # )
    i2v_pipe = None
    
    return t2v_pipe, i2v_pipe


# ====================== 视频生成 ======================
class VideoGenerator:
    """视频生成器"""
    
    def __init__(self, t2v_pipe, i2v_pipe, args: argparse.Namespace, rank: int):
        self.t2v_pipe = t2v_pipe
        self.i2v_pipe = i2v_pipe
        self.args = args
        self.rank = rank
    
    def generate(self, service_type: str, prompt: str, save_root: str,
                 image_url: Optional[str] = None) -> Tuple[torch.Tensor, Optional[str]]:
        """统一生成接口（同步阻塞函数）"""
        torch.manual_seed(self.args.base_seed)
        
        if service_type == "t2v":
            return self._generate_t2v(prompt, save_root), None
        elif service_type == "i2v":
            return self._generate_i2v(prompt, image_url, save_root)
        else:
            raise ValueError(f"不支持的服务类型: {service_type}")
    
    def _generate_t2v(self, prompt: str, save_root: str) -> torch.Tensor:
        """T2V生成"""
        cfg = WAN_CONFIGS["t2v-A14B"]
        logging.info(f"[RANK {self.rank}] T2V生成: {prompt}")
        
        return self.t2v_pipe.generate(
            prompt,
            size=SIZE_CONFIGS["1280*720"],
            frame_num=cfg.frame_num,
            shift=cfg.sample_shift,
            sample_solver="euler",
            sampling_steps=self.args.sample_steps,
            guide_scale=cfg.sample_guide_scale,
            seed=self.args.base_seed,
        )
    
    def _generate_i2v(self, prompt: str, img_url: str, save_root: str) -> Tuple[torch.Tensor, str]:
        """I2V生成"""
        cfg = WAN_CONFIGS["i2v-A14B"]
        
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
        return video, image_path


# ====================== 生成任务执行器 ======================
class GenerationExecutor:
    """在独立线程中执行生成任务"""
    
    def __init__(self, generator: VideoGenerator, task_manager: TaskManager,
                 args: argparse.Namespace, world_size: int):
        self.generator = generator
        self.task_manager = task_manager
        self.args = args
        self.world_size = world_size
    
    def execute_in_thread(self, task_id: str, service_type: str,
                          prompt: str, image_url: Optional[str]) -> Dict[str, Any]:
        """在线程中执行生成（同步函数）"""
        save_root = os.path.join(self.args.save_dir, task_id)
        os.makedirs(save_root, exist_ok=True)
        
        try:
            # 生成视频（这里会阻塞）
            video, image_path = self.generator.generate(
                service_type, prompt, save_root, image_url
            )
            
            # 同步
            torch.cuda.synchronize()
            if dist.is_initialized():
                dist.barrier()
            
            # 主进程保存
            video_path = None
            if self.generator.rank == 0:
                cfg = WAN_CONFIGS[f"{service_type}-A14B"]
                video_path = save_video_file(video, save_root, cfg.sample_fps)
                
                # 保存元数据
                meta = {
                    "task_id": task_id,
                    "prompt": prompt,
                    "image_path": image_path,
                    "video_path": video_path,
                    "service_type": service_type
                }
                with open(os.path.join(save_root, "meta.json"), "w", encoding="utf-8") as f:
                    json.dump(meta, f, ensure_ascii=False, indent=2)
            
            del video
            torch.cuda.empty_cache()
            
            return {
                "status": "ok",
                "rank": self.generator.rank,
                "video_path": video_path
            }
        
        except Exception as e:
            error_msg = str(e)
            logging.error(f"[RANK {self.generator.rank}] 生成失败: {error_msg}", exc_info=True)
            return {
                "status": "error",
                "rank": self.generator.rank,
                "error": error_msg
            }


# ====================== FastAPI应用 ======================
def create_app(t2v_pipe, i2v_pipe, args: argparse.Namespace,
               rank: int, world_size: int) -> FastAPI:
    """创建应用"""
    app = FastAPI()
    
    generator = VideoGenerator(t2v_pipe, i2v_pipe, args, rank)
    task_manager = TaskManager(args.save_dir)
    executor = GenerationExecutor(generator, task_manager, args, world_size)
    
    # 创建线程池（每个进程独立）
    thread_pool = ThreadPoolExecutor(max_workers=args.max_workers)
    
    @app.post("/internal_generate")
    async def internal_generate(req: Request):
        """内部生成接口（在独立线程中执行）"""
        data = await req.json()
        task_id = data["task_id"]
        service_type = data["service_type"]
        prompt = data["prompt"]
        image_url = data.get("image_url")
        
        if rank == 0:
            await task_manager.update_status(
                task_id, "running",
                started_at=datetime.now().isoformat()
            )
        
        # 在线程池中执行（避免阻塞事件循环）
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(
            thread_pool,
            executor.execute_in_thread,
            task_id, service_type, prompt, image_url
        )
        
        if result["status"] == "error" and rank == 0:
            await task_manager.update_status(
                task_id, "failed",
                error_message=result["error"],
                error_time=datetime.now().isoformat()
            )
        
        return result
    
    # 主进程接口
    if rank == 0:
        @app.post("/generate", response_model=TaskResponse)
        async def generate(request: GenerateRequest):
            """生成视频"""
            # 验证参数
            if request.service_type not in ["t2v", "i2v"]:
                raise HTTPException(status_code=400, detail="service_type必须为't2v'或'i2v'")
            
            if request.service_type == "i2v" and not request.image_url:
                raise HTTPException(status_code=400, detail="i2v必须提供image_url")
            
            # 创建任务
            timestamp = time.strftime("%Y%m%d-%H%M%S")
            task_id = f"{request.service_type}_{timestamp}_{uuid.uuid4().hex[:8]}"
            
            await task_manager.create_task(
                task_id, request.service_type, request.prompt, request.image_url
            )
            
            logging.info(f"创建任务: {task_id}, 类型: {request.service_type}")
            
            # 异步执行（真正的异步）
            asyncio.create_task(execute_generation(
                task_id, request.service_type, request.prompt, request.image_url,
                world_size, args, task_manager
            ))
            
            return TaskResponse(task_id=task_id, status="pending", message="任务处理中")
        
        @app.get("/query/{task_id}", response_model=TaskResponse)
        async def query(task_id: str):
            """查询任务"""
            task_info = await task_manager.get_status(task_id)
            
            if not task_info:
                raise HTTPException(status_code=404, detail=f"任务不存在: {task_id}")
            
            response = TaskResponse(task_id=task_id, status=task_info["status"])
            
            if task_info["status"] == "success":
                response.video_path = task_info.get("video_path")
                response.generation_time = task_info.get("generation_time")
                response.message = "生成成功"
            elif task_info["status"] == "failed":
                response.error_message = task_info.get("error_message")
            elif task_info["status"] == "running":
                response.message = "正在生成中..."
            elif task_info["status"] == "pending":
                response.message = "等待处理中..."
            
            return response
        
        @app.get("/health")
        async def health():
            """健康检查"""
            return {"status": "healthy", "rank": rank, "world_size": world_size}
    
    return app


async def execute_generation(task_id: str, service_type: str, prompt: str,
                             image_url: Optional[str], world_size: int,
                             args: argparse.Namespace, task_manager: TaskManager):
    """执行生成任务（协调所有进程）"""
    start_time = time.perf_counter()
    
    try:
        # 向所有进程发送请求
        async def post_to_rank(r: int):
            url = f"http://{args.api_host}:{args.api_port + r}/internal_generate"
            payload = {
                "task_id": task_id,
                "service_type": service_type,
                "prompt": prompt,
                "image_url": image_url
            }
            # 使用 asyncio.to_thread 避免阻塞
            return await asyncio.to_thread(
                lambda: requests.post(url, json=payload, timeout=600).json()
            )
        
        results = await asyncio.gather(*[post_to_rank(r) for r in range(world_size)])
        
        # 检查错误
        errors = [r for r in results if r.get("status") == "error"]
        if errors:
            error_msg = errors[0].get("error", "未知错误")
            await task_manager.update_status(
                task_id, "failed",
                error_message=error_msg,
                error_time=datetime.now().isoformat()
            )
            logging.error(f"任务 {task_id} 失败: {error_msg}")
            return
        
        # 获取视频路径
        video_path = next((r.get("video_path") for r in results if r.get("rank") == 0), "")
        generation_time = time.perf_counter() - start_time
        
        # 标记成功
        await task_manager.update_status(
            task_id, "success",
            video_path=video_path,
            generation_time=generation_time,
            completed_at=datetime.now().isoformat()
        )
        logging.info(f"任务 {task_id} 完成，耗时: {generation_time:.2f}秒")
    
    except Exception as e:
        error_msg = str(e)
        await task_manager.update_status(
            task_id, "failed",
            error_message=error_msg,
            error_time=datetime.now().isoformat()
        )
        logging.error(f"任务 {task_id} 异常: {error_msg}", exc_info=True)


# ====================== 主程序 ======================
def main():
    """主程序"""
    args = parse_args()
    rank, world_size, local_rank = get_dist_env()
    
    init_logging(rank)
    
    # 初始化分布式
    if world_size > 1:
        dist.init_process_group(
            backend="nccl",
            init_method="env://",
            rank=rank,
            world_size=world_size,
            device_id=local_rank
        )
        torch.cuda.set_device(local_rank)
    
    # 构建Pipeline和应用
    t2v_pipe, i2v_pipe = build_pipelines(args, rank, local_rank)
    app = create_app(t2v_pipe, i2v_pipe, args, rank, world_size)
    
    # 启动服务
    port = args.api_port + rank
    logging.info(f"[RANK {rank}] 启动服务: {args.api_host}:{port}")
    uvicorn.run(app, host=args.api_host, port=port, log_level="error", access_log=False)


if __name__ == "__main__":
    main()
