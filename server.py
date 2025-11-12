import argparse
import asyncio
import io
import json
import logging
import os
import time
import uuid
import warnings
from datetime import datetime
from enum import Enum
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
class TaskStatus(str, Enum):
    """任务状态枚举"""
    PENDING = "pending"  # 待处理
    RUNNING = "running"  # 运行中
    SUCCESS = "success"  # 成功
    FAILED = "failed"  # 失败


class GenerateRequest(BaseModel):
    """生成请求模型"""
    service_type: str = Field(..., description="服务类型: t2v 或 i2v")
    prompt: str = Field(..., description="生成提示词")
    image_url: Optional[str] = Field(None, description="图片URL (I2V必需)")
    
    class Config:
        extra = "allow"  # 允许额外字段，但不处理


class GenerateResponse(BaseModel):
    """生成响应模型"""
    task_id: str = Field(..., description="任务ID")
    status: str = Field(..., description="任务状态")
    message: Optional[str] = Field(None, description="附加消息")


class QueryResponse(BaseModel):
    """查询响应模型 - 基础"""
    status: str = Field(..., description="任务状态")
    task_id: str = Field(..., description="任务ID")


class QuerySuccessResponse(QueryResponse):
    """查询响应模型 - 成功"""
    video_path: str = Field(..., description="视频文件路径")
    generation_time: float = Field(..., description="生成耗时(秒)")
    prompt: str = Field(..., description="生成提示词")
    service_type: str = Field(..., description="服务类型")


class QueryFailedResponse(QueryResponse):
    """查询响应模型 - 失败"""
    error_message: str = Field(..., description="错误信息")
    error_time: str = Field(..., description="错误发生时间")


# ====================== 任务管理器 ======================
class TaskManager:
    """任务状态管理器"""
    
    def __init__(self, save_dir: str):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
    
    def _get_task_dir(self, task_id: str) -> Path:
        """获取任务目录"""
        return self.save_dir / task_id
    
    def _get_status_file(self, task_id: str) -> Path:
        """获取状态文件路径"""
        return self._get_task_dir(task_id) / "status.json"
    
    def create_task(self, task_id: str, service_type: str, prompt: str,
                    image_url: Optional[str] = None) -> None:
        """创建新任务"""
        task_dir = self._get_task_dir(task_id)
        task_dir.mkdir(parents=True, exist_ok=True)
        
        # 保存任务信息
        task_info = {
            "task_id": task_id,
            "service_type": service_type,
            "prompt": prompt,
            "image_url": image_url,
            "status": TaskStatus.PENDING,
            "created_at": datetime.now().isoformat(),
        }
        
        # 保存状态文件
        with open(self._get_status_file(task_id), "w", encoding="utf-8") as f:
            json.dump(task_info, f, ensure_ascii=False, indent=2)
        
        # 保存提示词
        (task_dir / "prompt.txt").write_text(prompt, encoding="utf-8")
        if image_url:
            (task_dir / "image_url.txt").write_text(image_url, encoding="utf-8")
    
    def update_status(self, task_id: str, status: TaskStatus, **kwargs) -> None:
        """更新任务状态"""
        status_file = self._get_status_file(task_id)
        
        if not status_file.exists():
            logging.warning(f"任务 {task_id} 的状态文件不存在")
            return
        
        with open(status_file, "r", encoding="utf-8") as f:
            task_info = json.load(f)
        
        task_info["status"] = status
        task_info["updated_at"] = datetime.now().isoformat()
        task_info.update(kwargs)
        
        with open(status_file, "w", encoding="utf-8") as f:
            json.dump(task_info, f, ensure_ascii=False, indent=2)
    
    def get_task_status(self, task_id: str) -> Optional[Dict[str, Any]]:
        """获取任务状态"""
        status_file = self._get_status_file(task_id)
        
        if not status_file.exists():
            return None
        
        with open(status_file, "r", encoding="utf-8") as f:
            return json.load(f)
    
    def mark_running(self, task_id: str) -> None:
        """标记任务为运行中"""
        self.update_status(task_id, TaskStatus.RUNNING, started_at=datetime.now().isoformat())
    
    def mark_success(self, task_id: str, video_path: str, generation_time: float) -> None:
        """标记任务为成功"""
        self.update_status(
            task_id,
            TaskStatus.SUCCESS,
            video_path=video_path,
            generation_time=generation_time,
            completed_at=datetime.now().isoformat()
        )
    
    def mark_failed(self, task_id: str, error_message: str) -> None:
        """标记任务为失败"""
        self.update_status(
            task_id,
            TaskStatus.FAILED,
            error_message=error_message,
            error_time=datetime.now().isoformat()
        )


# ====================== 配置与参数 ======================
class ServiceConfig:
    """服务配置类"""
    
    def __init__(self, args: argparse.Namespace):
        self.t2v_ckpt_dir = args.t2v_ckpt_dir
        self.t2v_lora_dir = args.t2v_lora_dir
        self.i2v_ckpt_dir = args.i2v_ckpt_dir
        self.i2v_lora_dir = args.i2v_lora_dir
        self.save_dir = args.save_dir
        self.ulysses_size = args.ulysses_size
        self.t5_fsdp = args.t5_fsdp
        self.dit_fsdp = args.dit_fsdp
        self.t5_cpu = args.t5_cpu
        self.sample_steps = args.sample_steps
        self.convert_model_dtype = args.convert_model_dtype
        self.base_seed = args.base_seed
        self.base_port = args.base_port


def parse_args() -> argparse.Namespace:
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="WAN视频生成分布式服务")
    parser.add_argument("--t2v_ckpt_dir", type=str, default="./Wan2.2-T2V-A14B",
                        help="T2V模型检查点目录")
    parser.add_argument("--t2v_lora_dir", type=str,
                        default="./Wan2.2-Lightning/Wan2.2-T2V-A14B-4steps-lora-rank64-Seko-V2.0",
                        help="T2V LoRA目录")
    parser.add_argument("--i2v_ckpt_dir", type=str, default="./Wan2.2-I2V-A14B",
                        help="I2V模型检查点目录")
    parser.add_argument("--i2v_lora_dir", type=str,
                        default="./Wan2.2-Lightning/Wan2.2-I2V-A14B-4steps-lora-rank64-Seko-V1",
                        help="I2V LoRA目录")
    parser.add_argument("--save_dir", type=str, default="test", help="输出保存目录")
    parser.add_argument("--ulysses_size", type=int, default=8, help="Ulysses并行大小")
    parser.add_argument("--t5_fsdp", action="store_true", default=True, help="启用T5 FSDP")
    parser.add_argument("--dit_fsdp", action="store_true", default=True, help="启用DiT FSDP")
    parser.add_argument("--t5_cpu", action="store_true", default=False, help="T5模型使用CPU")
    parser.add_argument("--sample_steps", type=int, default=4, help="采样步数")
    parser.add_argument("--convert_model_dtype", action="store_true", help="转换模型数据类型")
    parser.add_argument("--base_seed", type=int, default=42, help="随机种子基数")
    parser.add_argument("--base_port", type=int, default=8000, help="服务基础端口")
    
    return parser.parse_args()


def init_logging(rank: int) -> None:
    """初始化日志配置"""
    level = logging.INFO if rank == 0 else logging.ERROR
    logging.basicConfig(
        level=level,
        format=f"[RANK {rank}] %(asctime)s %(levelname)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )


# ====================== 工具函数 ======================
def save_video_to_file(video: torch.Tensor, save_dir: str, fps: int) -> str:
    """保存视频到文件"""
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    
    video_path = save_path / "video.mp4"
    logging.info(f"保存生成视频至 {video_path}")
    
    save_video(
        tensor=video[None],
        save_file=str(video_path),
        fps=fps,
        nrow=1,
        normalize=True,
        value_range=(-1, 1)
    )
    return str(video_path)


def download_image(url: str, save_path: str) -> Image.Image:
    """从URL下载图片"""
    try:
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        img = Image.open(io.BytesIO(response.content)).convert("RGB")
        img.save(save_path)
        return img
    except requests.RequestException as e:
        logging.error(f"下载图片失败: {url}, 错误: {e}")
        raise HTTPException(status_code=400, detail=f"图片下载失败: {str(e)}")


def get_distributed_env() -> Tuple[int, int, int]:
    """获取分布式环境变量"""
    rank = int(os.getenv("RANK", 0))
    world_size = int(os.getenv("WORLD_SIZE", 1))
    local_rank = int(os.getenv("LOCAL_RANK", 0))
    return rank, world_size, local_rank


# ====================== Pipeline构建 ======================
def build_pipelines(config: ServiceConfig, rank: int, local_rank: int) -> Tuple:
    """构建T2V和I2V的Pipeline"""
    device_id = local_rank
    torch.cuda.set_device(device_id)
    
    common_kwargs = {
        "device_id": device_id,
        "rank": rank,
        "t5_fsdp": config.t5_fsdp,
        "dit_fsdp": config.dit_fsdp,
        "use_sp": config.ulysses_size > 1,
        "t5_cpu": config.t5_cpu,
        "convert_model_dtype": config.convert_model_dtype,
    }
    
    logging.info("初始化 WanT2V Pipeline...")
    t2v_pipe = wan.WanT2V(
        config=WAN_CONFIGS["t2v-A14B"],
        checkpoint_dir=config.t2v_ckpt_dir,
        lora_dir=config.t2v_lora_dir,
        **common_kwargs
    )
    
    logging.info("初始化 WanI2V Pipeline...")
    i2v_pipe = wan.WanI2V(
        config=WAN_CONFIGS["i2v-A14B"],
        checkpoint_dir=config.i2v_ckpt_dir,
        lora_dir=config.i2v_lora_dir,
        **common_kwargs
    )
    
    return t2v_pipe, i2v_pipe


# ====================== 视频生成逻辑 ======================
class VideoGenerator:
    """视频生成器类"""
    
    def __init__(self, t2v_pipe, i2v_pipe, config: ServiceConfig, rank: int):
        self.t2v_pipe = t2v_pipe
        self.i2v_pipe = i2v_pipe
        self.config = config
        self.rank = rank
    
    def generate_t2v(self, prompt: str, save_root: str) -> torch.Tensor:
        """生成文本到视频"""
        cfg = WAN_CONFIGS["t2v-A14B"]
        torch.manual_seed(self.config.base_seed)
        
        logging.info(f"[RANK {self.rank}] 生成 T2V, 提示词: {prompt}")
        
        video = self.t2v_pipe.generate(
            prompt,
            size=SIZE_CONFIGS["1280*720"],
            frame_num=cfg.frame_num,
            shift=cfg.sample_shift,
            sample_solver="euler",
            sampling_steps=self.config.sample_steps,
            guide_scale=cfg.sample_guide_scale,
            seed=self.config.base_seed,
        )
        return video
    
    def generate_i2v(self, prompt: str, img_url: str, save_root: str) -> Tuple[torch.Tensor, str]:
        """生成图片到视频"""
        cfg = WAN_CONFIGS["i2v-A14B"]
        torch.manual_seed(self.config.base_seed)
        
        # 下载输入图片
        image_path = os.path.join(save_root, "input_image.jpg")
        img = download_image(img_url, image_path)
        
        logging.info(f"[RANK {self.rank}] 生成 I2V, 图片: {img_url}")
        
        video = self.i2v_pipe.generate(
            prompt,
            img,
            max_area=MAX_AREA_CONFIGS["1280*720"],
            frame_num=cfg.frame_num,
            shift=cfg.sample_shift,
            sample_solver="euler",
            sampling_steps=self.config.sample_steps,
            guide_scale=cfg.sample_guide_scale,
            seed=self.config.base_seed,
        )
        return video, image_path


# ====================== FastAPI应用 ======================
def create_app(t2v_pipe, i2v_pipe, config: ServiceConfig, rank: int, world_size: int) -> FastAPI:
    """创建FastAPI应用"""
    app = FastAPI(
        title="WAN视频生成服务",
        description="分布式视频生成API服务",
        version="2.0.0"
    )
    
    generator = VideoGenerator(t2v_pipe, i2v_pipe, config, rank)
    task_manager = TaskManager(config.save_dir)
    
    @app.post("/internal_generate")
    async def internal_generate(req: Request):
        """内部生成接口（所有进程）"""
        data = await req.json()
        task_id = data["task_id"]
        service_type = data["service_type"]
        prompt = data["prompt"]
        
        save_root = os.path.join(config.save_dir, task_id)
        os.makedirs(save_root, exist_ok=True)
        
        try:
            # 标记任务开始运行
            if rank == 0:
                task_manager.mark_running(task_id)
            
            # 根据服务类型生成视频
            if service_type == "t2v":
                video = generator.generate_t2v(prompt, save_root)
                image_path = None
            elif service_type == "i2v":
                img_url = data.get("image_url")
                if not img_url:
                    raise ValueError("I2V需要提供image_url")
                video, image_path = generator.generate_i2v(prompt, img_url, save_root)
            else:
                raise ValueError(f"不支持的服务类型: {service_type}")
            
            # 同步所有进程
            torch.cuda.synchronize()
            if dist.is_initialized():
                dist.barrier()
            
            # 主进程保存视频并更新状态
            video_path = None
            if rank == 0:
                cfg = WAN_CONFIGS[f"{service_type}-A14B"]
                video_path = save_video_to_file(video, save_root, cfg.sample_fps)
                
                # 保存元数据
                meta = {
                    "task_id": task_id,
                    "prompt": prompt,
                    "image_path": image_path,
                    "video_path": video_path,
                    "service_type": service_type
                }
                meta_path = os.path.join(save_root, "meta.json")
                with open(meta_path, "w", encoding="utf-8") as f:
                    json.dump(meta, f, ensure_ascii=False, indent=2)
            
            del video
            torch.cuda.empty_cache()
            
            return {"status": "ok", "rank": rank, "video_path": video_path}
        
        except Exception as e:
            error_msg = str(e)
            logging.error(f"[RANK {rank}] 生成失败: {error_msg}", exc_info=True)
            
            # 主进程记录失败状态
            if rank == 0:
                task_manager.mark_failed(task_id, error_msg)
            
            return {"status": "error", "rank": rank, "error": error_msg}
    
    # 主进程的外部接口
    if rank == 0:
        @app.post("/generate", response_model=GenerateResponse)
        async def generate_entry(request: GenerateRequest):
            """
            生成视频接口

            - **service_type**: 服务类型，必须是 't2v' 或 'i2v'
            - **prompt**: 生成提示词
            - **image_url**: 图片URL（仅 i2v 需要）
            """
            try:
                # 验证参数
                if request.service_type not in ["t2v", "i2v"]:
                    raise HTTPException(
                        status_code=400,
                        detail="service_type必须为't2v'或'i2v'"
                    )
                
                if request.service_type == "i2v" and not request.image_url:
                    raise HTTPException(
                        status_code=400,
                        detail="i2v服务必须提供image_url参数"
                    )
                
                # 生成任务ID
                timestamp = time.strftime("%Y%m%d-%H%M%S", time.localtime())
                task_id = f"{request.service_type}_{timestamp}_{uuid.uuid4().hex[:8]}"
                
                # 创建任务
                task_manager.create_task(
                    task_id=task_id,
                    service_type=request.service_type,
                    prompt=request.prompt,
                    image_url=request.image_url
                )
                
                logging.info(f"创建任务: {task_id}, 类型: {request.service_type}")
                
                # 异步启动生成任务（不等待完成）
                asyncio.create_task(execute_generation(
                    task_id=task_id,
                    service_type=request.service_type,
                    prompt=request.prompt,
                    image_url=request.image_url,
                    world_size=world_size,
                    config=config,
                    task_manager=task_manager
                ))
                
                return GenerateResponse(
                    task_id=task_id,
                    status=TaskStatus.PENDING,
                    message="任务已创建，正在处理中"
                )
            
            except HTTPException:
                raise
            except Exception as e:
                logging.error(f"创建任务失败: {str(e)}", exc_info=True)
                raise HTTPException(status_code=500, detail=f"服务器错误: {str(e)}")
        
        @app.get("/query/{task_id}")
        async def query_task(task_id: str):
            """
            查询任务状态接口

            - **task_id**: 任务ID

            返回状态:
            - **pending/running**: 任务处理中
            - **success**: 任务成功，包含视频路径和生成时间
            - **failed**: 任务失败，包含错误信息
            """
            try:
                task_info = task_manager.get_task_status(task_id)
                
                if not task_info:
                    raise HTTPException(
                        status_code=404,
                        detail=f"任务不存在: {task_id}"
                    )
                
                status = task_info["status"]
                
                # 成功状态
                if status == TaskStatus.SUCCESS:
                    return QuerySuccessResponse(
                        status=status,
                        task_id=task_id,
                        video_path=task_info.get("video_path", ""),
                        generation_time=task_info.get("generation_time", 0.0),
                        prompt=task_info.get("prompt", ""),
                        service_type=task_info.get("service_type", "")
                    )
                
                # 失败状态
                elif status == TaskStatus.FAILED:
                    return QueryFailedResponse(
                        status=status,
                        task_id=task_id,
                        error_message=task_info.get("error_message", "未知错误"),
                        error_time=task_info.get("error_time", "")
                    )
                
                # 运行中或待处理状态
                else:
                    return QueryResponse(
                        status=status,
                        task_id=task_id
                    )
            
            except HTTPException:
                raise
            except Exception as e:
                logging.error(f"查询任务失败: {str(e)}", exc_info=True)
                raise HTTPException(status_code=500, detail=f"查询失败: {str(e)}")
        
        @app.get("/health")
        async def health_check():
            """健康检查接口"""
            return {"status": "healthy", "rank": rank, "world_size": world_size}
    
    return app


async def execute_generation(
        task_id: str,
        service_type: str,
        prompt: str,
        image_url: Optional[str],
        world_size: int,
        config: ServiceConfig,
        task_manager: TaskManager
):
    """执行生成任务（异步）"""
    start_time = time.perf_counter()
    
    try:
        # 向所有进程发送生成请求
        async def post_to_rank(r: int):
            url = f"http://127.0.0.1:{config.base_port + r}/internal_generate"
            payload = {
                "task_id": task_id,
                "service_type": service_type,
                "prompt": prompt,
                "image_url": image_url
            }
            
            def _post():
                return requests.post(url, json=payload, timeout=600).json()
            
            return await asyncio.to_thread(_post)
        
        # 并发请求所有进程
        results = await asyncio.gather(*[post_to_rank(r) for r in range(world_size)])
        
        # 检查是否有错误
        errors = [r for r in results if r.get("status") == "error"]
        if errors:
            error_msg = errors[0].get("error", "生成过程中出现未知错误")
            task_manager.mark_failed(task_id, error_msg)
            logging.error(f"任务 {task_id} 生成失败: {error_msg}")
            return
        
        # 获取视频路径（来自rank 0）
        video_path = None
        for r in results:
            if r.get("rank") == 0:
                video_path = r.get("video_path")
                break
        
        generation_time = time.perf_counter() - start_time
        
        # 标记任务成功
        task_manager.mark_success(task_id, video_path or "", generation_time)
        logging.info(f"任务 {task_id} 完成，耗时: {generation_time:.2f}秒")
    
    except Exception as e:
        error_msg = str(e)
        task_manager.mark_failed(task_id, error_msg)
        logging.error(f"任务 {task_id} 执行异常: {error_msg}", exc_info=True)


# ====================== 主程序入口 ======================
def main():
    """主程序"""
    # 解析参数
    args = parse_args()
    config = ServiceConfig(args)
    
    # 获取分布式环境
    rank, world_size, local_rank = get_distributed_env()
    
    # 初始化日志
    init_logging(rank)
    
    # 初始化分布式进程组
    if world_size > 1:
        dist.init_process_group(
            backend="nccl",
            init_method="env://",
            rank=rank,
            world_size=world_size,
            device_id=local_rank
        )
        torch.cuda.set_device(local_rank)
    
    # 构建Pipeline
    t2v_pipe, i2v_pipe = build_pipelines(config, rank, local_rank)
    
    # 创建FastAPI应用
    app = create_app(t2v_pipe, i2v_pipe, config, rank, world_size)
    
    # 启动服务
    port = config.base_port + rank
    logging.info(f"[RANK {rank}] 启动服务于 127.0.0.1:{port}")
    
    uvicorn.run(
        app,
        host="127.0.0.1",
        port=port,
        log_level="error",
        access_log=False
    )


if __name__ == "__main__":
    main()
