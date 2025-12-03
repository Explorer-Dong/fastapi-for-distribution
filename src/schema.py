"""
Schemas (Data Model)
"""

from enum import Enum

from pydantic import BaseModel

from config import valid_t2v_size


class TaskStatus(str, Enum):
    """task status"""

    CREATED = "created"
    RUNNING = "running"
    SUCCESS = "success"
    FAILED = "failed"


class RequestData(BaseModel):
    """请求体"""

    service_type: str  # 服务类型：t2v / i2v
    prompt: str  # 文本提示词
    t2v_size: str | None = valid_t2v_size[0]  # 文生视频的分辨率
    image_url: str | None = None  # 图片 URL


class ResponseData(BaseModel):
    """response data"""

    task_id: str | None = None  # 任务 ID
    status: TaskStatus | None = None  # task status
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
    """全体字段，用于本地持久化"""


class InternalRequestData(RequestData):
    """内部请求体"""

    task_id: str | None = None  # 任务 ID


class InternalResponseData(ResponseData):
    """内部响应体"""

    rank: int | None = None  # 进程编号
    local_video_path: str | None = None  # 本地视频持久化路径
