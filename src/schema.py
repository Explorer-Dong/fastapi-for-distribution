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
    """request data"""

    service_type: str  # 服务类型：t2v / i2v
    prompt: str  # 文本提示词
    t2v_size: str | None = valid_t2v_size[0]  # 文生视频的分辨率
    image_url: str | None = None  # 图片 URL


class ResponseData(BaseModel):
    """response data"""

    task_id: str | None = None
    status: TaskStatus | None = None
    error_msg: str | None = None
    generation_time: float | None = None
    upload_time: float | None = None
    video_url: str | None = None
    created_at: str | None = None
    started_at: str | None = None
    failed_at: str | None = None
    finished_at: str | None = None


class MetaData(RequestData, ResponseData):
    """all fields, for local persistence"""


class InternalRequestData(RequestData):
    """内部请求体"""

    task_id: str | None = None  # 任务 ID


class InternalResponseData(ResponseData):
    """内部响应体"""

    rank: int | None = None  # 进程编号
    local_video_path: str | None = None  # 本地视频持久化路径
