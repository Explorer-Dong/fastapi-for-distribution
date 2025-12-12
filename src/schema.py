"""
Schemas (Data Model)
"""

from enum import Enum
from pathlib import Path

from pydantic import BaseModel

from config import valid_t2v_size


class TaskStatus(str, Enum):
    """task status enumeration"""

    CREATED = "created"
    RUNNING = "running"
    SUCCESS = "success"
    FAILED = "failed"


class RequestData(BaseModel):
    """request data model"""

    service_type: str | None = None  # t2v or i2v
    prompt: str | None = None
    t2v_size: str | None = valid_t2v_size[0]  # resolution of t2v
    image_url: str | None = None


class ResponseData(BaseModel):
    """response data model"""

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

    download_time: float | None = None


class InternalRequestData(RequestData):
    """internal request data model"""

    task_id: str | None = None
    image_path: str | None = None
    task_save_dir: str | None = None


class InternalResponseData(ResponseData):
    """internal response data model"""

    rank: int | None = None
    local_video_path: str | None = None
