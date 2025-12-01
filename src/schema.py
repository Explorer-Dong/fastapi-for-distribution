"""
Schemas (Data Model)
"""

from pydantic import BaseModel


class RequestData(BaseModel):
    """请求体"""

    service_type: str  # 服务类型：t2v / i2v
    prompt: str  # 文本提示词
    t2v_size: str | None = None  # 文生视频的分辨率
    image_url: str | None = None  # 图片 URL


class ResponseData(BaseModel):
    """响应体"""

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
    """全体字段，用于本地持久化"""


class InternalRequestData(RequestData):
    """内部请求体"""

    task_id: str | None = None  # 任务 ID


class InternalResponseData(ResponseData):
    """内部响应体"""

    rank: int | None = None  # 进程编号
    local_video_path: str | None = None  # 本地视频持久化路径
