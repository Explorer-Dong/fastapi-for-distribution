from enum import StrEnum

from pydantic import BaseModel


class TaskType(StrEnum):
    T2V = "t2v"
    I2V = "i2v"


class TaskStatus(StrEnum):
    CREATED = "created"
    RUNNING = "running"
    FAILED = "failed"
    SUCCESS = "success"


class T2VRequest(BaseModel):
    prompt: str
    seed: int | None = 42
    resolution: str | None = None


class I2VRequest(BaseModel):
    image_url: str
    prompt: str


class Task(BaseModel):
    task_id: str
    task_type: TaskType
    payload: T2VRequest | I2VRequest


class Response(BaseModel):
    video_url: str
    status: TaskStatus
