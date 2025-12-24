import logging
import random
import uuid
from contextlib import asynccontextmanager
from datetime import datetime

from fastapi import FastAPI, HTTPException, status
from redis.asyncio import Redis

from redis_vars import SEM_KEY, SEM_VALUE, TASK_KEY
from utils.schema import T2VRequest, Task, TaskType


@asynccontextmanager
async def lifespan(app: FastAPI):
    # initialize
    await rds_server.set(SEM_KEY, SEM_VALUE)
    logging.basicConfig(
        level=logging.DEBUG,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    yield

    # destroy
    pass


app = FastAPI(lifespan=lifespan)
rds_server = Redis(host="127.0.0.1", port=6379, db=0, decode_responses=False)


@app.get("/health", status_code=status.HTTP_200_OK)
def health() -> dict[str, str]:
    return {"status": "healthy"}


@app.post("/generate/t2v", status_code=status.HTTP_202_ACCEPTED)
async def generate(req: T2VRequest) -> dict[str, str]:
    # 503 if busy
    if int(await rds_server.get(SEM_KEY)) <= 0:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Don't have enough inference resources, please try again later.",
        )

    req.seed = random.randint(1, 1000)

    # async inference
    await rds_server.incrby(SEM_KEY, -1)
    task_id: str = f"{datetime.now().strftime('%Y%m%d%H%M%S%f')}_{uuid.uuid4().hex[:8]}"
    task: Task = Task(task_id=task_id, task_type=TaskType.T2V, payload=req)
    await rds_server.rpush(TASK_KEY, task.model_dump_json().encode("utf-8"))

    # return task infomation immediately
    return {"task_id": task_id}
