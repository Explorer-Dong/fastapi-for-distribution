import json
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, status
from redis.asyncio import Redis

from redis_vars import SEM_KEY, SEM_VALUE, TASK_KEY
from utils.schema import T2VRequest


@asynccontextmanager
async def lifespan(app: FastAPI):
    # initialize
    await rds_server.set(SEM_KEY, SEM_VALUE)

    yield

    # destroy
    pass


app = FastAPI(lifespan=lifespan)
rds_server = Redis(host="127.0.0.1", port=6379, db=0, decode_responses=True)


@app.get("/health", status_code=status.HTTP_200_OK)
def health():
    return {"status": "healthy"}


@app.post("/generate/t2v", status_code=status.HTTP_202_ACCEPTED)
async def generate(req: T2VRequest):
    # 503 if busy
    if int(await rds_server.get(SEM_KEY)) <= 0:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Don't have enough inference resources, please try again later.",
        )

    # async inference
    await rds_server.incrby(SEM_KEY, -1)
    task_id = uuid.uuid4().hex[:8]
    task = {"task_id": task_id, "payload": req.model_dump()}
    await rds_server.rpush(TASK_KEY, json.dumps(task).encode("utf-8"))

    # return task infomation immediately
    return {"task_id": task_id}
