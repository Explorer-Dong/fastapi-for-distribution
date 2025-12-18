import json
from asyncio import BoundedSemaphore

from fastapi import FastAPI, HTTPException, status
from redis.asyncio import Redis

app = FastAPI()
rds_server = Redis(host="127.0.0.1", port=6379, db=0, decode_responses=False)
sem = BoundedSemaphore(value=1)


@app.get("/health", status_code=status.HTTP_200_OK)
def health():
    return {"status": "healthy"}


@app.post("/generate", status_code=status.HTTP_202_ACCEPTED)
async def generate():
    if sem.locked():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Don't have enough inference resources, please try again later.",
        )
    try:
        await sem.acquire()
        # create task
        task_id = 1234
        task = {"task_id": 1234, "payload": {"prompt": "A cute dog is running."}}
        await rds_server.rpush("task", json.dumps(task).encode("utf-8"))
    finally:
        sem.release()

    # return task infomation immediately (if created)
    return {"task_id": task_id}
