from pydantic import BaseModel

class T2VRequest(BaseModel):
    prompt: str
    resolution: str | None = None
