from pydantic import BaseModel

class HealthCheck(BaseModel):
    status: str
    project: str
    version: str
    environment: str
    database: str
