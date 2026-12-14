from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str

class QueryRequest(BaseModel):
    question: str = Field(min_length=1)

class QueryResponse(BaseModel):
    answer: str

class IngestRequest(BaseModel):
    text: str = Field(min_length=1)


class IngestResponse(BaseModel):
    status: str
    chunks_added: int     