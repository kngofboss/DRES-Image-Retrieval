
from pydantic import BaseModel, Field

class SearchRequest(BaseModel):

    query: str = Field(
        min_length=1,
        max_length=500,
        description="Text query for image retrieval"
    )

    top_k: int = Field(
        default=10,
        ge=1,
        le=100
    )


class SearchResult(BaseModel):

    id: int
    filename: str
    image_url: str
    similarity: float


class SearchResponse(BaseModel):

    query: str
    total_results: int
    results: list[SearchResult]
