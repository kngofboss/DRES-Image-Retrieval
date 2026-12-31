
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
import traceback

from services.retrieval import retrieval_engine
from database.metadata import get_all_frames, connect


router = APIRouter(
    prefix="/api",
    tags=["DRES Retrieval"]
)


from typing import Optional

class SearchRequest(BaseModel):

    query: str = Field(
        min_length=1,
        max_length=2000
    )

    top_k: int = Field(default=10, ge=1, le=100)

    candidate_k: int = Field(
        default=100,
        ge=10,
        le=1000
    )

    capture_hour: Optional[int] = Field(
        default=None,
        ge=0,
        le=23
    )

    use_reranker: bool = False
    mode: str = Field(
        default="image",
        pattern="^(image|hybrid)$"
    )


@router.get("/health")
def health():

    return {
        "status": "ok",
        "service": "DRES Retrieval V2"
    }


@router.get("/metadata/stats")
def metadata_stats():

    frames = get_all_frames()

    captioned = sum(
        1 for x in frames
        if x.get("caption")
    )

    return {
        "total_frames": len(frames),
        "captioned_frames": captioned,
        "batches": len(
            set(x["batch_id"] for x in frames)
        )
    }


@router.post("/search")
def search(request: SearchRequest):

    try:

        return retrieval_engine.search(
            query=request.query,
            top_k=request.top_k,
            candidate_k=request.candidate_k,
            use_reranker=request.use_reranker,
            capture_hour=request.capture_hour,
            mode=request.mode
        )

    except RuntimeError as error:

        raise HTTPException(
            status_code=503,
            detail=str(error)
        )

    except Exception as error:
        traceback.print_exc()
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


@router.get("/temporal/status")
def temporal_status():

    with connect() as conn:

        total = conn.execute("""
            SELECT COUNT(*)
            FROM frames
        """).fetchone()[0]

        mapped = conn.execute("""
            SELECT COUNT(*)
            FROM frames
            WHERE video_id IS NOT NULL
            AND timestamp_seconds IS NOT NULL
        """).fetchone()[0]

    return {
        "total_frames": total,
        "mapped_frames": mapped,
        "temporal_search_available": mapped > 0,
        "message": (
            "Verified video timestamps available"
            if mapped > 0
            else
            "Missing video_id and timestamp_seconds mapping"
        )
    }

