import asyncio
import uvicorn
from contextlib import asynccontextmanager, suppress
from typing import List, Optional, Literal, Union
from pydantic import BaseModel, Field
from fastapi import FastAPI, HTTPException
from pathlib import Path
from .app_context import app_context
from .batch_manager import QUERY_QUEUE, Job, batch_processor

class SearchResultItem(BaseModel):
    id: str
    score: float
    text: Optional[str]
    image_path: Optional[str]

@asynccontextmanager
async def lifespan(app: FastAPI):
    app_context.parse_args()
    app_context.load()
    batch_task = asyncio.create_task(batch_processor())
    try:
        yield
    finally:
        print("Shutting down service.")
        batch_task.cancel()
        with suppress(asyncio.CancelledError):
            await batch_task
        await app_context.shutdown()

class QueryPartImagePath(BaseModel):
    type: Literal["image_path"] = "image_path"
    content: str = Field(description="Image path")

class QueryPartImageUrl(BaseModel):
    type: Literal["image_url"] = "image_url"
    content: str = Field(description="Image URL")

class QueryPartText(BaseModel):
    type: Literal["text"] = "text"
    content: str = Field(description="Text content")

class QueryPartEmbedding(BaseModel):
    type: Literal["embedding"] = "embedding"
    content: List[float] = Field(description="Pre-computed embedding vector")

class QueryPartImageBase64(BaseModel):
    type: Literal["image_base64"] = "image_base64"
    content: str = Field(description="Base64 encoded image string")

AnyQueryPart = Union[QueryPartImagePath, QueryPartImageUrl, QueryPartText, QueryPartEmbedding, QueryPartImageBase64]

class QueryRequest(BaseModel):
    query: List[AnyQueryPart] = Field(..., min_items=1)
    top_k: int = 5
    return_embedding: bool = Field(default=False, description="Whether to return query embedding")
    subset_photo_ids: Optional[List[str]] = Field(
        default=None,
        description="Optional list of original photo IDs to restrict search within"
    )

class GlobalUserSearchRequest(BaseModel):
    user_id: str = Field(..., description="Target user ID to search within")
    query: List[AnyQueryPart] = Field(..., min_items=1)
    top_k: int = 5
    return_embedding: bool = Field(default=False)
    subset_photo_ids: Optional[List[str]] = Field(default=None)

class SwitchUserRequest(BaseModel):
    user_id: str = Field(..., description="The user/tenant ID to switch context to")

class SwitchUserResponse(BaseModel):
    status: str
    message: str
    current_user: str

class QueryResponse(BaseModel):
    results: List[SearchResultItem]
    query_embedding: Optional[List[float]] = Field(default=None, description="Query embedding vector if requested")

class CorpusStatsResponse(BaseModel):
    user_id: str
    total_vectors: int
    metadata_items: int

app = FastAPI(title="Multimodal Retrieval Service", lifespan=lifespan)

# --- New Management API ---

@app.post("/switch_user", response_model=SwitchUserResponse, summary="Switch Active User Context", tags=["Management"])
async def switch_user(request: SwitchUserRequest):
    """
    Switches the active global search context to the specified user.
    The system will attempt to load the index based on the startup path template.
    """
    try:
        app_context.switch_user(request.user_id)
        return SwitchUserResponse(
            status="success",
            message=f"Context successfully switched to user: {request.user_id}",
            current_user=request.user_id
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=f"User index not found: {str(e)}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal error switching user: {str(e)}")

# --- Existing Search API (Signature Unchanged) ---

@app.post("/search", response_model=QueryResponse, summary="Perform a search", tags=["Retrieval"])
async def search(request: QueryRequest):
    if not app_context.active_user_id:
        raise HTTPException(status_code=503, detail="No active user context. Please call /switch_user first.")

    is_embedding_input = False
    if len(request.query) == 1 and request.query[0].type == "embedding":
        is_embedding_input = True
    elif any(part.type == "embedding" for part in request.query):
        raise HTTPException(
            status_code=400,
            detail="Embedding input cannot be mixed with other query types"
        )

    # Only check file existence for image_path type, skip image_base64
    for part in request.query:
        if part.type == "image_path":
            if not Path(part.content).is_file():
                 raise HTTPException(status_code=404, detail=f"Image file not found: '{part.content}'")

    event = asyncio.Event()
    query_parts = [part.dict() for part in request.query]
    
    # SNAPSHOT: Capture the current active user ID for this specific job
    current_job_user_id = app_context.active_user_id

    job = Job(
        query_parts=query_parts,
        top_k=request.top_k,
        return_embedding=request.return_embedding,
        event=event,
        is_embedding_input=is_embedding_input,
        subset_photo_ids=[str(pid) for pid in request.subset_photo_ids] if request.subset_photo_ids else None,
        user_id=current_job_user_id  # Pass snapshot to batch manager
    )

    await QUERY_QUEUE.put(job)
    await event.wait()

    if isinstance(job.result, Exception):
        raise HTTPException(status_code=500, detail=f"Internal error: {job.result}")

    return QueryResponse(results=job.result, query_embedding=job.query_embedding)

@app.post("/global_user_search", response_model=QueryResponse, summary="Search any specific user (Auto-load)", tags=["Retrieval"])
async def global_user_search(request: GlobalUserSearchRequest):
    """
    Search within a specific user's index designated by 'user_id'.
    The system will automatically load the user's index if it's not currently in memory.
    LRU Cache strategy applies.
    """
    # 1. Validation logic (reuse existing logic)
    is_embedding_input = False
    if len(request.query) == 1 and request.query[0].type == "embedding":
        is_embedding_input = True
    elif any(part.type == "embedding" for part in request.query):
        raise HTTPException(status_code=400, detail="Mixed embedding input not allowed")

    # Only check file existence for image_path type, skip image_base64
    for part in request.query:
        if part.type == "image_path" and not Path(part.content).is_file():
             raise HTTPException(status_code=404, detail=f"Image file not found: '{part.content}'")

    # 2. Create task
    event = asyncio.Event()
    query_parts = [part.dict() for part in request.query]
    
    job = Job(
        query_parts=query_parts,
        top_k=request.top_k,
        return_embedding=request.return_embedding,
        event=event,
        is_embedding_input=is_embedding_input,
        subset_photo_ids=[str(pid) for pid in request.subset_photo_ids] if request.subset_photo_ids else None,
        # [Key] Directly pass user_id from request to Job, BatchManager will automatically handle loading
        user_id=request.user_id 
    )

    # 3. Submit and wait
    await QUERY_QUEUE.put(job)
    await event.wait()

    # 4. Handle result
    if isinstance(job.result, Exception):
        err_msg = str(job.result)
        # Friendly error message
        if "No such file" in err_msg or "not found" in err_msg:
             raise HTTPException(status_code=404, detail=f"User data not found for: {request.user_id}")
        raise HTTPException(status_code=500, detail=f"Internal error: {err_msg}")

    return QueryResponse(results=job.result, query_embedding=job.query_embedding)

@app.get("/corpus_stats", response_model=CorpusStatsResponse, summary="Get current user stats", tags=["Retrieval"])
async def corpus_stats():
    if not app_context.active_user_id:
        raise HTTPException(status_code=503, detail="No active user context")
        
    try:
        resources = app_context.index_manager.get_user_resources(app_context.active_user_id)
        return CorpusStatsResponse(
            user_id=app_context.active_user_id,
            total_vectors=resources.faiss_index.ntotal if resources.faiss_index else 0,
            metadata_items=len(resources.metadata)
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    app_context.parse_args()
    print("--- Starting Uvicorn Server ---")
    uvicorn.run(app, host=app_context.host, port=app_context.port)