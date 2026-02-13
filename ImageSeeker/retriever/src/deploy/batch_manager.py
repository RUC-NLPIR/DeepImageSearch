import asyncio
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import faiss

from .app_context import app_context, UserResources
from .query_encoder import normalize_vectors


@dataclass
class Job:
    query_parts: List[Dict[str, Any]]
    top_k: int
    event: asyncio.Event
    user_id: str
    return_embedding: bool = False
    result: Optional[Any] = None
    query_embedding: Optional[List[float]] = None
    is_embedding_input: bool = False
    subset_photo_ids: Optional[List[str]] = None


QUERY_QUEUE: asyncio.Queue[Job] = asyncio.Queue()


async def batch_processor() -> None:
    # Select processor based on mode
    if app_context.use_external_encoder:
        await external_api_processor()
    else:
        await local_gpu_processor()


# ============================================================
# Mode 1: External API (Refactored for Stability)
# ============================================================

async def external_api_processor() -> None:
    print("Background processor started in External API mode (AsyncIO Optimized)...")
    
    # Use independent Executor to handle FAISS search, avoid blocking main thread
    search_executor = ThreadPoolExecutor(max_workers=app_context.search_thread_pool_size)
    # Limit concurrent tasks to prevent memory explosion
    semaphore = asyncio.Semaphore(app_context.max_concurrent_requests)

    async def handle_job(job: Job):
        async with semaphore:
            try:
                # 1. Encoding phase (IO bound) - run directly in main Event Loop, don't use threads
                if job.is_embedding_input:
                    vector_raw = np.array([job.query_parts[0]["content"]], dtype=np.float32)
                    vector = normalize_vectors(vector_raw)
                else:
                    # Directly call async encoder, don't create new Loop
                    vectors = await app_context.query_encoder.encode([job])
                    vector = vectors

                # 2. Search phase (CPU bound) - put in thread pool, ensure memory is contiguous
                # Must force convert to C-contiguous array, otherwise FAISS will crash
                vector_c = np.ascontiguousarray(vector, dtype=np.float32)
                
                loop = asyncio.get_running_loop()
                await loop.run_in_executor(search_executor, _search_job_in_thread, job, vector_c)
                
            except Exception as exc:
                import traceback
                traceback.print_exc()
                job.result = exc
                job.event.set()

    try:
        while True:
            job = await QUERY_QUEUE.get()
            # Create a background Task for each job to achieve concurrency
            asyncio.create_task(handle_job(job))
    finally:
        search_executor.shutdown(wait=True)


# ============================================================
# Mode 2: Local GPU Batch
# ============================================================

async def local_gpu_processor() -> None:
    print("Background processor started in Local GPU Batch mode...")
    loop = asyncio.get_event_loop()
    search_executor = ThreadPoolExecutor(max_workers=app_context.search_thread_pool_size)
    encoding_buffer: List[Job] = []
    last_batch_time = time.time()
    
    try:
        while True:
            timeout = _calculate_timeout(encoding_buffer, last_batch_time)
            try:
                job = await asyncio.wait_for(QUERY_QUEUE.get(), timeout=timeout)
                
                if job.is_embedding_input:
                    vector = np.array([job.query_parts[0]["content"]], dtype=np.float32)
                    vector = normalize_vectors(vector)
                    # Force contiguous memory
                    vector = np.ascontiguousarray(vector, dtype=np.float32)
                    loop.run_in_executor(search_executor, _search_job_in_thread, job, vector)
                    continue
                
                encoding_buffer.append(job)
                
                if len(encoding_buffer) >= app_context.gpu_batch_size:
                    await _process_encoding_batch(loop, search_executor, encoding_buffer)
                    encoding_buffer.clear()
                    last_batch_time = time.time()
                    
            except asyncio.TimeoutError:
                if encoding_buffer:
                    await _process_encoding_batch(loop, search_executor, encoding_buffer)
                    encoding_buffer.clear()
                    last_batch_time = time.time()
                    
    finally:
        search_executor.shutdown(wait=True)


def _calculate_timeout(buffer: List[Job], last_batch_time: float) -> Optional[float]:
    if not buffer:
        return None
    elapsed = time.time() - last_batch_time
    remaining = app_context.gpu_batch_timeout - elapsed
    return max(remaining, 0.0)


async def _process_encoding_batch(
    loop: asyncio.AbstractEventLoop,
    executor: ThreadPoolExecutor,
    buffer: List[Job]
) -> None:
    if not buffer:
        return
    try:
        vectors = await app_context.query_encoder.encode(buffer)
        for i, job in enumerate(buffer):
            # Slices are usually non-contiguous, must fix
            vector_slice = vectors[i:i+1]
            vector_c = np.ascontiguousarray(vector_slice, dtype=np.float32)
            
            loop.run_in_executor(executor, _search_job_in_thread, job, vector_c)
    except Exception as exc:
        import traceback
        traceback.print_exc()
        for job in buffer:
            job.result = exc
            job.event.set()


def _search_job_in_thread(job: Job, vector: np.ndarray) -> None:
    """
    Search logic running in ThreadPoolExecutor
    """
    try:
        distances, indices = _search_single(job, vector)
        _populate_single_result(job, distances, indices, vector)
    except Exception as exc:
        import traceback
        traceback.print_exc()
        job.result = exc
    finally:
        job.event.set()


# ============================================================
# Shared Helpers
# ============================================================

def _search_single(job: Job, vector: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Thread-safe search implementation.
    """
    # 1. Retrieve resource (Thread-safe due to IndexManager internal lock)
    try:
        resources = app_context.index_manager.get_user_resources(job.user_id)
    except Exception as e:
        print(f"Error retrieving index for user {job.user_id}: {e}")
        return (
            np.full((1, job.top_k), -np.inf, dtype=np.float32),
            np.full((1, job.top_k), -1, dtype=np.int64)
        )

    # 2. Build selector
    selector = _build_id_selector(job.subset_photo_ids, resources)
    
    if selector is None and job.subset_photo_ids:
        return (
            np.full((1, job.top_k), -np.inf, dtype=np.float32),
            np.full((1, job.top_k), -1, dtype=np.int64)
        )
    
    # 3. Perform search
    # FAISS search releases GIL, so this is efficient in threads
    if selector is None:
        distances, indices = resources.faiss_index.search(vector, job.top_k)
    else:
        params = faiss.SearchParameters(sel=selector)
        distances, indices = resources.faiss_index.search(vector, job.top_k, params=params)
    
    return distances, indices


def _populate_single_result(
    job: Job,
    distances: np.ndarray,
    indices: np.ndarray,
    vector: np.ndarray
) -> None:
    try:
        # Re-fetch resource safely
        resources = app_context.index_manager.get_user_resources(job.user_id)
    except Exception:
        job.result = []
        return

    results: List[Dict[str, Any]] = []
    
    for result_index in range(job.top_k):
        idx = indices[0][result_index]
        if idx == -1:
            continue
        
        photo_id, item = _metadata_for_index(idx, resources)
        text = item.get("text") if item else None
        image_path = item.get("image_path") if item else None
        
        results.append({
            "id": photo_id,
            "score": float(distances[0][result_index]),
            "text": text,
            "image_path": image_path,
        })
    
    job.result = results
    if job.return_embedding:
        job.query_embedding = vector[0].tolist()


def _build_id_selector(subset_photo_ids: Optional[List[str]], resources: UserResources) -> Optional[faiss.IDSelector]:
    if not subset_photo_ids:
        return None

    if not resources.photo_id_to_index:
        return None

    unique_indices = []
    seen = set()
    for photo_id in subset_photo_ids:
        key = str(photo_id)
        idx = resources.photo_id_to_index.get(key)
        if idx is None or idx in seen:
            continue
        unique_indices.append(idx)
        seen.add(idx)

    if not unique_indices:
        return None

    # [Critical Fix] Ensure array is C-contiguous for FAISS C++ API
    subset_array = np.ascontiguousarray(unique_indices, dtype=np.int64)
    return faiss.IDSelectorArray(subset_array)


def _metadata_for_index(index: int, resources: UserResources) -> Tuple[str, Optional[Dict[str, Any]]]:
    if resources.photo_id_list:
        photo_id = resources.photo_id_list[index]
        return photo_id, resources.metadata.get(photo_id)

    if index < len(resources.metadata_keys):
        key = resources.metadata_keys[index]
        return key, resources.metadata.get(key)
    
    return str(index), None