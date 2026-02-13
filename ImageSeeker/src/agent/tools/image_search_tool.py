"""
Image Search Tool
- Perform multimodal searches on the image collection for any given multimodal query
- Input:
  - text: str: caption or instruction
  - photos: List[str]: a list of photo ids
  - top-k: int: the number of returned top results
  - save_as: Optional[str]: the name to save the resulting top-k photo IDs as a photo subset so that you can use it later (e.g., 'search_results_cats').
  - search_within: Optional[str]: the name of an existing photo subset to limit the search scope (e.g., 'london_trip_2024').
- Output:
  - search_results: List[Tuple[str, float]]: a list of (photo_id, score) tuples of top-k search results.
- Artifact:
  - photos: List[str]: the photo IDs of the top-k search results.
- Update:
  - photo_subsets: Dict[str, List[str]]: a dictionary of photo subsets. If 'save_as' is provided, the resulting top-k photo IDs will be saved as a photo subset with the name 'save_as'. 
"""

import requests
import json
import time
import os
import uuid
import logging
from typing import List, Dict, Tuple, Annotated, Any, Optional
from pydantic import BaseModel, Field
from langchain_core.tools import BaseTool
from langgraph.prebuilt import InjectedState
from langchain_core.messages import ToolMessage
from langchain_core.tools.base import InjectedToolCallId
from langgraph.types import Command
from PIL import Image

from src.agent.utils import _file_to_data_url

# Module-level logger
logger = logging.getLogger(__name__)


def setup_search_api_url(retriever: str) -> str:
    """
    Set up the SEARCH_API_URL environment variable based on the retriever model.
    
    Args:
        retriever: Name of the retriever model (e.g., "Qwen/Qwen3-VL-Embedding-2B")
        
    Returns:
        The search API URL that was set
        
    Raises:
        ValueError: If SEARCH_API_URL_MAP is not configured or retriever is not found
    """
    search_api_url_map_str = os.getenv("SEARCH_API_URL_MAP")
    search_api_url_map = json.loads(search_api_url_map_str)
    search_api_url = search_api_url_map[retriever]
    os.environ["SEARCH_API_URL"] = search_api_url
    return search_api_url


# ---------- Args Schema ----------
class QueryRequest(BaseModel):
    user_id: str
    query: List[Dict[str, Any]]  # Flexible format: supports both image_path and image_url formats
    top_k: int = 20
    subset_photo_ids: Optional[List[str]] = Field(
        default=None,
        description="Optional list of original photo IDs to restrict search within"
    )


# Base args schema without memory fields
class ImageSearchToolArgsNoMemory(BaseModel):
    text: str = Field(
        "",
        description="Text query describing the target content."
    )

    photos: List[str] = Field(
        [],
        description= "Photo IDs used as query examples or visual cues. These DO NOT limit the search scope and are NEVER used as the set to search within."
    )

    top_k: int = Field(
        20,
        description="Number of top retrieved candidates to return."
    )

    # Injected state
    user_id: Annotated[str, InjectedState("user_id")]
    id2path: Annotated[Dict[str, str], InjectedState("id2path")]
    photo_subsets: Annotated[Dict[str, List[str]], InjectedState("photo_subsets")]
    tool_call_id: Annotated[str, InjectedToolCallId]


# Full args schema with memory fields
class ImageSearchToolArgs(ImageSearchToolArgsNoMemory):
    save_as: Optional[str] = Field(
        default=None,
        description="Optional: Name of the photo subset to save the retrieved top-k results into."
    )

    search_within: Optional[str] = Field(
        default=None,
        description="Optional: Name of an existing photo subset to restrict the search scope."
    )


class ImageSearchToolResponse(BaseModel):
    search_results: List[Tuple[str, float]] = Field([], description="A list of (photo id, score) tuples of top-k search results.")


# ---------- Tool ----------
class ImageSearchTool(BaseTool):
    name: str = "ImageSearchTool"
    description: str = (
        "Search photos in the local image collection using a multimodal query (text, images, or both).\n\n"

        "OUTPUT:\n"
        "- search_results: List of (photo_id, score) pairs, ranked by descending similarity.\n"
        "- At most 20 automatically displayed previews corresponding to the top results.\n\n"

        "RULES:\n"
        "- By default, search is performed over the entire image collection.\n"
        "- Use `search_within` ONLY when the user intent or prior reasoning establishes that the target must lie inside that subset. Do NOT restrict scope merely because a subset exists.\n"
        "- Choose `top_k` based on expected diversity/frequency of matches. Prefer moderate-to-large values when uncertain.\n"
        "- If many of the top results are strong matches, increase `top_k` in a follow-up search to avoid truncating valid results.\n"
        "- This is an approximate similarity search. The returned candidates may include false positives and may omit true matches.\n"
        "- Always examine the automatically displayed images to confirm which results truly satisfy the intended meaning of the query. \n"
        "- Only up to the top 20 results will be automatically shown with image previews. To inspect additional candidates visually or at higher fidelity, use a photo-viewing tool on selected photo IDs."
    )
    args_schema: type = ImageSearchToolArgs
    # response_format: str = "content_and_artifact"
    
    def __init__(self, disable_explicit_memory: bool = False, **kwargs):
        super().__init__(**kwargs)
        self._disable_explicit_memory = disable_explicit_memory
        
        # Set args schema based on disable_explicit_memory flag
        if disable_explicit_memory:
            # Use schema without memory fields
            self.args_schema = ImageSearchToolArgsNoMemory
        else:
            # Use full schema with all fields
            self.args_schema = ImageSearchToolArgs

    def _perform_multimodal_search(self, query_request: QueryRequest) -> List[Tuple[str, float]]:
        search_api_url = os.getenv("SEARCH_API_URL")
        try:
            # send request
            start_time = time.time()
            response = requests.post(search_api_url, json=query_request, timeout=30)
            end_time = time.time()
            
            # process response
            results: List[Tuple[str, float]] = []
            if response.status_code == 200:
                # request succeeded
                response_data = response.json()
                if response_data.get("results"):
                    # remove text and image_path
                    results = [(r["id"], r["score"]) for r in response_data["results"]]
                else:
                    logger.warning("Failed to get valid results from response.")
                    
            else:
                # request failed
                logger.error("Request Error!")
                try:
                    error_details = response.json()
                    logger.error(f"Error details: \n{json.dumps(error_details, indent=2, ensure_ascii=False)}")
                except json.JSONDecodeError:
                    logger.error(f"Unable to parse response: \n{response.text}")

        except requests.exceptions.RequestException as e:
            logger.error(f"\nError during requesting: {e}")
            return []
        
        return results

    def _run(
        self, 
        text: str = "",
        photos: List[str] = [],
        top_k: int = 20,
        save_as: Optional[str] = None,
        search_within: Optional[str] = None,
        *,
        user_id: Annotated[str, InjectedState("user_id")],
        id2path: Annotated[Dict[str, str], InjectedState("id2path")],
        photo_subsets: Annotated[Dict[str, List[str]], InjectedState("photo_subsets")],
        tool_call_id: Annotated[str, InjectedToolCallId]
    ) -> Command:
        # If explicit memory is disabled, these parameters won't be in the schema,
        # but we handle them gracefully if they somehow get passed
        if self._disable_explicit_memory:
            save_as = None
            search_within = None
        
        # Handle Search Scope
        subset_photo_ids = None
        
        if search_within:
            if search_within not in photo_subsets:
                tool_message = ToolMessage(
                    content=f"Error: Photo subset '{search_within}' not found. Available: {list(photo_subsets.keys())}",
                    tool_call_id=tool_call_id,
                    name=self.name
                )
                return Command[tuple[()]](update={"messages": [tool_message]})
            subset_photo_ids = photo_subsets[search_within]  # restrict search within this subset

        # Prepare Query Request
        query_path = []
        if text:
            query_path.append({"type": "text", "content": text})
        if photos:
            query_path.extend([{"type": "image_path", "content": id2path[p]} for p in photos])
        query_request = {
            "user_id": user_id,
            "query": query_path,
            "top_k": top_k,
            "subset_photo_ids": subset_photo_ids
        }

        # perform multimodal search
        search_results = self._perform_multimodal_search(query_request)

        # prepare output
        tool_response = ImageSearchToolResponse(
            search_results=search_results
        ).model_dump_json()

        artifact = {
            "photos": [photo_id for photo_id, _ in search_results]
        }

        tool_message = ToolMessage(
            content=tool_response,
            artifact=artifact,
            tool_call_id=tool_call_id,
            name=self.name
        )

        # update tool message in state including content and artifact
        state_update = {
            "messages": [tool_message] 
        }

        if save_as:
            result_ids = [pid for pid, _ in search_results]
            state_update["photo_subsets"] = {save_as: result_ids}

        return Command(
            update=state_update
        )
