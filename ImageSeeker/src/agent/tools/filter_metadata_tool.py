"""
Filter Metadata Tool
- Filter photos in album by metadata
- Available fields: 
    - time: str: the time of the photo, in the format of "YYYY-MM-DD HH:MM:SS"
    - address: str: the address of the photo
- Input:
  - expression: str: a python expression for the metadata filtering condition. For example, 2025-08-10 < time < 2025-08-20 and match_address(address, 'United Kingdom')
  - save_as: Optional[str]: the name to save the resulting list as a photo subset so that you can use it later (e.g., 'london_trip_2024').
  - filter_within: Optional[str]: the name of an existing photo subset to perform the filtering on. If not provided, filtering will be performed on the entire album.
- Output:
  - num_photos: int: the number of photos that match the filtering condition
  - photos: List[str]: a list of photo ids that match the filtering condition
- State Update:
  - photo_subsets: Dict[str, List[str]]: a dictionary of photo subsets. If 'save_as' is provided, the resulting list of photo IDs will be saved as a photo subset with the name 'save_as'. 

address matching problems:
1. alias. US -> United States, UK -> United Kingdom, etc.
2. gap. "United States, Seattle" -> "United States, Washington, King, Seattle"
solution:
    - use "match_address(address, 'query address')" instead of "'query address' in address"
    - normalize via alias dictionary. split the query address into a list, normalize each element using alias dictionary, and concatenate them back into a string. check if the normalized query address is the sub-string of any address in all metadata addresses. if yes, then it is the normalized query address.
    - if not, normalize using OpenCage geocoder.
    - filter the photos using "in" logic "normalized_query_address in metadata_address".
"""
import json
from typing import Dict, List, Any, Optional
from pydantic import BaseModel, Field
from typing import Annotated
from langchain_core.tools import BaseTool
from langgraph.prebuilt import InjectedState
from langchain_core.messages import ToolMessage
from langchain_core.tools.base import InjectedToolCallId
from langgraph.types import Command
from opencage.geocoder import OpenCageGeocode
import os
import logging

# Module-level logger
logger = logging.getLogger(__name__)

OPENCAGE_API_KEY = os.getenv("OPENCAGE_API_KEY")


# ------------------- Logic Helpers -------------------
STANDARD_ALIASES = {
    "America": "United States",
    "AU": "Australia",
    "CH": "Switzerland",
    "DE": "Germany",
    "DEU": "Germany",
    "Deutschland": "Germany",
    "Great Britain": "United Kingdom",
    "HK": "Hong Kong",
    "Holland": "Netherlands",
    "JP": "Japan",
    "The States": "United States",
    "U.K.": "United Kingdom",
    "U.S.": "United States",
    "U.S.A.": "United States",
    "UK": "United Kingdom",
    "US": "United States",
    "USA": "United States",
}


# ------------------- Args Schema -------------------
# Base args schema without memory fields
class FilterMetadataToolArgsNoMemory(BaseModel):
    expression: str = Field(
        ...,
        description=(
            "A Python boolean expression to filter photos based on metadata variables:\n"
            "- time: str, in ISO format 'YYYY-MM-DD HH:MM:SS'\n"
            "- address: str, normalized address string\n\n"
            "RULES:\n"
            "1. Use variables `time` and `address` directly (unquoted).\n"
            "2. For address matching, ALWAYS use `match_address(address, 'query address')`.\n"
            "3. Use standard place names instead of aliases or abbreviations.\n\n"
            "Examples:\n"
            "- \"'2025-08-10' < time < '2025-08-20' and match_address(address, 'United Kingdom')\"\n"
            "- \"time > '2024' and match_address(address, 'King County, Washington')\""
        ),
    )

    top_k: int = Field(
        20,
        description="Maximum number of matched photos to return. Default is 20, maximum is 20."
    )

    offset: int = Field(
        0,
        description=(
            "Zero-based offset for pagination. "
            "offset=0 returns the first top_k matches, offset=20 returns the next 20, etc. "
            "Use this when total_matches > top_k and you need more results."
        )
    )

    # These arguments are hidden from the LLM and injected by the graph state
    id2metadata: Annotated[Dict[str, Dict[str, Any]], InjectedState("id2metadata")]
    photo_subsets: Annotated[Dict[str, List[str]], InjectedState("photo_subsets")]
    tool_call_id: Annotated[str, InjectedToolCallId]


# Full args schema with memory fields
class FilterMetadataToolArgs(FilterMetadataToolArgsNoMemory):
    save_as: Optional[str] = Field(
        default=None,
        description="Optional: Name of the photo subset to save the results into."
    )
    filter_within: Optional[str] = Field(
        default=None,
        description=(
            "Optional: name of an existing photo subset to perform the filtering on."
        ),
    )


class FilterMetadataToolResponse(BaseModel):
    total_matches: int = Field(..., description="Total number of photos that match the expression.")
    num_photos: int = Field(..., description="The number of photos returned in this page.")
    photos: List[str] = Field(..., description="A list of photo ids for this page.")


# ------------------- Tool -------------------
class FilterMetadataTool(BaseTool):
    name: str = "FilterMetadataTool"
    description: str = (
        "Filter photos by metadata (time, address) using a constrained boolean expression.\n\n"

        "OUTPUT:\n"
        "- total_matches: int: the total number of photos that match the expression.\n"
        "- num_photos: int: the number of photos returned in this page.\n"
        "- photos: List[str]: a list of photo ids for this page (up to top_k).\n\n"

        "RULES:\n"
        "- By default, filtering is performed on the entire album.\n"
        "- At most 20 photos are returned per call. If total_matches > top_k, use `offset` to paginate.\n"
        "- Do NOT use filter_within just because subsets exist; only use it when the user intent or previous reasoning clearly restricts scope.\n"
        "- Some events (e.g. conferences, trips, celebrations, or festivals) often span multiple days and occur across nearby places. For event-anchored queries, treat dates and addresses as approximate. \n"
        "- If strict time or address filters no plausible match emerges, incrementally relax the constraints by broadening the date range or address."
    )
    args_schema: type = FilterMetadataToolArgs
    # response_format: type = FilterMetadataToolResponse
    
    def __init__(self, disable_explicit_memory: bool = False, **kwargs):
        super().__init__(**kwargs)
        self._disable_explicit_memory = disable_explicit_memory
        
        # Set args schema based on disable_explicit_memory flag
        if disable_explicit_memory:
            # Use schema without memory fields
            self.args_schema = FilterMetadataToolArgsNoMemory
        else:
            # Use full schema with all fields
            self.args_schema = FilterMetadataToolArgs

    def _run(
        self,
        expression: str,
        top_k: int = 20,
        offset: int = 0,
        save_as: Optional[str] = None,
        filter_within: Optional[str] = None,
        *,
        id2metadata: Annotated[Dict[str, Dict[str, Any]], InjectedState("id2metadata")],
        photo_subsets: Annotated[Dict[str, List[str]], InjectedState("photo_subsets")],
        tool_call_id: Annotated[str, InjectedToolCallId]
    ) -> Command:
        """
        Evaluate the expression against photos and return a Command to update state and return results.
        """
        # If explicit memory is disabled, these parameters won't be in the schema,
        # but we handle them gracefully if they somehow get passed
        if self._disable_explicit_memory:
            save_as = None
            filter_within = None
        
        matched_ids = []

        # --- Determine Filtering Scope ---
        target_ids: List[str] = []
        
        # Ensure photo_subsets is initialized if it comes in as None
        if filter_within:
            if filter_within not in photo_subsets:
                return Command[tuple[()]](
                    update={"messages": [ToolMessage(
                        content=f"Error: Photo subset '{filter_within}' not found. Available: {list(photo_subsets.keys())}",
                        tool_call_id=tool_call_id,
                        name=self.name
                    )]}
                )
            target_ids = photo_subsets[filter_within]
        else:
            # Default to all photos in the album
            target_ids = list(id2metadata.keys())

        # --- Pre-process all addresses for Global Validation ---
        # We need the set of all valid address strings in the DB to check substring existence.
        all_db_addresses = set()

        for meta in id2metadata.values():
            all_db_addresses.add(meta.get('address', ''))

        # --- Memoization for Query Normalization ---
        _query_cache = {}

        def match_address(metadata_address: str, query_address: str) -> bool:
            # 1. Check Cache
            if query_address in _query_cache:
                normalized_query = _query_cache[query_address]
            else:
                # 2. Alias Normalization
                # Split, normalize parts using strict case alias dict, join back
                parts = [p.strip() for p in query_address.split(',')]
                normalized_parts = [STANDARD_ALIASES.get(p, p) for p in parts]
                candidate = ", ".join(normalized_parts)

                # 3. Global Substring Check
                # Check if this candidate string exists as a substring in ANY metadata address
                is_valid_substring = any(candidate in db_addr for db_addr in all_db_addresses)

                if is_valid_substring:
                    normalized_query = candidate
                else:
                    # 4. OpenCage Normalization (Fallback)
                    try:
                        geocoder = OpenCageGeocode(OPENCAGE_API_KEY)
                        results = geocoder.geocode(query_address, language='en')
                        if results and len(results) > 0:
                            normalized_query = results[0]['formatted']
                        else:
                            logger.warning(f"⚠️ WARNING by FilterMetadataTool: No address data found for {query_address}.")
                            normalized_query = candidate # Fallback to alias result
                    except Exception as e:
                        # If OpenCage fails (network/API error), fallback to alias result
                        logger.warning(f"⚠️ WARNING by FilterMetadataTool: OpenCage fails to normalize address {query_address}. Error: {e}")
                        normalized_query = candidate
                
                # Cache the result
                _query_cache[query_address] = normalized_query

            # 5. Filter Logic: "in" check
            return normalized_query in metadata_address
        
        # --- Execution Environment ---
        safe_globals = {
            "__builtins__": {}, 
            "len": len,
            "str": str,
            "int": int,
            "match_address": match_address
        }

        # --- Evaluate Expression Loop ---
        for photo_id in target_ids:
            raw_metadata = id2metadata[photo_id]
            
            metadata = {
                'time': raw_metadata.get('taken_time', ''),
                'address': raw_metadata.get('address', ''),
            }
            
            try:
                if eval(expression, safe_globals, metadata):
                    matched_ids.append(photo_id)
                    
            except Exception as e:
                return Command[tuple[()]](
                    update={"messages": [ToolMessage(
                        content=f"Error: Invalid expression syntax: {str(e)}",
                        tool_call_id=tool_call_id,
                        name=self.name
                    )]}
                )

        # --- Pagination ---
        top_k = min(max(top_k, 1), 20)
        offset = max(offset, 0)
        total_matches = len(matched_ids)
        page_ids = matched_ids[offset:offset + top_k]

        # --- Prepare Output ---
        tool_output = {
            "total_matches": total_matches,
            "num_photos": len(page_ids),
            "photos": page_ids,
        }
        tool_message = ToolMessage(
            content=json.dumps(tool_output),
            artifact={"photos": page_ids},
            tool_call_id=tool_call_id,
            name=self.name
        )
        state_update = {"messages": [tool_message]}

        # save_as saves ALL matched IDs (not just the page) so subset is complete
        if save_as:
            state_update["photo_subsets"] = {save_as: matched_ids}

        return Command[tuple[()]](update=state_update)
