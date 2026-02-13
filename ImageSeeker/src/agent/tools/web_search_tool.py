"""
Web Search Tool
- Perform external web searches for any given query
- Input:
  - query: str: caption or instruction
  - top-k: int: the number of returned top results
- Output:
  - search_results: List[Dict[str, str]]: a list of search results, including position, url, title, and text.
"""

import requests
import json
import time
import os
from typing import List, Dict, Optional
from pydantic import BaseModel, Field
from langchain_core.tools import BaseTool
from requests.exceptions import Timeout
import logging

# Module-level logger
logger = logging.getLogger(__name__)

SERPER_API_URL = os.getenv("SERPER_API_URL")
SERPER_API_KEY = os.getenv("SERPER_API_KEY")


def extract_relevant_info_serper(search_results):
    """
    Extract relevant information from Google Serper search results.

    Args:
        search_results (dict): JSON response from the Google Serper API.

    Returns:
        list: A list of dictionaries containing the extracted information.
    """
    useful_info = []
    if 'organic' in search_results:
        for i, result in enumerate(search_results['organic']):
            # Try to extract domain for site_name, or leave empty
            site_name = ''
            try:
                from urllib.parse import urlparse
                site_name = urlparse(result.get('link', '')).netloc
            except Exception:
                pass

            info = {
                'id': i + 1,
                'title': result.get('title', ''),
                'url': result.get('link', ''),
                'site_name': site_name,
                'date': result.get('date', ''),
                'snippet': result.get('snippet', ''),
            }
            useful_info.append(info)
    return useful_info


def google_serper_search(query: str, api_key: str, timeout: int = 5, location: Optional[str] = None, 
                         gl: Optional[str] = None, hl: Optional[str] = None, autocorrect: bool = False,
                         tbs: Optional[str] = None, page: int = 1):
    """
    Perform a search using the Google Serper API.

    Args:
        query (str): Search query.
        api_key (str): API key/token for Google Serper API.
        timeout (int or float or tuple): Request timeout in seconds.
        location (Optional[str]): Location parameter for search.
        gl (Optional[str]): Country code for search (e.g., "cn", "us").
        hl (Optional[str]): Language code for search (e.g., "zh-cn", "en").
        autocorrect (bool): Whether to enable autocorrect.
        tbs (Optional[str]): Time-based search parameter (e.g., "qdr:h" for past hour).
        page (int): Page number for pagination.

    Returns:
        dict: JSON response of the search results. Returns empty dict if request fails.
    """
    url = SERPER_API_URL if SERPER_API_URL else "https://api.uniapi.io/search/serper_search/search"
    
    # Build payload with query and optional parameters
    payload_dict = {
        "q": query,
        "location": location or "United States",
        "gl": gl or "us",
        "hl": hl or "en",
        "autocorrect": autocorrect,
        "tbs": tbs,
        "page": page
    }

    payload = json.dumps(payload_dict)
    headers_serper = {
        'Authorization': f'Bearer {api_key}',
        'Content-Type': 'application/json'
    }
    
    max_retries = 3
    retry_count = 0

    while retry_count < max_retries:
        try:
            response = requests.post(url, headers=headers_serper, data=payload, timeout=timeout)
            response.raise_for_status()
            search_results = response.json()
            relevant_info = extract_relevant_info_serper(search_results)
            return relevant_info
        except Timeout:
            retry_count += 1
            if retry_count == max_retries:
                logger.error(f"Google Serper API request timed out ({timeout} seconds) for query: {query} after {max_retries} retries")
                return []
            logger.warning(f"Google Serper API Timeout occurred, retrying ({retry_count}/{max_retries})...")
        except requests.exceptions.RequestException as e:
            retry_count += 1
            if retry_count == max_retries:
                logger.error(f"Google Serper API Request Error occurred: {e} after {max_retries} retries")
                return []
            logger.warning(f"Google Serper API Request Error occurred, retrying ({retry_count}/{max_retries})...")
        time.sleep(1)
    
    return []


# ---------- Args Schema ----------
class WebSearchToolArgs(BaseModel):
    query: str = Field(
        description="The search query string."
    )
    top_k: int = Field(
        default=10,
        description="Number of top results to return."
    )


class WebSearchToolResponse(BaseModel):
    search_results: List[Dict[str, str]] = Field(
        description="A list of search results, each containing position, url, title, and text."
    )


# ---------- Tool ----------
class WebSearchTool(BaseTool):
    name: str = "WebSearchTool"
    description: str = (
        "Perform external web searches for any given query.\n\n"
        "OUTPUT:\n"
        "- search_results: List of dictionaries, each containing position, url, title, and text.\n"
    )
    args_schema: type = WebSearchToolArgs

    def _run(
        self,
        query: str,
        top_k: int = 10
    ) -> WebSearchToolResponse:
        """
        Execute the web search tool.

        Args:
            query: Search query string.
            top_k: Number of top results to return.
            tool_call_id: Injected tool call ID.

        Returns:
            Command with ToolMessage containing search results.
        """
        # Perform web search
        if not SERPER_API_KEY:
            return [{"position": "1", "url": "", "title": "Error", "text": "SERPER_API_KEY environment variable is not set"}]

        # Perform search
        search_results = google_serper_search(query, SERPER_API_KEY)
        
        if not search_results:
            return []

        # Limit to top_k results
        search_results = search_results[:top_k]

        # Build final results using snippet from Serper response
        final_results = []
        for result in search_results:
            final_results.append({
                "position": str(result['id']),
                "url": result.get('url', ''),
                "title": result.get('title', ''),
                "text": result.get('snippet', '')
            })

        return final_results
