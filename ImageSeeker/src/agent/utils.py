from typing import Dict, List, Any
from pydantic import validate_call
from pathlib import Path
import base64
import mimetypes

# Type alias for multimodal queries
MultimodalQuery = List[Dict[str, Any]]


def _file_to_data_url(path_str: str) -> str:
    """Read a local file and return a data: URL with base64 content."""
    path = Path(path_str)
    mime, _ = mimetypes.guess_type(path.name)
    if mime is None:
        mime = "application/octet-stream"
    data = path.read_bytes()
    b64 = base64.b64encode(data).decode("utf-8")
    return f"data:{mime};base64,{b64}"


@validate_call
def query_id2url(query: List[Dict[str, Any]], id2path: Dict[str, str] = None) -> List[Dict[str, Any]]:
    """
    Input:
    - query: [{"type": "image", "content": "doc_xxx"}, {"type": "text", "content": "..."}]
    - id2path: {"doc_xxx": "/home/path/to/the/image/file"}
    Output:
    - query_url: [{"type": "image_url", "image_url": {"url": "data:base64..."}}, {"type": "text", "text": "..."}]
    openai-style multimodal input with image url
    """
    query_url: List[Dict[str, Any]] = []
    for item in query:
        if item['type'] == 'image':
            pid = item["content"]
            img_path = id2path.get(pid)
            if not img_path:
                raise ValueError(f"image_id '{pid}' not found in id2path.")
            url = _file_to_data_url(img_path)
            query_url.append({"type": "image_url", "image_url": {"url": url}})
        elif item["type"] == "text":
            query_url.append({"type": "text", "text": item['content']})
    return query_url


def inform_image_ids(query_id: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Given a MultimodalQuery, insert image ids as a string into the text prompt.
    - If there is at least one text item, append it to the *last* text item's content.
    - Else, create a new text item with that string and append it to the MultimodalQuery.
    Input:
    - query_id: [{"type": "image", "content": "doc_xxx"}, {"type": "text", "content": "..."}]
    Output:
    - query_id: [{"type": "image", "content": "doc_xxx"}, {"type": "text", "content": "...\n\nThe images are provided in this order: [doc_xxx]."}]
    """
    # prepare instruction
    image_ids = [item["content"] for item in query_id if item["type"] == "image"]
    if image_ids == []:
        return query_id
    
    instruction = f"The images are provided in this order: {image_ids}."

    # check last text item
    last_text_idx = None
    for i, item in enumerate(query_id):
        if item["type"] == "text":
            last_text_idx = i

    # Append to the last text item's content
    if last_text_idx is not None:
        orig = query_id[last_text_idx]["content"] or ""
        query_id[last_text_idx] = {"type": "text", "content": f"{orig}\n\n{instruction}"}
        return query_id

    # No text item exists — create one and append it
    query_id.append({"type": "text", "content": instruction})
    return query_id


def extract_text_content(content) -> str:
    """
    Extract text content from message content, handling both string and list formats.
    
    Some models (like Gemini) return content as a list: [{"type": "text", "text": "..."}]
    while others return a simple string. This function handles both formats.
    
    Args:
        content: Message content, can be str or list of dicts
        
    Returns:
        Extracted text content as string, concatenated with newlines if multiple text parts
    """
    if content is None:
        return ""
    
    if isinstance(content, str):
        return content
    
    if isinstance(content, list):
        text_parts = []
        for item in content:
            if isinstance(item, dict):
                if item.get("type") == "text":
                    text = item.get("text", "")
                    if text:
                        text_parts.append(text)
        return "\n".join(text_parts)
    
    # Fallback: convert to string
    return str(content) if content else ""
