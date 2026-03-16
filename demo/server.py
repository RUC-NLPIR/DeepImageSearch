"""
ImageSeeker Web Demo — FastAPI Backend

Configuration via .env file or environment variables (DEMO_ prefix).
See demo/README.md for details.
"""

from pathlib import Path as _Path
from dotenv import load_dotenv
load_dotenv(_Path(__file__).parent / ".env")

import json
import os
import re
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Dict, List

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from sse_starlette.sse import EventSourceResponse

# --------------- Path Setup ---------------
DEMO_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(DEMO_DIR)
IMAGESEEKER_ROOT = os.path.join(REPO_ROOT, "ImageSeeker")

if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
if IMAGESEEKER_ROOT not in sys.path:
    sys.path.insert(0, IMAGESEEKER_ROOT)

from demo.mock import mock_agent_stream, scan_images
from src.agent.prompts import SYSTEM_PROMPT as _SYSTEM_PROMPT


# --------------- Configuration ---------------
class AppConfig:
    def __init__(self):
        self.image_dir = os.environ.get("DEMO_IMAGE_DIR", "")
        self.metadata_path = os.environ.get("DEMO_METADATA_PATH", None)
        self.retriever = os.environ.get("DEMO_RETRIEVER", None)
        self.agent = os.environ.get("DEMO_AGENT", "openai/gpt-4o")
        self.memorymanager = os.environ.get("DEMO_MEMORYMANAGER", "openai/gpt-4o-mini")
        self.mock = os.environ.get("DEMO_MOCK", "").lower() in ("1", "true", "yes")
        self.max_turns = int(os.environ.get("DEMO_MAX_TURNS", "30"))
        self.max_context_tokens = int(os.environ.get("DEMO_MAX_CONTEXT_TOKENS", "65536"))
        self.without = [s for s in os.environ.get("DEMO_WITHOUT", "").split(",") if s]
        # user_id: explicit override > basename of image_dir
        self.user_id = os.environ.get("DEMO_USER_ID") or os.path.basename(self.image_dir.rstrip("/\\"))

        if not self.image_dir:
            raise ValueError(
                "DEMO_IMAGE_DIR environment variable is required.\n"
                "Usage: DEMO_IMAGE_DIR=/path/to/images DEMO_MOCK=1 uvicorn demo.server:app --port 8000"
            )


ARGS = AppConfig()

def _build_tool_label(tc_name: str, tc_args: dict) -> str:
    if tc_name == "ImageSearchTool":
        text = tc_args.get("text", "")
        offset = tc_args.get("offset", 0)
        page = f"  p{offset // 20 + 1}" if offset > 0 else ""
        return f'Search: "{text}"{page}' if text else "Searching photos"
    if tc_name == "FilterMetadataTool":
        expr = tc_args.get("expression", "")
        return f"Filter: {expr}" if expr else "Filtering results"
    if tc_name == "GetMetadataTool":
        n = len(tc_args.get("photos", []))
        return f"Metadata: {n} photo{'s' if n != 1 else ''}"
    if tc_name == "ViewPhotosTool":
        n = len(tc_args.get("photos", []))
        return f"View: {n} photo{'s' if n != 1 else ''}"
    return tc_name


# --------------- Metadata Loading ---------------
def load_metadata(metadata_path: str, image_dir: str):
    id2path = {}
    id2metadata = {}
    with open(metadata_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            photo_id = record.get("photo_id") or record.get("id")
            if photo_id is None:
                continue
            for ext in (".jpg", ".jpeg", ".png", ".webp"):
                candidate = os.path.join(image_dir, f"{photo_id}{ext}")
                if os.path.exists(candidate):
                    id2path[photo_id] = candidate
                    break
            else:
                id2path[photo_id] = os.path.join(image_dir, f"{photo_id}.jpg")
            # Unwrap nested "metadata" key if present, so tools can access
            # fields like taken_time/address directly on the dict.
            id2metadata[photo_id] = record.get("metadata", record)
    return id2path, id2metadata


# --------------- Helpers ---------------
def extract_text_content(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                text = item.get("text", "")
                if text:
                    parts.append(text)
        return "\n".join(parts)
    return str(content) if content else ""


def parse_final_answer_ids(text: str) -> List[str]:
    match = re.search(r'The final answer is:\s*\[([^\]]*)\]', text)
    if not match:
        return []
    inner = match.group(1).strip()
    if not inner:
        return []
    try:
        ids = json.loads(f"[{inner}]")
        return [str(i) for i in ids]
    except json.JSONDecodeError:
        return [s.strip().strip("'\"") for s in inner.split(",") if s.strip()]


def _summarize_tool_result(tool_name: str, content) -> str:
    # Content may be a dict (not yet serialized), a JSON string, or a plain error string
    if isinstance(content, dict):
        parsed = content
        raw_str = None
    else:
        raw_str = str(content) if content else ""
        try:
            parsed = json.loads(content)
        except (json.JSONDecodeError, TypeError):
            parsed = None

    # Plain-text error messages (e.g. FilterMetadataTool "Error: ..." strings)
    if parsed is None:
        if raw_str and raw_str.startswith("Error:"):
            return raw_str
        return ""

    # Structured error field (e.g. ImageSearchTool wraps errors in JSON)
    if isinstance(parsed, dict) and parsed.get("error"):
        return f"Error: {parsed['error']}"

    if tool_name == "ImageSearchTool":
        results = parsed.get("search_results", [])
        if results:
            top_score = results[0][1] if isinstance(results[0], (list, tuple)) else 0
            return f"Found {len(results)} result{'s' if len(results) != 1 else ''} (best score: {top_score:.1%})"
        return "No results found"

    if tool_name == "GetMetadataTool":
        results = parsed.get("results", [])
        found = sum(1 for r in results if (r.get("exist") if isinstance(r, dict) else True))
        total = len(results)
        if found < total:
            return f"Metadata: {found}/{total} photos found ({total - found} not in library)"
        return f"Metadata retrieved for {total} photo{'s' if total != 1 else ''}"

    if tool_name == "FilterMetadataTool":
        # May also arrive as plain "Error: ..." — handled above
        total = parsed.get("total_matches")
        num = parsed.get("num_photos")
        if total is not None and num is not None:
            if total > num:
                return f"Matched {total} photos (showing {num})"
            return f"Matched {total} photo{'s' if total != 1 else ''}"
        if num is not None:
            return f"Matched {num} photo{'s' if num != 1 else ''}"
        photos = parsed.get("photos", [])
        return f"Matched {len(photos)} photo{'s' if len(photos) != 1 else ''}"

    if tool_name == "ViewPhotosTool":
        return "Photos loaded for inspection"

    return ""


# --------------- Initialize Data ---------------
# Prefer real metadata when available, even in mock mode.
# Mock mode only fakes the agent search flow, not the photo metadata.
if ARGS.metadata_path:
    id2path, id2metadata = load_metadata(ARGS.metadata_path, ARGS.image_dir)
else:
    id2path, id2metadata = scan_images(ARGS.image_dir)


# --------------- Pre-compute Library Groups ---------------
def _build_library_groups(id2metadata: Dict) -> List[dict]:
    """Group photos by date, sorted reverse-chronological."""
    from collections import defaultdict
    date_buckets: Dict[str, List[dict]] = defaultdict(list)
    for photo_id, meta in id2metadata.items():
        taken = meta.get("taken_time", "")
        if not taken:
            continue
        date_str = taken.split(" ")[0] if " " in taken else taken.split("T")[0]
        time_str = taken.split(" ")[1] if " " in taken else "00:00:00"
        address = meta.get("address", "")
        date_buckets[date_str].append({
            "id": photo_id,
            "time": time_str,
            "address": address,
        })

    groups = []
    for date_str in sorted(date_buckets.keys(), reverse=True):
        photos = sorted(date_buckets[date_str], key=lambda p: p["time"], reverse=True)
        # Derive location from most common city in addresses
        # Format is typically "Country, City, District" — use city (parts[1])
        cities = []
        for p in photos:
            parts = [s.strip() for s in p["address"].split(",") if s.strip()]
            if len(parts) >= 2:
                cities.append(parts[1])
        location = Counter(cities).most_common(1)[0][0] if cities else ""
        groups.append({
            "date": date_str,
            "location": location,
            "photos": photos,
        })
    return groups


library_groups = _build_library_groups(id2metadata)


# --------------- FastAPI App ---------------
app = FastAPI(title="ImageSeeker")


@app.get("/api/info")
async def info():
    return JSONResponse({
        "photoCount": len(id2path),
        "mockMode": ARGS.mock,
        "agent": ARGS.agent,
        "photoIds": list(id2path.keys()),
    })


@app.get("/api/library")
async def library(cursor: str = "", limit: int = 200):
    """Return photos grouped by date with cursor pagination."""
    # Find start index based on cursor (date string)
    start = 0
    if cursor:
        for i, g in enumerate(library_groups):
            if g["date"] <= cursor:
                start = i
                break
        else:
            start = len(library_groups)

    # Collect groups until we hit the photo limit
    result_groups = []
    photo_count = 0
    i = start
    while i < len(library_groups) and photo_count < limit:
        group = library_groups[i]
        result_groups.append(group)
        photo_count += len(group["photos"])
        i += 1

    next_cursor = library_groups[i]["date"] if i < len(library_groups) else None
    total = sum(len(g["photos"]) for g in library_groups)

    return JSONResponse({
        "groups": result_groups,
        "nextCursor": next_cursor,
        "totalPhotos": total,
    })


@app.get("/api/photos/{photo_id}")
async def serve_photo(photo_id: str):
    path = id2path.get(photo_id)
    if not path or not os.path.exists(path):
        return JSONResponse({"error": "Photo not found"}, status_code=404)

    ext = Path(path).suffix.lower()
    media_types = {
        ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
        ".png": "image/png", ".webp": "image/webp",
        ".gif": "image/gif", ".bmp": "image/bmp",
    }
    media_type = media_types.get(ext, "image/jpeg")
    return FileResponse(
        path,
        media_type=media_type,
        headers={"Cache-Control": "public, max-age=86400"},
    )


@app.post("/api/search")
async def search(request: Request):
    body = await request.json()
    query = body.get("query", "")
    settings = body.get("settings", {})

    if not query:
        return JSONResponse({"error": "Query is required"}, status_code=400)

    agent_model = settings.get("agent_model", ARGS.agent)
    max_turns = int(settings.get("max_turns", ARGS.max_turns))

    if ARGS.mock:
        from demo.mock import DEMO_QUERY
        query = DEMO_QUERY
        event_stream = mock_agent_stream(query, ARGS.image_dir, id2path, id2metadata)
    else:
        event_stream = _live_agent_stream(
            query, id2path, id2metadata, agent_model, max_turns, settings, request
        )

    async def sse_generator():
        turn_number = 0
        _turn_streaming = False  # whether we've started emitting deltas for the current turn

        def send(event_type: str, data: dict):
            return {"event": event_type, "data": json.dumps(data)}

        yield send("search_start", {"query": query, "totalPhotos": len(id2path)})

        async for stream_event in event_stream:
            mode, data = stream_event

            # ---- Token-level streaming from the assistant node ----
            if mode == "messages":
                msg_chunk, metadata = data
                if metadata.get("langgraph_node") != "assistant":
                    continue
                # Skip tool-call chunks (no text content)
                if getattr(msg_chunk, "tool_call_chunks", None):
                    continue
                # Check for reasoning_content (Qwen extended thinking) first,
                # then fall back to regular content
                additional_kwargs = getattr(msg_chunk, "additional_kwargs", {}) or {}
                chunk_text = additional_kwargs.get("reasoning_content") or extract_text_content(msg_chunk.content)
                if not chunk_text:
                    continue
                # Filter out system-prompt echoes (Gemini thinking models sometimes
                # repeat the system prompt verbatim in their first response chunk).
                if chunk_text in _SYSTEM_PROMPT or _SYSTEM_PROMPT in chunk_text:
                    continue
                if not _turn_streaming:
                    turn_number += 1
                    _turn_streaming = True
                yield send("reasoning_delta", {"text": chunk_text, "turnNumber": turn_number})
                continue

            # ---- Node-completion events ----
            if mode != "updates":
                continue

            for node_name, node_state in data.items():
                messages = node_state.get("messages", [])

                if node_name == "assistant":
                    had_streaming = _turn_streaming
                    _turn_streaming = False  # reset for next turn
                    for msg in messages:
                        text = extract_text_content(msg.content)
                        tool_calls = getattr(msg, "tool_calls", []) or []

                        if "The final answer is" in text and not tool_calls:
                            photo_ids = parse_final_answer_ids(text)
                            # Guard against false positives (e.g. model echoing system prompt)
                            if photo_ids and not any(pid in id2path for pid in photo_ids):
                                pass
                            else:
                                explanation = re.sub(
                                    r'The final answer is:\s*\[[^\]]*\]\.?', '', text
                                ).strip()
                                yield send("result", {
                                    "photoIds": photo_ids,
                                    "explanation": explanation,
                                })
                                continue

                        # No streaming happened for this turn (mock mode or non-streaming model):
                        # emit the full reasoning text as a single delta so the UI shows it.
                        if text and not had_streaming and "The final answer is" not in text:
                            turn_number += 1
                            yield send("reasoning_delta", {"text": text, "turnNumber": turn_number})

                        if tool_calls:
                            for tc in tool_calls:
                                tc_name = tc.get("name", "Tool") if isinstance(tc, dict) else getattr(tc, "name", "Tool")
                                tc_args = tc.get("args", {}) if isinstance(tc, dict) else getattr(tc, "args", {})
                                label = _build_tool_label(tc_name, tc_args)
                                yield send("tool_call", {
                                    "tool": tc_name,
                                    "args": tc_args,
                                    "label": label,
                                })

                elif node_name == "tools":
                    for msg in messages:
                        tool_name = getattr(msg, "name", "Tool")
                        raw_content = msg.content
                        content = raw_content if isinstance(raw_content, str) else (json.dumps(raw_content) if raw_content else "")
                        summary = _summarize_tool_result(tool_name, raw_content or content)

                        artifact = getattr(msg, "artifact", None)
                        photo_ids = []
                        scores = []
                        if artifact and isinstance(artifact, dict):
                            photo_ids = artifact.get("photos", [])

                        if tool_name == "ImageSearchTool" and content:
                            try:
                                parsed = json.loads(content)
                                scores = parsed.get("search_results", [])
                            except (json.JSONDecodeError, TypeError):
                                pass

                        is_error = summary.startswith("Error:")
                        yield send("tool_result", {
                            "tool": tool_name,
                            "summary": summary,
                            "isError": is_error,
                        })

                        if photo_ids:
                            context = "search" if tool_name == "ImageSearchTool" else "view"
                            if tool_name == "FilterMetadataTool":
                                context = "filter"
                            yield send("photos", {
                                "photoIds": photo_ids,
                                "scores": scores if scores else None,
                                "context": context,
                            })

        yield send("done", {})

    return EventSourceResponse(sse_generator())


async def _live_agent_stream(query, id2path, id2metadata, agent_model, max_turns, settings, request: Request):
    from src.agent.graph import build_graph
    from src.agent.runner import create_query_state
    from src.agent.tools.image_search_tool import setup_search_api_url

    retriever = settings.get("retriever_model", ARGS.retriever)
    if retriever:
        setup_search_api_url(retriever)

    memory_model = ARGS.memorymanager
    without = ARGS.without or []

    graph = build_graph(
        agent_model=agent_model,
        memory_model=memory_model,
        without=without,
    )

    trace_dir = tempfile.mkdtemp(prefix="imageseeker_trace_")
    state = create_query_state(
        user_id=ARGS.user_id,
        id2path=id2path,
        id2metadata=id2metadata,
        query=[{"type": "text", "content": query}],
        trace_dir=trace_dir,
        max_turns=max_turns,
        max_context_tokens=ARGS.max_context_tokens,
    )

    config = {"recursion_limit": 3000}
    async for event in graph.astream(state, config, stream_mode=["messages", "updates"]):
        if await request.is_disconnected():
            break
        yield event


# --------------- Serve Frontend Static Files ---------------
FRONTEND_DIST = os.path.join(DEMO_DIR, "frontend", "dist")

if os.path.exists(FRONTEND_DIST):
    @app.get("/")
    async def serve_index():
        return FileResponse(os.path.join(FRONTEND_DIST, "index.html"))

    app.mount("/", StaticFiles(directory=FRONTEND_DIST), name="frontend")
