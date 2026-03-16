"""
Mock data generator for ImageSeeker Web Demo.
Simulates graph.astream() output format for UI development without external services.

Replays a fully scripted 5-turn agent demo covering all 4 tools:
  ImageSearch → GetMetadata → FilterMetadata → ViewPhotos → final answer.
All reasoning text, photo IDs, scores, and results are hardcoded from a verified
visual inspection of DISBench user 31058815@N00.
"""

import asyncio
import glob
import json
import os
from pathlib import Path
from typing import AsyncGenerator, Dict, List, Tuple

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage


# ==================== Hardcoded demo scenario ====================

DEMO_QUERY = "Find photos taken during golden hour in the Southern Hemisphere, but not at beaches"

# Search results: mix of golden hour, Northern Hemisphere, beach, and overcast photos
DEMO_SEARCH_RESULTS = [
    ("6619158711", 0.4012), ("6619158515", 0.3945), ("4513730356", 0.3871),
    ("6619158617", 0.3798), ("6045617898", 0.3685), ("5871601125", 0.3633),
    ("7483061686", 0.3558), ("6926893492", 0.3512), ("6817987238", 0.3487),
    ("7483044290", 0.3442), ("6025299486", 0.3413), ("4513088229", 0.3381),
    ("4513081281", 0.3363), ("5872162312", 0.3349), ("7483060980", 0.3331),
    ("6854888491", 0.3301), ("4513721206", 0.3287), ("6032046860", 0.3265),
    ("6025299714", 0.3243), ("7457867974", 0.3221),
]

DEMO_METADATA_IDS = [pid for pid, _ in DEMO_SEARCH_RESULTS]

# Filter expression: Southern Hemisphere countries via match_address()
DEMO_FILTER_EXPR = (
    "match_address(address, 'Australia') or match_address(address, 'New Zealand') "
    "or match_address(address, 'Brazil') or match_address(address, 'French Polynesia') "
    "or match_address(address, 'Fiji')"
)

# 17 pass — removes 6926893492 (Colorado), 4513081281 (Zermatt), 4513721206 (Zermatt)
DEMO_FILTER_PASS = [
    "6619158711", "6619158515", "4513730356", "6619158617",
    "6045617898", "5871601125", "7483061686", "6817987238",
    "7483044290", "6025299486", "4513088229", "5872162312",
    "7483060980", "6854888491", "6032046860", "6025299714",
    "7457867974",
]

# Agent picks 8 most promising for visual inspection
DEMO_VIEW_IDS = [
    "6619158515", "6619158617", "6619158711", "4513730356",
    "6045617898", "5871601125", "6817987238", "5872162312",
]

# Only 4 photos genuinely show golden hour light AND are not beaches
DEMO_FINAL_ANSWER = [
    "6619158515", "6619158617", "6619158711", "4513730356",
]


def scan_images(image_dir: str) -> Tuple[Dict[str, str], Dict[str, dict]]:
    """
    Scan image directory and build id2path and id2metadata mappings.
    Returns (id2path, id2metadata) using filenames (without extension) as photo IDs.
    Only generates minimal fallback metadata — real metadata should come from JSONL.
    """
    id2path = {}
    id2metadata = {}

    extensions = ("*.jpg", "*.jpeg", "*.png", "*.webp", "*.bmp", "*.gif")
    image_files = []
    for ext in extensions:
        image_files.extend(glob.glob(os.path.join(image_dir, ext)))
        image_files.extend(glob.glob(os.path.join(image_dir, ext.upper())))

    for filepath in sorted(set(image_files)):
        photo_id = Path(filepath).stem
        id2path[photo_id] = filepath
        id2metadata[photo_id] = {}

    return id2path, id2metadata


def _make_load_messages(ids: List[str], id2path: Dict[str, str], tool_name: str, tool_args_str: str) -> list:
    """Build the SYSTEM NOTIFICATION + image load messages for a tool call."""
    notification_text = (
        "[SYSTEM NOTIFICATION: TOOL OUTPUT RENDERING]\n"
        "The following images were returned by your tool calls.\n\n"
        "---\n"
        f"Tool Name: `{tool_name}`\n"
        f"Tool Arguments: `{tool_args_str}`\n"
        f"Successfully loaded {len(ids)} photo(s) (order preserved): {ids}\n"
    )
    messages = [HumanMessage(content=[{"type": "text", "text": notification_text}])]
    for pid in ids:
        if pid in id2path:
            messages.append(HumanMessage(content=[
                {"type": "text", "text": f"Photo ID: {pid}"},
                {"type": "image_url", "image_url": {"url": f"file://{id2path[pid]}"}},
            ]))
    return messages


async def mock_agent_stream(
    query: str,
    image_dir: str,
    id2path: Dict[str, str],
    id2metadata: Dict[str, dict] | None = None,
) -> AsyncGenerator[tuple, None]:
    """
    Replay a fully scripted 5-turn agent demo:
      Turn 1: Reasoning + ImageSearchTool
      Turn 2: Reasoning + GetMetadataTool
      Turn 3: Reasoning + FilterMetadataTool
      Turn 4: Reasoning + ViewPhotosTool
      Turn 5: Final reasoning + answer
    """
    id2metadata = id2metadata or {}

    def upd(node_state: dict):
        return ("updates", node_state)

    all_ids = list(id2path.keys())
    if not all_ids:
        yield upd({"assistant": {"messages": [
            AIMessage(
                content="No images found in the directory. The final answer is: [].",
                tool_calls=[],
            )
        ]}})
        return

    # ==================== Turn 1: Reasoning + ImageSearchTool ====================
    search_call_id = "mock_call_search_001"

    yield upd({"assistant": {"messages": [
        AIMessage(
            content=(
                "This is a multi-constraint query. Let me break it down:\n\n"
                "1. **Golden hour** — warm, low-angle sunlight typically within ~30 minutes "
                "of sunrise or sunset. I should look for photos with warm orange/amber tones "
                "and long shadows.\n"
                "2. **Southern Hemisphere** — Australia, New Zealand, South America, southern "
                "Pacific islands, parts of Africa. I'll verify via metadata addresses.\n"
                "3. **Not at beaches** — I must exclude coastal sand/surf scenes, even if "
                "they have beautiful golden hour light.\n\n"
                "Let me start with a semantic search for golden hour scenes."
            ),
            tool_calls=[{
                "id": search_call_id,
                "name": "ImageSearchTool",
                "args": {"text": "golden hour sunset warm orange light landscape", "top_k": 20},
            }],
        )
    ]}})
    await asyncio.sleep(2.0)

    yield upd({"tools": {"messages": [
        ToolMessage(
            content=json.dumps({"search_results": DEMO_SEARCH_RESULTS}),
            artifact={"photos": [pid for pid, _ in DEMO_SEARCH_RESULTS]},
            tool_call_id=search_call_id,
            name="ImageSearchTool",
        )
    ]}})
    await asyncio.sleep(0.8)

    loaded_ids = [pid for pid, _ in DEMO_SEARCH_RESULTS]
    yield upd({"load_tool_images": {"messages": _make_load_messages(
        loaded_ids, id2path, "ImageSearchTool",
        json.dumps({"text": "golden hour sunset warm orange light landscape", "top_k": 20}),
    )}})
    await asyncio.sleep(2.5)

    yield upd({"check_turns": {"turns": 1}})
    await asyncio.sleep(0.3)

    # ==================== Turn 2: Reasoning + GetMetadataTool ====================
    metadata_call_id = "mock_call_metadata_002"

    yield upd({"assistant": {"messages": [
        AIMessage(
            content=(
                "Good, I have 20 candidates. Quick visual scan:\n\n"
                "- **6619158711** — vast desert landscape with deep orange sunset sky. "
                "Classic golden hour.\n"
                "- **6619158515** — Uluru/Ayers Rock bathed in warm golden light. "
                "Excellent candidate.\n"
                "- **4513730356** — mountain silhouette with orange/pink sunset clouds, "
                "looks like Rio de Janeiro.\n"
                "- **6619158617** — couple portrait with warm golden light on their faces, "
                "desert background.\n"
                "- **6045617898** — pier with dramatic sunset behind mountain peak, but this "
                "is over a lagoon — possibly beach-adjacent.\n"
                "- **5871601125** — coastal rock formations with warm morning light. Beautiful "
                "but looks like a beach.\n"
                "- **6926893492** — snowy mountain scene. Could be Northern Hemisphere.\n\n"
                "I need metadata to confirm which photos are in the Southern Hemisphere."
            ),
            tool_calls=[{
                "id": metadata_call_id,
                "name": "GetMetadataTool",
                "args": {"photos": DEMO_METADATA_IDS, "fields": ["time", "address"]},
            }],
        )
    ]}})
    await asyncio.sleep(2.5)

    metadata_results = []
    for pid in DEMO_METADATA_IDS:
        meta = id2metadata.get(pid, {})
        metadata_results.append({
            "photo": pid,
            "exist": True,
            "metadata": {
                "time": meta.get("taken_time", "unknown"),
                "address": meta.get("address", "unknown"),
            },
        })

    yield upd({"tools": {"messages": [
        ToolMessage(
            content=json.dumps({"results": metadata_results}),
            tool_call_id=metadata_call_id,
            name="GetMetadataTool",
        )
    ]}})
    await asyncio.sleep(1.5)

    yield upd({"load_tool_images": {"messages": []}})
    await asyncio.sleep(0.3)

    yield upd({"check_turns": {"turns": 2}})
    await asyncio.sleep(0.3)

    # ==================== Turn 3: Reasoning + FilterMetadataTool ====================
    filter_call_id = "mock_call_filter_003"

    yield upd({"assistant": {"messages": [
        AIMessage(
            content=(
                "Now I can cross-reference the metadata. Key findings:\n\n"
                "**Northern Hemisphere — must exclude:**\n"
                "- **6926893492**: Tigiwon Road, Eagle County, **Colorado, United States**. "
                "This is the snowy mountain — confirmed Northern Hemisphere.\n"
                "- **4513081281**: Riffelberg Trail, **Zermatt, Switzerland**. "
                "Beautiful alpine scenery, but clearly Northern Hemisphere.\n"
                "- **4513721206**: Sunneggastrasse, also **Zermatt, Switzerland**. "
                "Same trip, same exclusion.\n\n"
                "**Southern Hemisphere locations found:**\n"
                "- Petermann, Northern Territory, **Australia** (Uluru area)\n"
                "- Otago & West Coast, **New Zealand**\n"
                "- Urca, Rio de Janeiro, **Brazil**\n"
                "- Windward/Leeward Islands, **French Polynesia** (Tahiti, Bora Bora)\n"
                "- Nadi, **Fiji**\n"
                "- Cradle Mountain, Tasmania, **Australia**\n\n"
                "Let me filter to keep only Southern Hemisphere photos."
            ),
            tool_calls=[{
                "id": filter_call_id,
                "name": "FilterMetadataTool",
                "args": {
                    "expression": DEMO_FILTER_EXPR,
                },
            }],
        )
    ]}})
    await asyncio.sleep(2.0)

    yield upd({"tools": {"messages": [
        ToolMessage(
            content=json.dumps({
                "total_matches": len(DEMO_FILTER_PASS),
                "num_photos": len(DEMO_FILTER_PASS),
                "photos": DEMO_FILTER_PASS,
            }),
            artifact={"photos": DEMO_FILTER_PASS},
            tool_call_id=filter_call_id,
            name="FilterMetadataTool",
        )
    ]}})
    await asyncio.sleep(1.0)

    yield upd({"load_tool_images": {"messages": []}})
    await asyncio.sleep(0.3)

    yield upd({"check_turns": {"turns": 3}})
    await asyncio.sleep(0.3)

    # ==================== Turn 4: Reasoning + ViewPhotosTool ====================
    view_call_id = "mock_call_view_004"

    yield upd({"assistant": {"messages": [
        AIMessage(
            content=(
                "The filter removed 3 Northern Hemisphere photos, leaving 17 candidates. "
                "Now I need to visually confirm two things:\n"
                "1. **Golden hour lighting** — many photos taken during sunset hours may "
                "not actually show warm golden light (overcast, indoor, night scenes).\n"
                "2. **Not at beaches** — some Southern Hemisphere photos may be coastal.\n\n"
                "Let me inspect the 8 most promising candidates closely."
            ),
            tool_calls=[{
                "id": view_call_id,
                "name": "ViewPhotosTool",
                "args": {"photos": DEMO_VIEW_IDS},
            }],
        )
    ]}})
    await asyncio.sleep(1.5)

    yield upd({"tools": {"messages": [
        ToolMessage(
            content="",
            artifact={"photos": DEMO_VIEW_IDS},
            tool_call_id=view_call_id,
            name="ViewPhotosTool",
        )
    ]}})
    await asyncio.sleep(0.8)

    yield upd({"load_tool_images": {"messages": _make_load_messages(
        DEMO_VIEW_IDS, id2path, "ViewPhotosTool",
        json.dumps({"photos": DEMO_VIEW_IDS}),
    )}})
    await asyncio.sleep(2.0)

    yield upd({"check_turns": {"turns": 4}})
    await asyncio.sleep(0.3)

    # ==================== Turn 5: Final Answer ====================
    await asyncio.sleep(1.0)
    final_ids_str = json.dumps(DEMO_FINAL_ANSWER)

    yield upd({"assistant": {"messages": [
        AIMessage(
            content=(
                "After careful visual inspection, I'm eliminating 4 of the 8 candidates:\n\n"
                "**Eliminated:**\n"
                "- **6045617898** (Bora Bora, 17:58) — stunning sunset sky, but the photo "
                "shows a pier extending over a turquoise lagoon. This is a beach/lagoon scene.\n"
                "- **5871601125** (Twelve Apostles, 07:33) — beautiful warm sunrise light on "
                "the rock formations, but the scene is clearly a beach with sand and surf.\n"
                "- **6817987238** (Queenstown, 16:37) — lake and mountain panorama, but the "
                "sky is overcast and grey. No golden hour light visible.\n"
                "- **5872162312** (Melbourne, 18:36) — bridge with crowd and faintly pink sky, "
                "but the golden hour effect is minimal.\n\n"
                "**Final selection — 4 photos with genuine golden hour light, in the "
                "Southern Hemisphere, not at beaches:**\n\n"
                "**Australia — Uluru / Petermann, Northern Territory (3 photos):**\n"
                "- **6619158515** (18:36) — Uluru/Ayers Rock glowing in warm golden-orange "
                "light with red desert scrubland in the foreground. Iconic golden hour.\n"
                "- **6619158617** (18:47) — couple portrait with warm golden sunlight illuminating "
                "their faces, Uluru visible in the background. Classic golden hour portrait.\n"
                "- **6619158711** (19:03) — deep orange sunset sky over the outback silhouette. "
                "Dramatic golden hour finale.\n\n"
                "**Brazil — Rio de Janeiro (1 photo):**\n"
                "- **4513730356** (16:54) — Corcovado mountain with Christ the Redeemer statue "
                "silhouetted against vivid orange and pink sunset clouds, viewed from Urca Trail. "
                "Mountain overlook, not a beach.\n\n"
                f"The final answer is: {final_ids_str}."
            ),
            tool_calls=[],
        )
    ]}})
