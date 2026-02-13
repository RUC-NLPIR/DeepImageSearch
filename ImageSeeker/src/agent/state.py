from typing import TypedDict, Optional, Dict, Any, List, Annotated
import operator
from langgraph.graph.message import add_messages

from src.agent.utils import MultimodalQuery


# --------------- State ---------------
class AlbumState(TypedDict, total=False):
    # stored variables
    user_id: str
    id2path: Dict[str, str]
    id2metadata: Dict[str, Dict]
    trace_dir: str
    assistant_io_verbose: bool
    message_verbose: bool

    # user input
    query: MultimodalQuery

    # model output
    messages: Annotated[List[Any], add_messages]
    photo_subsets: Annotated[Dict[str, List[str]], operator.or_]
    turns: int
    max_turns: int
    max_context_tokens: int