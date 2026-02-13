from typing import Dict, Any, Optional, TextIO
from langgraph.graph.state import CompiledStateGraph
import json
import os
import datetime
import asyncio
import logging
from langchain_core.messages import BaseMessage, SystemMessage, HumanMessage, ToolMessage, AIMessage

from src.agent.utils import MultimodalQuery
from src.agent.state import AlbumState
from src.agent.graph import format_message

# Module-level logger
logger = logging.getLogger(__name__)


def create_query_state(
    user_id: str,
    id2path: Dict[str, str],
    id2metadata: Dict[str, Any],
    query: MultimodalQuery,
    trace_dir: str,
    assistant_io_verbose: bool = False,
    message_verbose: bool = False,
    max_turns: int = 50,
    max_context_tokens: int = 128000,
) -> AlbumState:
    # Ensure the trace directory exists
    os.makedirs(trace_dir, exist_ok=True)
    state: AlbumState = {
        "user_id": user_id,
        "id2path": id2path,
        "id2metadata": id2metadata,
        "trace_dir": trace_dir,
        "assistant_io_verbose": assistant_io_verbose,
        "message_verbose": message_verbose,
        "query": query,
        "photo_subsets": {},
        "messages": [],
        "turns": 0,
        "max_turns": max_turns,
        "max_context_tokens": max_context_tokens,
    }
    return state


def run_query(
        graph: CompiledStateGraph,
        state: AlbumState,
    ) -> Dict[str, Any]:
    """
    Execute a query on the graph with the provided state.
    """
    # Extract parameters from state
    trace_dir = state["trace_dir"]
    message_verbose = state.get("message_verbose", False)
    config = {"recursion_limit": 3000}

    # set log file
    log_filepath = os.path.join(trace_dir, "agent_trace.jsonl")
    logger.info(f"📄 Running agent trace: {log_filepath}")

    # Open file in write mode to start fresh, but keep open for real-time writing
    log_file = open(log_filepath, "w", encoding="utf-8")
    try:
        printed_message_ids = set()
        accumulated_state = state.copy()
        # Stream events
        for event in graph.stream(state, config=config):
            for node_name, node_state in event.items():
                node_state_list = [node_state] if not isinstance(node_state, list) else node_state
                for node_state in node_state_list:
                    if "messages" in node_state:
                        new_messages = node_state["messages"]
                        for msg in new_messages:
                            msg_id = id(msg)
                            if msg_id not in printed_message_ids:
                                output_message(msg, log_file=log_file, verbose=message_verbose)
                                printed_message_ids.add(msg_id)
                        # Accumulate messages logic (unchanged)
                        current_messages = accumulated_state.get("messages", [])
                        existing_msg_ids = {id(m) for m in current_messages}
                        for msg in new_messages:
                            if id(msg) not in existing_msg_ids:
                                current_messages.append(msg)
                        accumulated_state["messages"] = current_messages
                    # Update other state fields
                    for key, value in node_state.items():
                        if key != "messages":
                            accumulated_state[key] = value
    finally:
        log_file.close()
    logger.info(f"✅ Completed agent trace: {log_filepath}")
    return accumulated_state


async def arun_query(
        graph: CompiledStateGraph,
        state: AlbumState,
    ) -> Dict[str, Any]:
    # Extract parameters from state
    trace_dir = state["trace_dir"]
    message_verbose = state.get("message_verbose", False)
    config = {"recursion_limit": 3000}

    # set log file
    log_filepath = os.path.join(trace_dir, "agent_trace.jsonl")
    logger.info(f"📄 Running agent trace: {log_filepath}")

    # Open file in write mode to start fresh, but keep open for real-time writing
    log_file = open(log_filepath, "w", encoding="utf-8")
    try:
        printed_message_ids = set()
        accumulated_state = state.copy()
        # Stream events asynchronously
        async for event in graph.astream(state, config=config):
            for node_name, node_state in event.items():
                node_state_list = [node_state] if not isinstance(node_state, list) else node_state
                for node_state in node_state_list:
                    if "messages" in node_state:
                        new_messages = node_state["messages"]
                        for msg in new_messages:
                            msg_id = id(msg)
                            if msg_id not in printed_message_ids:
                                # Use asyncio.to_thread for thread-safe file writing
                                await asyncio.to_thread(output_message, msg, log_file=log_file, verbose=message_verbose)
                                printed_message_ids.add(msg_id)
                        # Accumulate messages logic (unchanged)
                        current_messages = accumulated_state.get("messages", [])
                        existing_msg_ids = {id(m) for m in current_messages}
                        for msg in new_messages:
                            if id(msg) not in existing_msg_ids:
                                current_messages.append(msg)
                        accumulated_state["messages"] = current_messages
                    # Update other state fields
                    for key, value in node_state.items():
                        if key != "messages":
                            accumulated_state[key] = value
    finally:
        log_file.close()
    logger.info(f"✅ Completed agent trace: {log_filepath}")
    return accumulated_state


def output_message(message: BaseMessage, log_file: Optional[TextIO] = None, verbose: bool = False):
    """
    if there is "image_url" in message, keep only the first 50 characters of the url.
    if log_file is not None, save raw message dict to JSONL file.
    if verbose is True, print message to terminal.
    """    
    # Convert message to dict
    try:
        message_dict = message.model_dump()
    except AttributeError:
        message_dict = message.dict()

    # Truncate image_url if present
    if isinstance(message_dict.get("content"), list):
        for part in message_dict["content"]:
            if isinstance(part, dict) and part.get("type") == "image_url":
                url = part.get("image_url", {}).get("url", "")
                if len(url) > 50:
                    part["image_url"]["url"] = url[:50] + "...[TRUNCATED]"

    # Write to log file if provided
    if log_file:
        log_file.write(json.dumps(message_dict, ensure_ascii=False, default=str) + "\n")
        log_file.flush()
    
    # Print to terminal if verbose
    if verbose:
        print(format_message(message))
    return
