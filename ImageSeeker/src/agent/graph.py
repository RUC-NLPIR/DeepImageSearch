import json
import os
import asyncio
import traceback
import logging
from typing import Literal, Callable, Optional, List, Awaitable
from langgraph.graph import StateGraph, START, END
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, ToolMessage, RemoveMessage, BaseMessage
from langgraph.prebuilt import ToolNode
from langchain_core.messages import convert_to_openai_messages
from langchain_core.callbacks import BaseCallbackHandler
import copy
import textwrap

from src.agent.utils import query_id2url, inform_image_ids, _file_to_data_url, extract_text_content
from src.agent.tools import ImageSearchTool, ViewPhotosTool, GetMetadataTool, FilterMetadataTool, CompressMemoryTool, WebSearchTool
from src.agent.state import AlbumState
from src.agent.prompts import SYSTEM_PROMPT
from src.agent.models.model_factory import create_model

# Module-level logger
logger = logging.getLogger(__name__)

MAX_PHOTOS_PER_TURN = 20
MAX_PHOTOS_IN_TOTAL = 80


# --------------- Assistant Node ---------------
class InputSpyCallback(BaseCallbackHandler):
    """
    Safely intercepts and prints the input payload the llm directly sees without mutating the original objects.
    """
    def on_chat_model_start(self, serialized, messages, **kwargs):
        print("================== Input Payload ==================")
        
        # --- 1. DEEP COPY IMMEDIATELY ---
        messages_copy = copy.deepcopy(messages[0])
        
        # --- 2. Convert copy to OpenAI Format ---
        debug_payload = convert_to_openai_messages(messages_copy)
        
        # --- 3. Truncate Images (Safe mutation on the copy) ---
        for msg in debug_payload:
            if isinstance(msg.get("content"), list):
                for part in msg["content"]:
                    if isinstance(part, dict) and part.get("type") == "image_url":
                        url = part["image_url"]["url"]
                        part["image_url"]["url"] = f"{url[:50]}...[TRUNCATED]"

        # --- 4. Print Tools (from kwargs) ---
        params = kwargs.get("invocation_params", {})
        tools = params.get("tools", [])
        
        if tools:
            print("=== Tools ===")
            print(json.dumps(tools, indent=2))
            print()

        # --- 5. Print Safely Truncated Messages ---
        print("=== Messages ===")
        print(json.dumps(debug_payload, indent=2))
        print()


def create_assistant_node(llm: ChatOpenAI, system_prompt: str) -> Callable[[AlbumState], Awaitable[dict]]:
    """Factory function to create assistant node with bound LLM and system prompt."""
    async def assistant(state: AlbumState) -> dict:
        if not state.get("messages"):
            # Add instruction to inform llm of image ids
            query_with_ids = inform_image_ids(state["query"])
            parts = query_id2url(query_with_ids, state['id2path'])

            sys = SystemMessage(content=system_prompt)
            human = HumanMessage(content=parts)

            input_messages = [sys, human]
            output_messages = [sys, human] # Initialize history
        # subsequent turns
        else:
            input_messages = state["messages"]
            output_messages = []

        assistant_io = state.get("assistant_io_verbose")
        
        # Configure Runtime to print the input payload
        run_config = {}
        if assistant_io:
            run_config["callbacks"] = [InputSpyCallback()]

        # Invoke asynchronously (while printing the input payload)
        ai = await llm.ainvoke(input_messages, config=run_config)
        output_messages.append(ai)

        # print output message
        if assistant_io:
            print("================== Output Message ==================")
            print(f"Content: {extract_text_content(ai.content)}")
            if ai.tool_calls:
                print(f"Tool Calls: {json.dumps(ai.tool_calls, indent=2)}")
            
        return {
            "messages": output_messages
        }
    
    return assistant


def notify_stalled_agent(state: AlbumState) -> dict:
    """
    Invoked when the agent produces a text response that contains neither a tool_calls nor the final answer.
    """
    nudge_content = textwrap.dedent("""
    [SYSTEM ALERT: EXECUTION STALLED]
    Your previous response did not trigger a tool call, nor did it contain the required final answer format.
    
    **REQUIRED ACTION**:
    You are stuck in a thought loop. You must proceed by doing one of the following immediately:
    1. **Reason and Call a Tool**: If you need more information to solve the request.
    2. **Finalize**: If you have the answer, output it in the exact format "The final answer is: ["photo_id1", "photo_id2", ...].".
    
    Do not output empty thought fillers. Execute the next step.
    """).strip()

    return {
        "messages": [HumanMessage(content=nudge_content)]
    }


def route_from_agent(state: AlbumState) -> Literal["tools", "notify_stalled_agent", "__end__"]:
    msgs = state.get("messages", [])
    if not msgs:
        return "__end__"
    last = msgs[-1]
    
    # Check for tool calls
    tool_calls = getattr(last, "tool_calls", None)
    if not tool_calls:
        tool_calls = getattr(last, "additional_kwargs", {}).get("tool_calls", None)
    
    if tool_calls:
        return "tools"
    
    # Check if "The final answer is" is in the last AIMessage content
    content = extract_text_content(last.content) if hasattr(last, "content") else ""
    if "The final answer is" not in content:
        return "notify_stalled_agent"
    
    return "__end__"


# --------------- Tools Node ---------------
def create_tools_node(tools: List) -> Callable[[AlbumState], Awaitable[dict]]:
    """
    Creates a tools node that wraps ToolNode with error handling.
    If any tool call raises an error, it prints and returns error messages as ToolMessages so the agent can continue reasoning.
    """
    # Create the underlying ToolNode
    base_tools_node = ToolNode(tools, handle_tool_errors=False)
    
    async def tools_node_with_error_handling(state: AlbumState) -> dict:
        """
        Execute tool calls with error handling.
        """
        messages = state.get("messages", [])
        if not messages:
            return {"messages": []}
        
        # Get the last message which should be an AIMessage with tool_calls
        last_message = messages[-1]
        if not isinstance(last_message, AIMessage):
            return {"messages": []}
        
        tool_calls = getattr(last_message, "tool_calls", None)
        if not tool_calls:
            tool_calls = getattr(last_message, "additional_kwargs", {}).get("tool_calls", None)
        
        if not tool_calls:
            return {"messages": []}
        
        # Try to execute tools normally
        try:
            result = await base_tools_node.ainvoke(state)
            return result
        except Exception as e:
            error_messages = []
            for tool_call in tool_calls:
                # Extract tool call ID and name
                tool_call_id = tool_call.get("id") if isinstance(tool_call, dict) else getattr(tool_call, "id", None)
                tool_name = tool_call.get("name") if isinstance(tool_call, dict) else getattr(tool_call, "name", "unknown")
                
                # Create error message
                error_content = (
                    f"Error executing tool '{tool_name}': {type(e).__name__}: {str(e)}\n\n"
                    f"The tool execution failed. Please review the error and continue reasoning. You may need to try a different approach or check the tool parameters."
                )
                logger.error(f"Error executing tool '{tool_name}': {type(e).__name__}: {str(e)}")
                
                error_message = ToolMessage(
                    content=error_content,
                    tool_call_id=tool_call_id or "error",
                    name=tool_name
                )
                error_messages.append(error_message)
            
            return {"messages": error_messages}
    
    return tools_node_with_error_handling


# --------------- Load Tool Images Node --------------
def load_tool_images(state: AlbumState) -> dict:
    """
    description:
        1. get all tool calls with photos from the last AIMessage. Read 'artifact' from all ToolMessages after the last AIMessage. Expects artifact["photos"] to be a list of photo IDs.
        2. extract (tool name, tool args, photos) from each tool call
        3. concatenate all photos, and drop duplicates
        4. load all photos, and prepare the information of loaded photos and failed reports. Resolves paths using state["id2path"]. Limits total photos across all ToolMessages to MAX_PHOTOS_PER_TURN.
        5. send a HumanMessage with system notification, all tool information (tool name, tool args, photos, loaded photo ids, failed reports).
        6. one HumanMessage for one photo, with the textual part indicates the photo ID, and image block the only one photo.
    """
    messages = state["messages"]
    id2path = state.get("id2path", {})

    # Step 1: Find the last AIMessage index
    last_ai_message_idx = None
    for i in range(len(messages) - 1, -1, -1):
        if isinstance(messages[i], AIMessage):
            last_ai_message_idx = i
            break

    if last_ai_message_idx is None:
        return {"messages": []}

    last_ai_msg = messages[last_ai_message_idx]
    tool_calls = getattr(last_ai_msg, "tool_calls", [])
    
    if not tool_calls:
        return {"messages": []}

    # Step 1 & 2: Get all ToolMessages after the last AIMessage and extract tool information
    tool_info_list = []  # List of (tool_name, tool_args, photo_ids)
    
    for i in range(last_ai_message_idx + 1, len(messages)):
        if isinstance(messages[i], ToolMessage):
            tool_msg = messages[i]
            artifact = getattr(tool_msg, "artifact", None)
            
            if artifact and isinstance(artifact, dict) and artifact.get("photos"):
                tool_name = getattr(tool_msg, "name", "unknown")
                tool_call_id = getattr(tool_msg, "tool_call_id", None)
                photo_ids = artifact["photos"]
                
                # Find corresponding tool args from the AIMessage
                tool_args = {}
                for tc in tool_calls:
                    tc_id = tc.get("id") if isinstance(tc, dict) else getattr(tc, "id", None)
                    if tc_id == tool_call_id:
                        tool_args = tc.get("args") if isinstance(tc, dict) else getattr(tc, "args", {})
                        break
                
                tool_info_list.append((tool_name, tool_args, photo_ids))

    if not tool_info_list:
        return {"messages": []}

    # Step 3: Concatenate all photos and drop duplicates (preserve order)
    all_photo_ids = []
    seen = set()
    for _, _, photo_ids in tool_info_list:
        for pid in photo_ids:
            if pid not in seen:
                all_photo_ids.append(pid)
                seen.add(pid)

    # Step 4: Load all photos and prepare information
    loaded_photos = []  # List of (photo_id, data_url)
    failed_reports = {}
    
    for pid in all_photo_ids:
        # Check if we've reached the limit
        if len(loaded_photos) >= MAX_PHOTOS_PER_TURN:
            failed_reports.setdefault(f"Exceeding Photo limit each turn of {MAX_PHOTOS_PER_TURN}", []).append(pid)
            continue
            
        # Validate photo ID
        if pid not in id2path:
            failed_reports.setdefault("Invalid Photo IDs", []).append(pid)
            continue
        
        # Validate path exists
        path = id2path[pid]
        if not os.path.exists(path):
            failed_reports.setdefault("File Not Found", []).append(pid)
            continue
        
        # Try to load the image
        try:
            data_url = _file_to_data_url(path)
            loaded_photos.append((pid, data_url))
        except Exception as e:
            logger.error(f"Error processing image {path}: {e}")
            failed_reports.setdefault("Encoding Error", []).append(pid)

    # Step 5: Create a HumanMessage with system notification and all tool information
    human_messages = []
    
    # Build status text with all tool information
    instruction = (
        "[SYSTEM NOTIFICATION: TOOL OUTPUT RENDERING]\n"
        "The following images were returned by your tool calls.\n"
        "You are currently in the middle of a reasoning loop. Do not stop.\n"
        "(This is NOT a new user request. This is your tool observation data.)\n\n"
    )
    
    for tool_name, tool_args, photo_ids in tool_info_list:
        args_str = json.dumps(tool_args, ensure_ascii=False) if tool_args else "{}"
        tool_loaded_ids = [pid for pid, _ in loaded_photos if pid in photo_ids]
        len_tool_loaded_photos = len(tool_loaded_ids)
        tool_failed_reports = ""
        for key, value in failed_reports.items():
            tool_value = [pid for pid in value if pid in photo_ids]
            if tool_value:
                tool_failed_reports += f"  - {key}: {', '.join(map(str, tool_value))}\n"
        tool_info = (
            "---\n"
            "Tool Name: `{tool_name}`\n"
            "Tool Arguments: `{tool_args}`\n"
            "Successfully loaded {len_tool_loaded_photos} photo(s) (order preserved): {tool_loaded_ids}\n"
        )
        if tool_failed_reports:
            tool_info += "Failed to load photo IDs: \n{tool_failed_reports}"
        instruction += tool_info.format(tool_name=tool_name, tool_args=args_str, photo_ids=photo_ids, len_tool_loaded_photos=len_tool_loaded_photos, tool_loaded_ids=tool_loaded_ids, tool_failed_reports=tool_failed_reports)
    
    human_messages.append(HumanMessage(content=[{"type": "text", "text": instruction}]))

    # Step 6: Create one HumanMessage per photo
    for pid, data_url in loaded_photos:
        photo_content = [
            {"type": "text", "text": f"Photo ID: {pid}"},
            {
                "type": "image_url",
                "image_url": {
                    "url": data_url
                }
            }
        ]
        human_messages.append(HumanMessage(content=photo_content))

    return {"messages": human_messages}


# --------------- Compress History Node ---------------
def format_message(message: BaseMessage) -> str:
    """
    Format a message to a readable string.
    """
    # Extract type and content based on message type
    if isinstance(message, AIMessage):
        msg_type = "AIMessage"
        content = extract_text_content(message.content)
        # Include tool calls if present
        tool_calls = getattr(message, "tool_calls", None)
        if tool_calls:
            tool_calls_str = json.dumps(tool_calls, default=str)
            content = f"{content}\nTool Calls: {tool_calls_str}" if content else f"Tool Calls: {tool_calls_str}"
        
    elif isinstance(message, HumanMessage):
        msg_type = "HumanMessage"
        content = message.content
        if isinstance(content, list):
            # Convert list content to string representation
            content_parts = []
            for part in content:
                if isinstance(part, dict):
                    if part.get("type") == "text":
                        content_parts.append(part.get('text', part.get('content', '')))
                    elif part.get("type") == "image":
                        content_parts.append(f"[Image: {part.get('image', part.get('content', ''))}]")
                    elif part.get("type") == "image_url":
                        url = part.get('image_url', {}).get('url', '')
                        content_parts.append(f"[Image URL: {url[:50]}]")
                else:
                    content_parts.append(str(part))
            content = "\n".join(content_parts)
        else:
            content = str(content) if content else ""
        
    elif isinstance(message, SystemMessage):
        msg_type = "SystemMessage"
        content = str(message.content) if message.content else ""
        
    elif isinstance(message, ToolMessage):
        msg_type = "ToolMessage"
        tool_name = getattr(message, 'name', 'unknown')
        tool_content = str(message.content) if message.content else ""
        content = f"Tool: {tool_name}\nContent: {tool_content}"
        
    elif isinstance(message, RemoveMessage):
        msg_type = "RemoveMessage"
        content = str(getattr(message, 'id', ''))
        
    else:
        msg_type = type(message).__name__
        content = str(getattr(message, 'content', str(message)))
    
    # Format as string
    return f"--------------- {msg_type} ---------------\n{content}"


def create_compress_history_node(memory_llm: ChatOpenAI) -> Callable[[AlbumState], Awaitable[dict]]:
    """Factory function to create compress history node with bound memory LLM."""
    async def compress_history(state: AlbumState) -> dict:
        """
        Summarize history in the compression scope.
        Triggered by any of:
        - Agent calls CompressMemoryTool. then the compression scope is [2:]
        - Estimated token count exceeds max_context_tokens. then the compression scope is [2:last_ai_message_idx]
        - Image count exceeds MAX_PHOTOS_IN_TOTAL. then the compression scope is [2:last_ai_message_idx]
        
        Process:
        - keep the first two messages: system message and user query.
        - call memory llm: the input includes user query + compression scope.
        - remove the compression scope from the messages.
        - add the summarized message to the messages.
        """
        messages = state["messages"]
        messages_to_update = []
        
        # Find the last AIMessage index
        last_ai_message_idx = None
        for i in range(len(messages) - 1, -1, -1):
            if isinstance(messages[i], AIMessage):
                last_ai_message_idx = i
                break
        
        # ===== Determine if compression is needed and select compression scope =====
        triggered_by_agent = False
        triggered_by_token_limit = False
        compression_scope = []
        
        # Check 1: Did the agent call CompressMemoryTool?
        compress_tool_call_id = None
        if last_ai_message_idx is not None:
            last_ai_msg = messages[last_ai_message_idx]
            tool_calls = getattr(last_ai_msg, "tool_calls", None)
            if not tool_calls:
                tool_calls = getattr(last_ai_msg, "additional_kwargs", {}).get("tool_calls", None)
            if tool_calls:
                for tool_call in tool_calls:
                    # Handle both dict and object formats
                    tool_name = tool_call.get("name") if isinstance(tool_call, dict) else getattr(tool_call, "name", None)
                    if tool_name == "CompressMemoryTool":
                        triggered_by_agent = True
                        # Extract tool_call_id for ToolMessage response
                        compress_tool_call_id = tool_call.get("id") if isinstance(tool_call, dict) else getattr(tool_call, "id", None)
                        # Agent trigger: compression scope is [2:] (from index 2 to end)
                        compression_scope = messages[2:] if len(messages) >= 2 else []
                        break
        
        # Check 2: Does token count exceed threshold?
        estimated_tokens = None
        if not triggered_by_agent and last_ai_message_idx is not None:
            # Get total_tokens from the last AIMessage's usage_metadata
            last_ai_msg = messages[last_ai_message_idx]
            total_tokens = (getattr(last_ai_msg, "usage_metadata", None) or {}).get("total_tokens", None)
            if total_tokens is not None:
                # Add 10000 tokens buffer and compare to max_context_tokens
                estimated_tokens = total_tokens + 20000
                max_context_tokens = state.get("max_context_tokens", 128000)  # Default to 128000 if not set
                if estimated_tokens > max_context_tokens:
                    triggered_by_token_limit = True
                    # Token limit trigger: compression scope is [2:last_ai_message_idx]
                    if last_ai_message_idx >= 2:
                        compression_scope = messages[2:last_ai_message_idx]
                    else:
                        compression_scope = []
            else:
                logger.warning(f"No total_tokens found in message: {last_ai_msg.id}")
        
        # Check 3: Does image count exceed threshold?
        triggered_by_image_limit = False
        if not triggered_by_agent and not triggered_by_token_limit and last_ai_message_idx is not None:
            # Count total number of images in the history before the last AIMessage
            total_images = 0
            for i in range(2, last_ai_message_idx):  # Start from index 2 to skip system message and user query
                message = messages[i]
                # Check if message has content with image_url parts
                if hasattr(message, 'content') and isinstance(message.content, list):
                    for part in message.content:
                        if isinstance(part, dict) and part.get("type") == "image_url":
                            total_images += 1
            
            if total_images > MAX_PHOTOS_IN_TOTAL:
                triggered_by_image_limit = True
                # Image limit trigger: compression scope is [2:last_ai_message_idx]
                if last_ai_message_idx >= 2:
                    compression_scope = messages[2:last_ai_message_idx]
                else:
                    compression_scope = []
                # logger.info(f"Image count ({total_images}) exceeds MAX_PHOTOS_IN_TOTAL ({MAX_PHOTOS_IN_TOTAL}), triggering compression")
        
        # Perform compression if needed
        should_compress = triggered_by_agent or triggered_by_token_limit or triggered_by_image_limit
        if should_compress and compression_scope:
            max_context_tokens = state.get("max_context_tokens", 65536)
            
            # Keep the first two messages (system + user query)
            user_query = messages[1].content[0].get("text", "")
            
            # readable format
            formatted_messages = [format_message(msg) for i, msg in enumerate(compression_scope)]
            previous_history = "\n\n".join(formatted_messages).strip()
            
            # Call memory LLM to summarize
            manage_memory_system_prompt = textwrap.dedent("""
            You are a Memory Compression Assistant. You will be given the agent's full prior message history (including tool calls/results and intermediate reasoning). Your job is to compress that history into ONE replacement message containing THREE sections:
            1) Message Digest (micro-summaries for every message)
            2) Session Memory (milestones + durable lessons)
            3) Working Memory (what remains to do next)

            After you produce your output, the system will delete all prior messages and keep only your summary, so your output must be self-contained and faithful.

            NON-NEGOTIABLE RULES
            - Do not invent actions, tool calls, results, facts, or decisions not explicitly present in the history.
            - Preserve entities, constraints, and decisions exactly (names, dates, locations, IDs, thresholds, parameters, acceptance criteria).
            - Prefer verifiable phrasing: "The agent states…", "Tool result indicates…", "User requested…".
            - If key information is missing or ambiguous, write "Unknown / Not specified" rather than guessing.
            - Keep it compact, but do not omit anything that is necessary to continue the work correctly.

            OUTPUT FORMAT (required)

            1) Message Digest
            Summarize each message (user/assistant/tool) into 1-2 sentences.
            - Capture intent + action + outcome.
            - If a tool was called, include tool name, query/filters, and the top outcome.
            - If the message is purely planning/reasoning, record the decision and the next step it implies.
            - Use the following style:
                - Message 1 (User): ...
                - Message 2 (Assistant): ...
                - Message 3 (Tool: ImageSearch): ...

            2) Session Memory
            Produce a structured summary of durable information across the whole session. 
            - Identify major milestones, subgoal completions, and strategic decisions.
            - Retain only events that provide reusable experience or long-term value.
            - Exclude low-level execution details and transient observations.
            - Use the following style:
                - Overall Objective: The overarching task goal(s) and query analysis.
                - Key Decisions: Bulleted list of major milestones achieved and significant decisions made. Include rationale only when it affects future behavior.
                - Reusable Heuristics: Generalizable, actionable takeaways.

            3) Working Memory
            Provide a concise snapshot of the agent's current operational state for immediate continuation.
            - Use the following style:
                - Current Goal: The exact next objective the agent is pursuing.
                - Next Actions: A short, ordered checklist of what the agent should do next.
            """).strip()

            query_prompt = (
                "USER QUERY: \n{user_query}\n\n"
                "PREVIOUS HISTORY: \n{previous_history}"
            ).strip().format(user_query=user_query, previous_history=previous_history)

            # Build input for memory LLM
            memory_input = [SystemMessage(content=manage_memory_system_prompt), HumanMessage(content=query_prompt)]
            
            summary_response = await memory_llm.ainvoke(memory_input)
            # Create appropriate message type based on trigger source
            # - If triggered by agent tool call: ToolMessage (to respond to the tool call)
            # - If triggered automatically: HumanMessage (system notification)
            summary_content = f"[SYSTEM NOTIFICATION: MEMORY COMPRESSION OUTPUT]\n[Summary of previous reasoning history]: {extract_text_content(summary_response.content)}"
            
            if triggered_by_agent and compress_tool_call_id:
                # Respond to the agent's CompressMemoryTool call
                summary_message = ToolMessage(
                    content=summary_content,
                    tool_call_id=compress_tool_call_id
                )
            else:
                # Automatic compression - add as system notification
                summary_message = HumanMessage(content=summary_content)
            
            # Create RemoveMessage objects for messages in compression scope
            messages_to_remove = [RemoveMessage(id=msg.id) for msg in compression_scope]
            
            # Add removals and summary
            messages_to_update.extend(messages_to_remove)
            messages_to_update.append(summary_message)
        
        return {"messages": messages_to_update}
    
    return compress_history


# --------------- Check Turns Node ---------------
def check_turns(state: AlbumState) -> dict:
    """
    Increment turn counter and enforce turn limit.
    
    - Increment turns by 1
    - If turns == max_turns - 1: Add a HumanMessage warning the agent to give final answer
    - If turns >= max_turns: This will be handled by routing to end
    - Otherwise: Continue normally
    """
    # Get max_turns from state, default to 50 if not set
    max_turns = state.get("max_turns", 50)
    
    # Get current turns count, default to 0 if not set
    current_turns = state.get("turns", 0)
    
    # Increment turns by 1
    new_turns = current_turns + 1
    
    messages_to_add = []
    
    # If we're at max_turns - 1, warn the agent
    if new_turns == max_turns - 1:
        warning_message = HumanMessage(
            content="⚠️ WARNING: You have reached the maximum number of turns. You MUST provide your final answer now. Do not call any more tools."
        )
        messages_to_add.append(warning_message)
        logger.warning(f"Turn limit warning: {new_turns}/{max_turns} turns used")
    
    # If we've exceeded max_turns, the routing function will handle it
    if new_turns >= max_turns:
        logger.warning(f"Turn limit reached: {new_turns}/{max_turns} turns used, forcing finalization")
    
    # Return updated turns and any warning messages
    result = {"turns": new_turns}
    if messages_to_add:
        result["messages"] = messages_to_add
    
    return result


# --------------- Routing Strategy After Check Turns ---------------
def route_after_check_turns(state: AlbumState) -> Literal["assistant", "__end__"]:
    """
    Route after checking turns. If max_turns is reached, go to end.
    Otherwise, continue to assistant for the next turn.
    """
    # Get max_turns from state, default to 50 if not set
    max_turns = state.get("max_turns", 50)
    
    # Check if we've exceeded max_turns using state["turns"]
    current_turns = state.get("turns", 0)
    
    if current_turns >= max_turns:
        # Go to end if we've reached the limit
        return "__end__"
    
    # Otherwise, continue to assistant
    return "assistant"


# --------------- Build Graph ---------------
def build_graph(
    agent_model: str = "openai/gpt-4o",
    memory_model: str = "openai/gpt-4o-mini",
    without: List[str] = [],
    system_prompt: Optional[str] = None
):
    """
    Constructs and compiles the AlbumAgent graph.
    
    Args:
        agent_model: Model identifier for the main agent
        memory_model: Model identifier for memory management
        without: List of tools/memory features to exclude
        system_prompt: Optional custom system prompt. If None, uses default SYSTEM_PROMPT
    """
    # --------------- Prepare Nodes ---------------
    # Create tool mapping: tool name -> tool instance
    disable_explicit_memory = "explicit_memory" in without
    tool_mapping = {
        "image_search": ImageSearchTool(disable_explicit_memory=disable_explicit_memory),
        "view_photos": ViewPhotosTool(),
        "get_metadata": GetMetadataTool(),
        "filter_metadata": FilterMetadataTool(disable_explicit_memory=disable_explicit_memory),
        "web_search": WebSearchTool(),
    }
    
    # Build tools list, excluding specified tools
    tools = []
    for tool_name, tool_instance in tool_mapping.items():
        if tool_name not in without:
            tools.append(tool_instance)
    
    # Include CompressMemoryTool only if compress_memory is not excluded
    if "compress_memory" not in without:
        tools.append(CompressMemoryTool())
    
    # Create tools node with error handling
    tools_node = create_tools_node(tools)

    # Create main agent model
    llm = create_model(agent_model)
    llm_with_tools = llm.bind_tools(tools)
    prompt_to_use = system_prompt if system_prompt is not None else SYSTEM_PROMPT
    assistant_node = create_assistant_node(llm_with_tools, prompt_to_use)
    
    # Create memory management model (only if memory compression is enabled)
    memory_llm = None
    compress_history_node = None
    if "compress_memory" not in without:
        memory_llm = create_model(memory_model)
        compress_history_node = create_compress_history_node(memory_llm)
    
    # --------------- Build State Graph ---------------
    builder = StateGraph[AlbumState, None, AlbumState, AlbumState](AlbumState)

    # Add Nodes
    builder.add_node("assistant", assistant_node)
    builder.add_node("notify_stalled_agent", notify_stalled_agent)
    builder.add_node("tools", tools_node)
    builder.add_node("load_tool_images", load_tool_images)
    builder.add_node("check_turns", check_turns)
    
    # Add memory-related nodes only if compress_memory is not excluded
    if "compress_memory" not in without:
        builder.add_node("compress_history", compress_history_node)

    # Add Edges
    builder.add_edge(START, "assistant")
    builder.add_conditional_edges("assistant", route_from_agent, {
        "tools": "tools",
        "notify_stalled_agent": "notify_stalled_agent",
        "__end__": END,
    })
    builder.add_edge("tools", "load_tool_images") 

    # Configure edges based on whether memory compression is enabled
    if "compress_memory" not in without:
        builder.add_edge("notify_stalled_agent", "compress_history")
        builder.add_edge("load_tool_images", "compress_history")
        builder.add_edge("compress_history", "check_turns")
    else:
        builder.add_edge("notify_stalled_agent", "check_turns")
        builder.add_edge("load_tool_images", "check_turns")

    builder.add_conditional_edges("check_turns", route_after_check_turns, {
            "assistant": "assistant",
            "__end__": END,
        })

    # --------------- Compile and Return ---------------
    graph = builder.compile()

    return graph
