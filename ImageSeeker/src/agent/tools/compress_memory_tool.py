"""
Compress Memory Tool
- Allows the agent to request memory compression when needed
- Input: None (no arguments required)
- Output: Confirmation message that compression will be performed
"""
from pydantic import BaseModel
from langchain_core.tools import BaseTool


# ------------------- Args Schema -------------------
class CompressMemoryToolArgs(BaseModel):
    pass  # No arguments needed


# ------------------- Tool -------------------
class CompressMemoryTool(BaseTool):
    name: str = "CompressMemoryTool"
    description: str = (
        "Request memory compression to reduce the conversation history length. Use this tool when you notice the conversation is getting long or when you want to summarize previous reasoning steps to free up context space. The system will automatically compress the memory after you call this tool."
    )

    args_schema: type = CompressMemoryToolArgs

    def _run(self) -> str:
        """
        Returns a confirmation message that compression will be performed.
        The actual compression happens in the manage_memory node.
        """
        return "Memory compression requested. The system will compress the conversation history."
