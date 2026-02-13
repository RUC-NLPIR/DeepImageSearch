"""
View Photos Tool
- Inject photos into the context of the agent
- Input:
  - photos: List[str]: a list of photo ids
- Artifact:
  - photos: List[str]: a list of photo IDs.
"""
from typing import List, Dict, Tuple, Any
from pydantic import BaseModel, Field
from langchain_core.tools import BaseTool


# ------------------- Args Schema -------------------
class ViewPhotosToolArgs(BaseModel):
    photos: List[str] = Field(..., description="Photo IDs to load for visual inspection. Provide 1-20 IDs.")


# ------------------- Tool -------------------
class ViewPhotosTool(BaseTool):
    name: str = "ViewPhotosTool"
    description: str = (
        "Load specific photos by ID for visual inspection.\n\n"

        "RULES:\n"
        "- Max 20 photo IDs per call.\n"
        "- When many candidates exist, select the most informative or diverse IDs (e.g., top-ranked, different scenes, different times/locations)."
    )

    args_schema: type = ViewPhotosToolArgs
    response_format: str = "content_and_artifact"

    def _run(
        self,
        photos: List[str]
    ) -> Tuple[str, Dict[str, Any]]:
        artifact = {
            "photos": photos
        }
        return "", artifact
