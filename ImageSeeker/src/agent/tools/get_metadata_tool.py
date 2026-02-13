"""
Get Metadata Tool
- Get metadata for a list of photo ids
- Input:
  - photos: List[str]: a list of image ids
  - fields: List[str]: a list of selected fields from all available fields. Default as all available fields.
- Output:
  - results: List[MetadataResult]: a list of metadata results for every photo.
    - photo: str: the photo id.
    - exist: bool: whether the photo exists.
    - metadata: Metadata: the metadata for the photo.
      - time: str: the time of the photo, in the format of "YYYY-MM-DD HH:MM:SS"
      - address: str: the address of the photo
"""
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field
from typing import Annotated
from langgraph.prebuilt import InjectedState
from langchain.tools import BaseTool


# ------------------- Args Schema -------------------
class Metadata(BaseModel):
    time: str = Field("", description="The time of the photo, in the format of 'YYYY-MM-DD HH:MM:SS'")
    address: str = Field("", description="The address of the photo")


class GetMetadataToolArgs(BaseModel):
    photos: List[str] = Field([], description="List of photo ids to look up.")
    fields: Optional[List[str]] = Field(
        None,
        description=(
            "Subset of metadata fields to return. Defaults to all available fields.\n"
            "Available fields: ['time', 'address']"
        ),
    )

    # these args will be injected automatically and will be hidden from the agent
    id2metadata: Annotated[Dict[str, Dict[str, Any]], InjectedState("id2metadata")]


class MetadataResult(BaseModel):
    photo: str = Field(description="The photo id.")
    exist: bool = Field(description="Whether the photo exists.")
    metadata: Metadata = Field(description="The metadata for the photo.")


class GetMetadataToolResponse(BaseModel):
    results: List[MetadataResult] = Field([], description="A list of metadata results for every photo.")


# ------------------- Tool -------------------
class GetMetadataTool(BaseTool):
    name: str = "GetMetadataTool"
    description: str = (
        "Retrieve metadata (time/address) for specific photo IDs.\n\n"
        
        "OUTPUT: \n"
        "- 'results': A list of metadata results for every photo.\n"
        "  - 'photo': the photo id.\n"
        "  - 'exist': whether the photo exists.\n"
        "  - 'metadata': the metadata for the photo."
    )
    args_schema: type = GetMetadataToolArgs
    response_format: type = GetMetadataToolResponse

    def _run(
        self,
        photos: List[str],
        fields: Optional[List[str]] = None,
        *,
        id2metadata: Annotated[Dict[str, Dict[str, Any]], InjectedState("id2metadata")],
    ) -> GetMetadataToolResponse:
        results = []
        
        # Get all available fields from the Metadata model
        all_fields = set[str](Metadata.model_fields.keys())
        
        # Determine which fields to return (default to all if not specified)
        fields_to_return = set[str](fields) if fields else all_fields
        
        for photo_id in photos:
            # Check if photo exists in metadata
            if photo_id not in id2metadata:
                results.append(
                    MetadataResult(
                        photo=photo_id,
                        exist=False,
                        metadata=Metadata()
                    )
                )
                continue
            
            # Photo exists - extract metadata
            raw_metadata = id2metadata[photo_id]
            
            field_mapping = {
                'time': raw_metadata.get('taken_time', ''),
                'address': raw_metadata.get('address', ''),
            }

            # Only include requested fields in the metadata object
            metadata_dict = {}
            for field in fields_to_return:
                if field in field_mapping:
                    metadata_dict[field] = field_mapping[field]
            metadata = Metadata(**metadata_dict)
            
            # Create result
            results.append(
                MetadataResult(
                    photo=photo_id,
                    exist=True,
                    metadata=metadata
                )
            )
        
        return GetMetadataToolResponse(results=results)
