#!/usr/bin/env python3
"""
Unified External API Client

Encapsulates all external API interaction logic, including:
- Multimodal input processing (text, image paths, image URLs)
- Request construction and sending
- Response parsing
- Vector normalization
"""

import asyncio
import base64
import logging
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
from PIL import Image
import io
import os
import numpy as np
import aiohttp

from .auth import APIAuthenticator, ApiAuthConfig

logger = logging.getLogger(__name__)


class ExternalApiClient:
    """External API client, unified handling of multimodal encoding"""
    
    def __init__(self, config: ApiAuthConfig, 
                 max_pixels: int = 36000000,
                 max_file_size_mb: float = 10.0):
        """
        Initialize client
        
        Args:
            config: API authentication configuration
            max_pixels: Maximum pixel limit
            max_file_size_mb: Maximum file size limit (MB)
        """
        self.authenticator = APIAuthenticator(config)
        self.config = config
        self.max_pixels = max_pixels
        self.max_file_size_mb = max_file_size_mb
    
    def _get_image_format(self, image_path: str) -> str:
        """Get image format"""
        try:
            with Image.open(image_path) as img:
                format_name = img.format.lower()
                if format_name in ['jpeg', 'png', 'webp']:
                    return format_name
                return 'jpeg'
        except Exception as e:
            logger.warning(f"Unable to detect image format {image_path}: {e}")
            ext = os.path.splitext(image_path)[1].lower()
            if ext in ['.jpg', '.jpeg']:
                return 'jpeg'
            elif ext == '.png':
                return 'png'
            elif ext == '.webp':
                return 'webp'
            return 'jpeg'
    
    def _process_image_data(self, image_data: bytes) -> bytes:
        """
        Unified processing of image binary data: scaling, compression
        
        Args:
            image_data: Image binary data
            
        Returns:
            Processed image byte data
        """
        try:
            original_size_mb = len(image_data) / (1024 * 1024)
            max_file_size_bytes = self.max_file_size_mb * 1024 * 1024
            
            img = Image.open(io.BytesIO(image_data))
            current_pixels = img.width * img.height
            needs_pixel_resize = current_pixels > self.max_pixels
            needs_size_compress = len(image_data) > max_file_size_bytes
            
            if not needs_pixel_resize and not needs_size_compress:
                return image_data
            
            # Pixel scaling
            if needs_pixel_resize:
                scale_factor = (self.max_pixels / current_pixels) ** 0.5
                new_width = int(img.width * scale_factor)
                new_height = int(img.height * scale_factor)
                img = img.resize((new_width, new_height), Image.Resampling.LANCZOS)
            
            # Determine output format
            output_format = img.format if img.format in ['JPEG', 'PNG', 'WEBP'] else 'JPEG'
            
            # Convert PNG to JPEG for better compression
            if output_format == 'PNG' and needs_size_compress:
                if img.mode in ('RGBA', 'LA', 'P'):
                    background = Image.new('RGB', img.size, (255, 255, 255))
                    if img.mode == 'P':
                        img = img.convert('RGBA')
                    background.paste(img, mask=img.split()[-1] if img.mode in ('RGBA', 'LA') else None)
                    img = background
                output_format = 'JPEG'
            
            # Compression
            quality = 95
            output = io.BytesIO()
            
            while quality >= 60:
                output.seek(0)
                output.truncate()
                
                if output_format == 'JPEG':
                    img.save(output, format='JPEG', quality=quality, optimize=True)
                elif output_format == 'PNG':
                    img.save(output, format='PNG', optimize=True)
                elif output_format == 'WEBP':
                    img.save(output, format='WEBP', quality=quality, method=6)
                
                if output.tell() <= max_file_size_bytes:
                    output.seek(0)
                    return output.getvalue()
                
                quality -= 10 if quality > 85 else 5
            
            # Further reduce size
            current_width, current_height = img.size
            for _ in range(5):
                current_width = int(current_width * 0.9)
                current_height = int(current_height * 0.9)
                resized_img = img.resize((current_width, current_height), Image.Resampling.LANCZOS)
                
                output.seek(0)
                output.truncate()
                resized_img.save(output, format='JPEG', quality=75, optimize=True)
                
                if output.tell() <= max_file_size_bytes:
                    output.seek(0)
                    return output.getvalue()
            
            output.seek(0)
            return output.getvalue()
            
        except Exception as e:
            logger.error(f"Image processing failed: {e}")
            return image_data
    
    def _resize_image_if_needed(self, image_path: str) -> bytes:
        """
        Process image: scaling and compression (from file path)
        
        Args:
            image_path: Image path
            
        Returns:
            Processed image byte data
        """
        try:
            # Read file
            with open(image_path, 'rb') as f:
                raw_data = f.read()
            # Reuse unified processing logic
            return self._process_image_data(raw_data)
        except Exception as e:
            logger.error(f"Image processing failed {image_path}: {e}")
            with open(image_path, 'rb') as f:
                return f.read()
    
    def _prepare_dashscope_input(self, query_parts: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Convert query parts to DashScope multimodal embedding format.

        DashScope expects a list with a single dict that merges all modalities:
            [{"text": "...", "image": "data:image/jpeg;base64,..."}]
        """
        item: Dict[str, Any] = {}
        for part in query_parts:
            part_type = part["type"]
            content = part["content"]

            if part_type == "text":
                item["text"] = content

            elif part_type == "image_path":
                image_data = self._resize_image_if_needed(content)
                image_format = self._get_image_format(content)
                image_base64 = base64.b64encode(image_data).decode("utf-8")
                item["image"] = f"data:image/{image_format};base64,{image_base64}"

            elif part_type == "image_base64":
                base64_str = content
                if "," in content:
                    base64_str = content.split(",", 1)[1]
                raw_data = base64.b64decode(base64_str)
                processed_data = self._process_image_data(raw_data)
                final_base64 = base64.b64encode(processed_data).decode("utf-8")
                item["image"] = f"data:image/jpeg;base64,{final_base64}"

            elif part_type == "image_url":
                item["image"] = content

        return [item]

    def _prepare_multimodal_inputs(self, query_parts: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Prepare multimodal input list
        
        Args:
            query_parts: Query parts list, each part contains type and content
                        type: "text", "image_path", "image_url", "image_base64"
                        
        Returns:
            Input list required by API
        """
        input_list = []
        
        for part in query_parts:
            part_type = part["type"]
            content = part["content"]
            
            if part_type == "text":
                input_list.append({"type": "text", "text": content})
                
            elif part_type == "image_path":
                # Process image and convert to base64
                image_data = self._resize_image_if_needed(content)
                image_format = self._get_image_format(content)
                image_base64 = base64.b64encode(image_data).decode('utf-8')
                data_url = f"data:image/{image_format};base64,{image_base64}"
                
                # Use authenticator to format image input
                image_input = self.authenticator.format_image_input(data_url)
                input_list.append(image_input)
            
            elif part_type == "image_base64":
                # New logic: Base64 -> decode -> process -> Base64
                try:
                    # 1. Remove possible header (data:image/xxx;base64,)
                    base64_str = content
                    if "," in content:
                        base64_str = content.split(",", 1)[1]
                    
                    # 2. Decode to binary
                    raw_data = base64.b64decode(base64_str)
                    
                    # 3. Process through compression/scaling (safety guarantee)
                    processed_data = self._process_image_data(raw_data)
                    
                    # 4. Re-encode to Base64
                    final_base64 = base64.b64encode(processed_data).decode('utf-8')
                    
                    # 5. Construct data_url (default use jpeg)
                    data_url = f"data:image/jpeg;base64,{final_base64}"
                    
                    # Use authenticator to format image input
                    image_input = self.authenticator.format_image_input(data_url)
                    input_list.append(image_input)
                    
                except Exception as e:
                    logger.error(f"Invalid Base64 input: {e}")
                    # Can raise error or skip here
                    raise ValueError(f"Unable to parse Base64 image data: {e}")
                
            elif part_type == "image_url":
                # Directly use image URL
                image_input = self.authenticator.format_image_url_input(content)
                input_list.append(image_input)
        
        return input_list
    
    def _parse_response(self, result: Dict[str, Any]) -> List[float]:
        """
        Parse embedding vector from API response
        
        Args:
            result: API response JSON
            
        Returns:
            embedding vector
            
        Raises:
            ValueError: Unable to parse response
        """
        embedding = None
        api_type = self.authenticator.api_type

        if api_type == "dashscope":
            # DashScope response: {"output": {"embeddings": [{"embedding": [...]}]}, ...}
            output = result.get("output", {})
            embeddings = output.get("embeddings", [])
            if embeddings:
                embedding = embeddings[0].get("embedding")
        elif api_type == "andesgpt":
            if 'code' in result and result['code'] != 0:
                error_msg = result.get('msg', 'Unknown error')
                raise ValueError(f"API returned error: code={result['code']}, msg={error_msg}")
            
            if 'data' in result and isinstance(result['data'], dict):
                if 'embedding' in result['data']:
                    embedding = result['data']['embedding']
                elif 'embeddingBatch' in result['data'] and isinstance(result['data']['embeddingBatch'], list):
                    if len(result['data']['embeddingBatch']) > 0:
                        embedding = result['data']['embeddingBatch'][0]
        else:
            # Doubao format
            if 'data' in result:
                if isinstance(result['data'], dict) and 'embedding' in result['data']:
                    embedding = result['data']['embedding']
                elif isinstance(result['data'], list) and len(result['data']) > 0:
                    first_item = result['data'][0]
                    if isinstance(first_item, dict) and 'embedding' in first_item:
                        embedding = first_item['embedding']
                    elif isinstance(first_item, list):
                        embedding = first_item
            elif 'embedding' in result:
                embedding = result['embedding']
        
        if embedding is None:
            raise ValueError(f"Unable to extract embedding from API response. Response structure: {list(result.keys())}")
        
        if not isinstance(embedding, list) or len(embedding) == 0:
            raise ValueError(f"Embedding format error: type={type(embedding)}, len={len(embedding) if isinstance(embedding, list) else 'N/A'}")
        
        return embedding
    
    def _extract_token_usage(self, result: Dict[str, Any]) -> Dict[str, int]:
        """Extract token usage information from API response"""
        token_info = {
            "total_tokens": 0,
            "text_tokens": 0,
            "image_tokens": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0
        }
        
        # Prioritize checking top-level usage (standard OpenAI / vLLM format)
        if 'usage' in result:
            usage = result['usage']
            token_info["total_tokens"] = usage.get('total_tokens', usage.get('totalTokens', 0))
            token_info["prompt_tokens"] = usage.get('prompt_tokens', usage.get('promptTokens', 0))
            token_info["completion_tokens"] = usage.get('completion_tokens', usage.get('completionTokens', 0))
            
            # Extract detailed token information (if available)
            if 'prompt_tokens_details' in usage and usage['prompt_tokens_details'] is not None:
                detail = usage['prompt_tokens_details']
                token_info["text_tokens"] = detail.get('text_tokens', 0)
                token_info["image_tokens"] = detail.get('image_tokens', 0)
            elif 'promptTokensDetail' in usage and usage['promptTokensDetail'] is not None:
                detail = usage['promptTokensDetail']
                token_info["text_tokens"] = detail.get('textPromptTokens', 0)
                token_info["image_tokens"] = detail.get('imagePromptTokens', 0)
            else:
                # If no detailed information, default all tokens to image tokens
                token_info["image_tokens"] = token_info["prompt_tokens"]
        
        # Compatible with old format: usage is in data
        elif 'data' in result and 'usage' in result['data']:
            usage = result['data']['usage']
            token_info["total_tokens"] = usage.get('total_tokens', usage.get('totalTokens', 0))
            token_info["prompt_tokens"] = usage.get('prompt_tokens', usage.get('promptTokens', 0))
            token_info["completion_tokens"] = usage.get('completion_tokens', usage.get('completionTokens', 0))
            
            if 'promptTokensDetail' in usage and usage['promptTokensDetail'] is not None:
                detail = usage['promptTokensDetail']
                token_info["text_tokens"] = detail.get('textPromptTokens', 0)
                token_info["image_tokens"] = detail.get('imagePromptTokens', 0)
            else:
                token_info["image_tokens"] = token_info["prompt_tokens"]
        
        # Compatible with older format: tokens is in data
        elif 'data' in result and 'tokens' in result['data']:
            token_info["total_tokens"] = result['data']['tokens']
            token_info["image_tokens"] = result['data']['tokens']
            token_info["prompt_tokens"] = result['data']['tokens']
        
        return token_info
    
    def _is_normalized(self, vector: List[float], tolerance: float = 1e-6) -> bool:
        """Check if vector is normalized"""
        try:
            vec = np.array(vector, dtype=np.float32)
            norm = np.linalg.norm(vec)
            return abs(norm - 1.0) < tolerance
        except Exception:
            return False
    
    def _normalize_vector(self, vector: List[float]) -> List[float]:
        """L2 normalize vector"""
        try:
            vec = np.array(vector, dtype=np.float32)
            norm = np.linalg.norm(vec)
            
            if norm == 0:
                logger.warning("Zero vector cannot be normalized")
                return vector
            
            normalized_vec = vec / norm
            return normalized_vec.tolist()
        except Exception as e:
            logger.error(f"Vector normalization failed: {e}")
            return vector
    
    def _ensure_normalized(self, vector: List[float]) -> List[float]:
        """Ensure vector is normalized"""
        if self._is_normalized(vector):
            return vector
        return self._normalize_vector(vector)
    
    async def _send_request(self, session: aiohttp.ClientSession, 
                           body: Dict, max_retries: int = 3) -> Dict[str, Any]:
        """
        Send request to API
        
        Args:
            session: aiohttp session
            body: Request body
            max_retries: Maximum number of retries
            
        Returns:
            API response JSON
        """
        data, headers = self.authenticator.format_request_data(body)
        api_type = self.authenticator.api_type
        
        for retry in range(max_retries):
            try:
                if api_type == "andesgpt":
                    # AndesGPT sends string
                    async with session.post(self.config.api_url, data=data, headers=headers) as resp:
                        if resp.status != 200:
                            error_text = await resp.text()
                            raise Exception(f"API returned error {resp.status}: {error_text}")
                        return await resp.json()
                else:
                    # Doubao sends JSON
                    async with session.post(self.config.api_url, json=data, headers=headers) as resp:
                        if resp.status != 200:
                            error_text = await resp.text()
                            raise Exception(f"API returned error {resp.status}: {error_text}")
                        return await resp.json()
                        
            except Exception as e:
                if retry == max_retries - 1:
                    raise
                wait_time = 2 ** retry
                logger.warning(f"Request failed, retrying after {wait_time} seconds ({retry + 1}/{max_retries}): {e}")
                await asyncio.sleep(wait_time)
        
        raise Exception(f"Request failed after {max_retries} retries")
    
    async def encode(self, session: aiohttp.ClientSession,
                    query_parts: List[Dict[str, Any]],
                    max_retries: int = 3) -> Tuple[List[float], Dict[str, int]]:
        """
        Unified multimodal encoding entry point
        
        Args:
            session: aiohttp session
            query_parts: Query parts list, supports:
                        - {"type": "text", "content": "text content"}
                        - {"type": "image_path", "content": "/path/to/image.jpg"}
                        - {"type": "image_url", "content": "https://..."}
            max_retries: Maximum number of retries
            
        Returns:
            (normalized embedding vector, token usage information)
        """
        # 1. Prepare multimodal content parts
        content_parts = self._prepare_multimodal_inputs(query_parts)
        
        # Get current API type
        api_type = self.authenticator.api_type
        model_name_lower = self.config.model_name.lower()
        
        # 2. Build request body (branch processing)
        if api_type == "dashscope":
            # [Alibaba Cloud DashScope multimodal embedding format]
            # input.contents is a list, not input directly
            body = {
                "model": self.config.model_name,
                "input": {
                    "contents": self._prepare_dashscope_input(query_parts),
                },
            }
        elif api_type == "openai" and "qwen3-vl-embedding" in model_name_lower:
            # [Qwen3-VL-Embedding special format]
            body = {
                "model": self.config.model_name,
                "messages": [
                    {
                        "role": "user",
                        "content": content_parts
                    },
                    {
                        "role": "assistant",
                        "content": [
                            {"type": "text", "text": ""}
                        ]
                    }
                ],
                "encoding_format": "float",
                "continue_final_message": True,
                "add_special_tokens": True
            }
        elif api_type == "openai":
            # [Standard OpenAI format]
            final_input = [
                {
                    "role": "user",
                    "content": content_parts
                }
            ]
            body = {
                "input": final_input,
                "model": self.config.model_name
            }
        else:
            # [AndesGPT / Doubao format] directly use flat list
            body = {
                "input": content_parts,
                "model": self.config.model_name
            }
        
        # 4. Send request
        result = await self._send_request(session, body, max_retries)
        
        # 5. Parse response (parse_response internally already compatible with multiple return formats, no modification needed)
        embedding = self._parse_response(result)
        normalized_embedding = self._ensure_normalized(embedding)
        token_info = self._extract_token_usage(result)
        
        return normalized_embedding, token_info


