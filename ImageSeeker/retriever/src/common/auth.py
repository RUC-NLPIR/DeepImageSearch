#!/usr/bin/env python3
"""
Unified API Authentication Module

Supports multiple API authentication methods, automatically detects API type and handles authentication logic.
"""

import os
import time
import hmac
import hashlib
import json
from typing import Optional, Dict, Any, Tuple
from collections import OrderedDict
from dataclasses import dataclass


@dataclass
class ApiAuthConfig:
    """API authentication configuration"""
    api_url: str
    model_name: str
    api_key: Optional[str] = None
    andes_ak: Optional[str] = None
    andes_sk: Optional[str] = None
    
    @classmethod
    def from_env(cls, api_url: str, model_name: str, 
                 api_key: Optional[str] = None,
                 andes_ak: Optional[str] = None,
                 andes_sk: Optional[str] = None) -> 'ApiAuthConfig':
        """
        Create authentication configuration from environment variables and parameters
        
        Priority: parameters > environment variables
        """
        # Detect API type
        is_andesgpt = "andesgpt" in api_url.lower()
        
        if is_andesgpt:
            # AndesGPT requires AK/SK
            ak = andes_ak or os.getenv('ANDES_AK')
            sk = andes_sk or os.getenv('ANDES_SK')
            if not ak or not sk:
                raise ValueError(
                    "AndesGPT API requires authentication information. "
                    "Please pass through parameters or set environment variables ANDES_AK and ANDES_SK"
                )
            return cls(
                api_url=api_url,
                model_name=model_name,
                andes_ak=ak,
                andes_sk=sk
            )
        else:
            # Other APIs (e.g., Doubao) require API Key
            key = api_key or os.getenv('EMB_API_KEY')
            if not key:
                raise ValueError(
                    "API requires authentication key. "
                    "Please pass through parameters or set environment variable EMB_API_KEY"
                )
            return cls(
                api_url=api_url,
                model_name=model_name,
                api_key=key
            )


class APIAuthenticator:
    """Unified API authentication manager"""
    
    def __init__(self, config: ApiAuthConfig):
        """
        Initialize authenticator
        
        Args:
            config: API authentication configuration
        """
        self.config = config
        self.api_type = self._detect_api_type()
    
    def _detect_api_type(self) -> str:
        """Automatically detect API type"""
        url_lower = self.config.api_url.lower()
        
        # 1. Detect AndesGPT (keep old logic)
        if "andesgpt" in url_lower:
            return "andesgpt"

        # 2. Detect Doubao (keep old logic)
        if "doubao" in url_lower or "volcengine" in url_lower or "volces.com" in url_lower:
            return "doubao"

        # 3. Detect Alibaba Cloud DashScope
        if "dashscope" in url_lower:
            return "dashscope"

        # 4. Other cases default to OpenAI standard format (local deployment goes here)
        return "openai"
    
    def _sign_andesgpt(self, body: str, params: Optional[Dict] = None) -> str:
        """
        AndesGPT API signature
        
        Args:
            body: Request body JSON string
            params: URL parameters (optional)
            
        Returns:
            Authorization header value
        """
        auth_string_prefix = f"bot-auth-v1/{self.config.andes_ak}/{int(time.time() * 1000)}/"
        sb = [auth_string_prefix]
        
        if params:
            ordered_params = OrderedDict(sorted(params.items()))
            sb.extend([f"{k}={v}&" for k, v in ordered_params.items()])
        
        sign_str = "".join(sb) + body
        signature = hmac.new(
            self.config.andes_sk.encode('utf-8'),
            sign_str.encode('utf-8'),
            hashlib.sha256
        ).hexdigest()
        
        return auth_string_prefix + signature
    
    def get_headers(self, body: Optional[Dict] = None) -> Dict[str, str]:
        """
        Get request headers
        
        Args:
            body: Request body (dict format), AndesGPT needs for signature
            
        Returns:
            HTTP request header dictionary
        """
        if self.api_type == "andesgpt":
            # AndesGPT uses AK/SK signature
            body_str = json.dumps(body) if body else ""
            return {
                "Authorization": self._sign_andesgpt(body_str),
                "Content-Type": "application/json"
            }
        else:
            # Both Doubao and OpenAI use Bearer Token
            # For local deployment, if no Key, use EMPTY to prevent errors
            api_key = self.config.api_key if self.config.api_key else "EMPTY"
            return {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json"
            }
    
    def format_request_data(self, body: Dict) -> Tuple[Any, Dict[str, str]]:
        """
        Format request data and headers
        
        Args:
            body: Request body dictionary
            
        Returns:
            (request_data, headers) tuple
            - AndesGPT: returns (JSON string, headers)
            - Doubao: returns (dict, headers)
        """
        headers = self.get_headers(body)
        
        if self.api_type == "andesgpt":
            # AndesGPT needs to send JSON string
            return json.dumps(body), headers
        else:
            # Doubao sends dict (aiohttp will automatically convert to JSON)
            return body, headers
    
    def format_image_input(self, image_base64_url: str) -> Dict[str, Any]:
        """
        Format image input according to API type
        
        Args:
            image_base64_url: base64 encoded image URL (data:image/...)
            
        Returns:
            Image input format required by API
        """
        if self.api_type == "andesgpt":
            return {
                "type": "image",
                "source": {"url": image_base64_url}
            }
        else:
            return {
                "type": "image_url",
                "image_url": {"url": image_base64_url}
            }
    
    def format_image_url_input(self, image_url: str) -> Dict[str, Any]:
        """
        Format image URL input (non-base64)
        
        Args:
            image_url: Image URL
            
        Returns:
            Image URL input format required by API
        """
        if self.api_type == "andesgpt":
            return {
                "type": "image",
                "source": {"url": image_url}
            }
        else:
            return {
                "type": "image_url",
                "image_url": {"url": image_url}
            }


