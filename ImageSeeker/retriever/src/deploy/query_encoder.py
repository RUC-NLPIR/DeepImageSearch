import asyncio
import base64
import io
from abc import ABC, abstractmethod
from typing import Iterable, List, Sequence

import aiohttp
import numpy as np
import torch
from PIL import Image


def normalize_vectors(vectors: np.ndarray) -> np.ndarray:
    if vectors.size == 0:
        return vectors.astype(np.float32, copy=False)

    vectors = vectors.astype(np.float32, copy=False)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    np.divide(vectors, np.maximum(norms, 1e-12), out=vectors)
    return vectors


class QueryEncoder(ABC):
    @abstractmethod
    async def encode(self, jobs: Sequence) -> np.ndarray:
        """Encode a batch of jobs into L2-normalized vectors."""

    async def close(self) -> None:
        """Clean up resources. Default implementation is a no-op."""


class LocalModelQueryEncoder(QueryEncoder):
    def __init__(
        self,
        processor,
        encoder_model,
        data_args,
        device: str,
        use_gpu: bool,
        torch_dtype: torch.dtype,
    ) -> None:
        self.processor = processor
        self.encoder_model = encoder_model
        self.data_args = data_args
        self.device = device
        self.use_gpu = use_gpu
        self.torch_dtype = torch_dtype

    async def encode(self, jobs: Sequence) -> np.ndarray:
        return self._encode_sync(list(jobs))

    def _encode_sync(self, jobs: List) -> np.ndarray:
        # Only import when using local model
        from qwen_omni_utils import process_mm_info
        
        batch_messages = []
        num_images_per_sample: List[int] = []

        for job in jobs:
            content_list = []
            image_count = 0
            for part in job.query_parts:
                part_type, content = part["type"], part["content"]

                if part_type == "text":
                    content_list.append({"type": "text", "text": content})
                elif part_type == "image_path":
                    content_list.append({"type": "image", "image": content})
                    image_count += 1
                elif part_type == "image_base64":
                    # Local model needs PIL Image object
                    try:
                        # Remove possible header
                        base64_str = content
                        if "," in content:
                            base64_str = content.split(",", 1)[1]
                        
                        # Decode to binary
                        image_bytes = base64.b64decode(base64_str)
                        # Convert to PIL Image object
                        image_obj = Image.open(io.BytesIO(image_bytes)).convert("RGB")
                        content_list.append({"type": "image", "image": image_obj})
                        image_count += 1
                    except Exception as e:
                        # If decoding fails, log error and skip
                        import logging
                        logging.error(f"Base64 image decoding failed: {e}")

            batch_messages.append([{ "role": "user", "content": content_list }])
            num_images_per_sample.append(image_count)

        if not batch_messages:
            return np.zeros((0, 0), dtype=np.float32)

        flat_audio_inputs, flat_image_inputs, flat_video_inputs = process_mm_info(
            batch_messages, use_audio_in_video=False
        )

        batch_texts: List[str] = [
            self.processor.apply_chat_template(
                msg, tokenize=False, add_generation_prompt=self.data_args.add_generation_prompt
            )
            for msg in batch_messages
        ]

        if self.data_args.append_eos_token:
            eos_token = self.processor.tokenizer.eos_token
            batch_texts = [text + eos_token for text in batch_texts]

        nested_images: Iterable = []
        if flat_image_inputs:
            nested_images = []
            img_idx = 0
            for count in num_images_per_sample:
                nested_images.append(flat_image_inputs[img_idx : img_idx + count])
                img_idx += count

        collated_inputs = self.processor(
            text=batch_texts,
            images=nested_images if flat_image_inputs else None,
            audio=flat_audio_inputs if flat_audio_inputs else None,
            videos=flat_video_inputs if flat_video_inputs else None,
            return_tensors="pt",
            padding="longest",
        )

        inputs = {k: v.to(self.device) for k, v in collated_inputs.items()}

        if self.use_gpu and torch.cuda.is_available():
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=self.torch_dtype):
                model_output = self.encoder_model(query=inputs)
        else:
            with torch.no_grad():
                model_output = self.encoder_model(query=inputs)

        vectors = model_output.q_reps.cpu().numpy()

        return normalize_vectors(vectors)


class ExternalApiQueryEncoder(QueryEncoder):
    def __init__(
        self,
        api_client,
        max_concurrent_requests: int,
        *,
        timeout: int = 300,
        session: aiohttp.ClientSession | None = None,
    ) -> None:
        self.api_client = api_client
        self._semaphore = asyncio.Semaphore(max_concurrent_requests)
        self._timeout = timeout
        # Remove persistent self._session, because external caller (batch_manager)
        # frequently switches Event Loop, causing session binding to become invalid.

    async def encode(self, jobs: Sequence) -> np.ndarray:
        # Create a new session for each encode,
        # so it automatically binds to the current loop (i.e., the temporary loop created by batch_manager)
        timeout = aiohttp.ClientTimeout(total=self._timeout)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            tasks = [self._encode_job(job, session) for job in jobs]
            embeddings = await asyncio.gather(*tasks)
            return normalize_vectors(np.asarray(embeddings, dtype=np.float32))

    async def _encode_job(self, job, session: aiohttp.ClientSession) -> np.ndarray:
        # Explicitly pass session in
        async with self._semaphore:
            embedding, _token_info = await self.api_client.encode(session, job.query_parts)
            return np.asarray(embedding, dtype=np.float32)

    async def close(self) -> None:
        # Since we no longer hold a persistent session, no operation needed here
        pass