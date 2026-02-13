import faiss
import json
import torch
import os
import argparse
import glob
import threading
import numpy as np
from pathlib import Path
from collections import OrderedDict
from transformers import HfArgumentParser
from typing import Dict, Any, Tuple, Optional, List

from src.arguments import ModelArguments, DataArguments, TevatronTrainingArguments as TrainingArguments
from src.common import ApiAuthConfig, ExternalApiClient
from .query_encoder import ExternalApiQueryEncoder, LocalModelQueryEncoder

class UserResources:
    """
    Container for a specific user's loaded resources.
    """
    def __init__(self, user_id: str):
        self.user_id = user_id
        self.faiss_index: Optional[faiss.Index] = None
        self.metadata: Dict[str, Any] = {}
        self.metadata_keys: List[str] = []
        self.photo_id_list: List[str] = []
        self.photo_id_to_index: Dict[str, int] = {}

class IndexManager:
    """
    Manages the lifecycle of FAISS indexes and metadata for multiple users.
    Implements LRU caching and thread-safe loading.
    """
    def __init__(self, index_path_template: str, device: str, faiss_device: str, max_cache_size: int = 3):
        self.index_path_template = index_path_template
        self.device = device
        self.faiss_device = faiss_device
        self.max_cache_size = max_cache_size
        
        # Cache: user_id -> UserResources
        self.cache: OrderedDict[str, UserResources] = OrderedDict()
        self.lock = threading.RLock()

    def find_first_available_user(self) -> str:
        """
        Scans the directory structure based on the template to find the first valid user.
        Useful for auto-initialization.
        """
        if "{user_id}" not in self.index_path_template:
            # Not a template, treat as single-user/default
            return "default"

        # Extract base directory: "/data/{user_id}/..." -> "/data/"
        parts = self.index_path_template.split("{user_id}")
        base_dir_str = parts[0]
        base_dir = Path(base_dir_str)

        if not base_dir.exists():
            print(f"[IndexManager] Base scan directory does not exist: {base_dir}")
            return "default"

        print(f"[IndexManager] Scanning for users in: {base_dir}")
        # Iterate over subdirectories/files to find a match
        try:
            for entry in base_dir.iterdir():
                # We assume the user_id is the directory name or file prefix
                potential_user = entry.name
                index_path, _ = self._resolve_paths(potential_user)
                if os.path.exists(index_path):
                    print(f"[IndexManager] Auto-discovered valid user: {potential_user}")
                    return potential_user
        except Exception as e:
            print(f"[IndexManager] Error during auto-discovery: {e}")
        
        return "default"

    def get_user_resources(self, user_id: str) -> UserResources:
        """
        Thread-safe method to get resources. Loads if not in cache, evicts if full.
        """
        with self.lock:
            if user_id in self.cache:
                self.cache.move_to_end(user_id)
                return self.cache[user_id]
            
            return self._load_user(user_id)

    def _resolve_paths(self, user_id: str) -> Tuple[str, str]:
        """
        Resolves the actual file paths from the template and user_id.
        """
        try:
            index_path = self.index_path_template.format(user_id=user_id)
        except KeyError:
            # Template doesn't contain user_id, return as is
            index_path = self.index_path_template

        # Heuristic for metadata path
        p = Path(index_path)
        # 1. Look for {stem}_metadata.jsonl (e.g. user1_metadata.jsonl)
        meta_candidate_1 = p.parent / f"{p.stem}_metadata.jsonl"
        # 2. Look for metadata.jsonl (generic)
        meta_candidate_2 = p.parent / "metadata.jsonl"
        # 3. Look for {stem}.jsonl
        meta_candidate_3 = p.with_suffix(".jsonl")

        if meta_candidate_1.exists():
            meta_path = str(meta_candidate_1)
        elif meta_candidate_2.exists():
            meta_path = str(meta_candidate_2)
        else:
            meta_path = str(meta_candidate_3)

        return index_path, meta_path

    def _load_user(self, user_id: str) -> UserResources:
        index_path, metadata_path = self._resolve_paths(user_id)
        
        if not os.path.exists(index_path):
            raise FileNotFoundError(f"Index file not found for user '{user_id}' at {index_path}")

        # Eviction logic
        if len(self.cache) >= self.max_cache_size:
            evicted_user, res = self.cache.popitem(last=False)
            print(f"[IndexManager] Evicting user '{evicted_user}' to free memory")
            # Explicit cleanup helper
            # del res.faiss_index
            # del res
            # if torch.cuda.is_available():
            #     torch.cuda.empty_cache()

        print(f"[IndexManager] Loading resources for user: {user_id}")
        print(f"  - Index: {index_path}")
        print(f"  - Metadata: {metadata_path}")

        resources = UserResources(user_id)

        # 1. Load FAISS
        try:
            cpu_index = faiss.read_index(index_path)
        except Exception as e:
            raise RuntimeError(f"Failed to read FAISS index: {e}")

        # Handle Device Placement
        gpu_available = torch.cuda.is_available()
        use_gpu_for_index = (self.faiss_device == "gpu" and gpu_available) or \
                            (self.faiss_device == "auto" and gpu_available)

        if use_gpu_for_index:
            try:
                res_std = faiss.StandardGpuResources()
                resources.faiss_index = faiss.index_cpu_to_gpu(res_std, 0, cpu_index)
                print(f"  - Loaded to GPU ({resources.faiss_index.ntotal} vectors)")
            except Exception as e:
                print(f"  - GPU load failed: {e}. Falling back to CPU.")
                resources.faiss_index = cpu_index
        else:
            resources.faiss_index = cpu_index
            print(f"  - Loaded to CPU ({resources.faiss_index.ntotal} vectors)")

        # 2. Load Embeddings Mapping (Optional)
        embeddings_path = index_path.replace('.faiss', '_embeddings.npz')
        if os.path.exists(embeddings_path):
            try:
                data = np.load(embeddings_path)
                image_names = data['image_names']
                resources.photo_id_list = [str(os.path.splitext(name)[0]) for name in image_names]
                resources.photo_id_to_index = {pid: idx for idx, pid in enumerate(resources.photo_id_list)}
                print(f"  - Loaded {len(resources.photo_id_list)} ID mappings")
            except Exception as e:
                print(f"  - Failed to load embeddings map: {e}")

        # 3. Load Metadata
        if os.path.exists(metadata_path):
            count = 0
            with open(metadata_path, 'r', encoding='utf-8') as f:
                for line in f:
                    try:
                        item = json.loads(line)
                        doc_id = str(item.get('doc_id') or item.get('photo_id') or item.get('id'))
                        if doc_id:
                            resources.metadata[doc_id] = item
                            count += 1
                    except:
                        continue
            resources.metadata_keys = list(resources.metadata.keys())
            print(f"  - Loaded {count} metadata items")
        else:
            print(f"  - Warning: Metadata file not found")

        self.cache[user_id] = resources
        return resources

class RetrievalContext:
    def __init__(self):
        self.model_args: ModelArguments = None
        self.data_args: DataArguments = None
        self.training_args: TrainingArguments = None
        
        self.processor = None
        self.encoder_model = None
        
        # New Resource Management
        self.index_manager: Optional[IndexManager] = None
        self.active_user_id: Optional[str] = None
        
        # Configs
        self.use_gpu = True
        self._gpu_available = None
        self.device = None
        self.faiss_device = "auto"
        self.use_external_encoder = False
        self.external_api_client = None
        self.host = "0.0.0.0"
        self.port = 8000
        self.max_concurrent_requests = 64
        self.search_thread_pool_size = 32
        self.gpu_batch_size = 64
        self.gpu_batch_timeout = 0.01

        self.query_encoder = None
        self._args_parsed = False
    
    @property
    def gpu_available(self):
        if self._gpu_available is None:
            self._gpu_available = torch.cuda.is_available()
        return self._gpu_available

    def parse_args(self):
        if self._args_parsed: return
        print("--- Parsing Command-Line Arguments ---")
        parser = HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
        self.model_args, self.data_args, self.training_args, remaining_args = parser.parse_args_into_dataclasses(return_remaining_strings=True)
        
        if remaining_args:
            deploy_parser = argparse.ArgumentParser()
            deploy_parser.add_argument("--host", default="0.0.0.0")
            deploy_parser.add_argument("--port", type=int, default=8000)
            deploy_parser.add_argument("--max_concurrent_requests", type=int, default=64)
            deploy_parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
            deploy_parser.add_argument("--faiss_device", choices=["cpu", "gpu", "auto"], default="auto")
            deploy_parser.add_argument("--search_thread_pool_size", type=int, default=32)
            deploy_parser.add_argument("--gpu_batch_size", type=int, default=64)
            deploy_parser.add_argument("--gpu_batch_timeout", type=float, default=0.01)
            deploy_parser.add_argument("--max_user_cache_size", type=int, default=50, help="Max users to keep in memory (LRU)")
            
            deploy_args, _ = deploy_parser.parse_known_args(remaining_args)
            self.host = deploy_args.host
            self.port = deploy_args.port
            self.max_concurrent_requests = deploy_args.max_concurrent_requests
            self.faiss_device = deploy_args.faiss_device
            self.search_thread_pool_size = deploy_args.search_thread_pool_size
            self.gpu_batch_size = deploy_args.gpu_batch_size
            self.gpu_batch_timeout = deploy_args.gpu_batch_timeout
            self.max_user_cache_size = deploy_args.max_user_cache_size
            device_arg = deploy_args.device
        else:
            device_arg = "auto"
        
        external_api_url = self.data_args.external_emb_api_url
        self.use_external_encoder = (external_api_url is not None)
        
        if self.use_external_encoder:
            try:
                config = ApiAuthConfig.from_env(
                    api_url=external_api_url,
                    model_name=self.data_args.external_emb_model_name
                )
                self.external_api_client = ExternalApiClient(config)
                self.use_gpu = False
                self.device = "cpu"
            except Exception as e:
                raise ValueError(f"Failed to create external API client: {e}")
        else:
            if device_arg != "auto":
                self.device = device_arg
                self.use_gpu = (device_arg == "cuda" and self.gpu_available)
            else:
                if self.gpu_available:
                    self.use_gpu = True
                    self.device = "cuda"
                else:
                    self.use_gpu = False
                    self.device = "cpu"

        print(f"Encoding Mode: {'External API' if self.use_external_encoder else 'Local GPU'}")
        print(f"Device: {self.device}")
        self._args_parsed = True

    def load(self):
        print("--- Loading Models and Index Manager ---")
        if not all([self.model_args, self.data_args, self.training_args]):
            raise RuntimeError("Arguments must be parsed before loading.")

        torch_dtype = torch.float32
        if not self.use_external_encoder:
            # Only import related dependencies when using local model
            from transformers import AutoProcessor
            from src.modeling.dense import MllamaDenseModel, ImageTextToTextDenseModel, MultiModalDenseModel
            
            if self.training_args.bf16: torch_dtype = torch.bfloat16
            elif self.training_args.fp16: torch_dtype = torch.float16
            
            # Load Processor
            tokenizer_path = self.model_args.tokenizer_name or self.model_args.model_name_or_path
            self.processor = AutoProcessor.from_pretrained(
                tokenizer_path,
                cache_dir=self.model_args.cache_dir,
                trust_remote_code=True,
            )
            if self.processor.tokenizer.pad_token_id is None:
                self.processor.tokenizer.pad_token_id = self.processor.tokenizer.eos_token_id
            self.processor.tokenizer.padding_side = "left"

            # Load Model
            print(f"Loading model from: {self.model_args.model_name_or_path}")
            model_name_lower = self.model_args.model_name_or_path.lower()
            if "mme5" in model_name_lower: ModelClass = MllamaDenseModel
            elif "omnithinker" in model_name_lower: ModelClass = MultiModalDenseModel
            else: ModelClass = ImageTextToTextDenseModel
            
            self.encoder_model = ModelClass.load(
                model_name_or_path=self.model_args.model_name_or_path,
                pooling=self.model_args.pooling,
                normalize=self.model_args.normalize,
                lora_name_or_path=self.model_args.lora_name_or_path,
                cache_dir=self.model_args.cache_dir,
                torch_dtype=torch_dtype,
                attn_implementation=self.model_args.attn_implementation
            ).to(self.device).eval()

        # --- Initialize Index Manager ---
        template_path = self.data_args.deploy_faiss_index_path
        print(f"Initializing IndexManager with template: {template_path}")
        
        self.index_manager = IndexManager(
            index_path_template=template_path,
            device=self.device,
            faiss_device=self.faiss_device,
            max_cache_size=self.max_user_cache_size  # Dynamically configured LRU cache size
        )
        
        # Auto-discover initial user
        initial_user = self.index_manager.find_first_available_user()
        print(f"Auto-discovered initial user: {initial_user}")
        
        try:
            self.index_manager.get_user_resources(initial_user)
            self.active_user_id = initial_user
            print(f"Successfully activated user: {initial_user}")
        except Exception as e:
            print(f"Warning: Failed to load initial user {initial_user}: {e}")
            print("System started without an active user. Please call /switch_user.")
            self.active_user_id = None

        self._initialize_query_encoder(torch_dtype)
        print("--- System Ready ---")

    async def shutdown(self):
        if self.query_encoder is not None:
            await self.query_encoder.close()

    def switch_user(self, user_id: str):
        """
        Public API to switch the active global user context.
        Raises FileNotFoundError if user index does not exist.
        """
        # Ensure resource exists and is loaded
        self.index_manager.get_user_resources(user_id)
        # Switch context
        self.active_user_id = user_id
        print(f"Context switched to user: {user_id}")

    def _initialize_query_encoder(self, torch_dtype: torch.dtype) -> None:
        if self.use_external_encoder:
            self.query_encoder = ExternalApiQueryEncoder(
                self.external_api_client,
                max_concurrent_requests=self.max_concurrent_requests,
            )
        else:
            self.query_encoder = LocalModelQueryEncoder(
                processor=self.processor,
                encoder_model=self.encoder_model,
                data_args=self.data_args,
                device=self.device,
                use_gpu=self.use_gpu and self.gpu_available,
                torch_dtype=torch_dtype,
            )

app_context = RetrievalContext()