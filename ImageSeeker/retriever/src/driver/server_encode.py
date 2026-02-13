#!/usr/bin/env python3
"""
Server Encode Module

Functionality to obtain image embeddings through API server, supporting user-based organization, shard buffering, checkpoint resumption, and test mode.
"""

import argparse
import asyncio
import json
import logging
import os
import shutil
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import glob

import numpy as np
import aiohttp
import faiss
from tqdm import tqdm

from src.common import ApiAuthConfig, ExternalApiClient

logger = logging.getLogger(__name__)


class ServerEncodeArguments:
    """Server Encode Arguments Class"""

    def __init__(self):
        self.image_folder: str = ""
        self.user_ids: Optional[List[str]] = None
        self.api_url: str = ""
        self.api_key: str = ""
        self.model_name: str = ""
        self.output_dir: str = ""
        self.max_concurrent: int = 10
        self.max_retries: int = 3
        self.buffer_size: int = 1000
        self.test_mode: bool = False
        self.embedding_dim: int = 1024
        self.build_faiss_index: bool = True
        self.faiss_index_type: str = "flat"
        self.max_pixels: int = 36000000  # Default 36 million pixels
        self.max_file_size_mb: float = 10.0  # Default 10MB file size limit
        self.andes_ak: Optional[str] = None
        self.andes_sk: Optional[str] = None


def parse_arguments() -> ServerEncodeArguments:
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description="Encode images to embedding vectors through API server",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Required arguments
    parser.add_argument(
        "--image_folder",
        type=str,
        required=True,
        help="Image folder path (containing multiple user subfolders)"
    )
    
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Output directory path (one .npz file per user)"
    )
    
    # API-related arguments
    parser.add_argument(
        "--api_url",
        type=str,
        default="",
        help="API server address"
    )
    
    parser.add_argument(
        "--api_key",
        type=str,
        default="",
        help="API authentication key"
    )
    
    parser.add_argument(
        "--model_name",
        type=str,
        default="doubao-embedding-vision-250615",
        help="Model name to use"
    )
    
    parser.add_argument(
        "--andes_ak",
        type=str,
        default=None,
        help="AndesGPT AK (can also be set via environment variable ANDES_AK)"
    )
    
    parser.add_argument(
        "--andes_sk",
        type=str,
        default=None,
        help="AndesGPT SK (can also be set via environment variable ANDES_SK)"
    )
    
    # User filtering
    parser.add_argument(
        "--user_ids",
        type=str,
        nargs="*",
        default=None,
        help="List of user IDs to encode (optional, defaults to encoding all users)"
    )
    
    # Concurrency and performance arguments
    parser.add_argument(
        "--max_concurrent",
        type=int,
        default=10,
        help="Maximum number of concurrent requests"
    )
    
    parser.add_argument(
        "--max_retries",
        type=int,
        default=3,
        help="Number of retries on failure"
    )
    
    parser.add_argument(
        "--buffer_size",
        type=int,
        default=1000,
        help="Buffer size (save shard when this number is reached)"
    )
    
    # Test mode
    parser.add_argument(
        "--test_mode",
        action="store_true",
        help="Test mode (does not actually call API, uses random vectors)"
    )
    
    parser.add_argument(
        "--embedding_dim",
        type=int,
        default=1024,
        help="Embedding dimension in test mode (normal mode automatically gets actual dimension from API response)"
    )
    
    # FAISS index related arguments
    parser.add_argument(
        "--build_faiss_index",
        action="store_true",
        default=True,
        help="Whether to build FAISS index (default True)"
    )
    
    parser.add_argument(
        "--no_faiss_index",
        action="store_true",
        help="Do not build FAISS index"
    )
    
    parser.add_argument(
        "--faiss_index_type",
        type=str,
        default="flat",
        choices=["flat", "ivf", "hnsw"],
        help="FAISS index type"
    )
    
    # Image processing arguments
    parser.add_argument(
        "--max_pixels",
        type=int,
        default=36000000,
        help="Maximum number of pixels for images (default 36 million pixels), will scale proportionally if exceeded"
    )

    parser.add_argument(
        "--max_file_size_mb",
        type=float,
        default=10.0,
        help="Maximum file size for images (MB, default 10MB), will compress if exceeded"
    )

    args = parser.parse_args()
    
    # Validate arguments
    if not args.test_mode:
        if not args.api_url:
            raise ValueError("--api_url must be provided in non-test mode")
        
        # Detect if it's AndesGPT
        is_andesgpt = "andesgpt" in args.api_url.lower()
        
        if is_andesgpt:
            # AndesGPT requires AK/SK
            andes_ak = args.andes_ak if args.andes_ak else os.getenv('ANDES_AK')
            andes_sk = args.andes_sk if args.andes_sk else os.getenv('ANDES_SK')
            if not andes_ak or not andes_sk:
                raise ValueError("AndesGPT API requires --andes_ak and --andes_sk or environment variables ANDES_AK and ANDES_SK")
        else:
            # Other APIs (e.g., Doubao) require api_key
            if not args.api_key:
                raise ValueError("--api_key must be provided in non-test mode")
    
    # Convert to argument object
    encode_args = ServerEncodeArguments()
    encode_args.image_folder = args.image_folder
    encode_args.user_ids = args.user_ids
    encode_args.api_url = args.api_url
    encode_args.api_key = args.api_key
    encode_args.model_name = args.model_name
    encode_args.output_dir = args.output_dir
    encode_args.max_concurrent = args.max_concurrent
    encode_args.max_retries = args.max_retries
    encode_args.buffer_size = args.buffer_size
    encode_args.test_mode = args.test_mode
    encode_args.embedding_dim = args.embedding_dim
    encode_args.build_faiss_index = args.build_faiss_index and not args.no_faiss_index
    
    # AndesGPT authentication parameters: prioritize command line arguments, otherwise read from environment variables
    encode_args.andes_ak = args.andes_ak if args.andes_ak else os.getenv('ANDES_AK')
    encode_args.andes_sk = args.andes_sk if args.andes_sk else os.getenv('ANDES_SK')
    encode_args.faiss_index_type = args.faiss_index_type
    encode_args.max_pixels = args.max_pixels
    encode_args.max_file_size_mb = args.max_file_size_mb

    return encode_args


def setup_logging():
    """Setup logging"""
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )


def scan_user_folders(image_folder: str, user_ids: Optional[List[str]] = None) -> Dict[str, List[str]]:
    """
    Scan image folder, collect all users and their images
    
    Args:
        image_folder: Image folder path
        user_ids: List of user IDs to encode, None means encode all users
        
    Returns:
        Dict[user_id, list of image paths]
    """
    logger.info(f"Starting to scan image folder: {image_folder}")
    
    if not os.path.exists(image_folder):
        raise ValueError(f"Image folder does not exist: {image_folder}")
    
    user_images = {}
    total_skipped_unsupported = 0
    image_folder_path = Path(image_folder)
    
    # Scan all subfolders
    for item in image_folder_path.iterdir():
        if item.is_dir():
            user_id = item.name
            
            # If user ID list is specified, filter
            if user_ids is not None and user_id not in user_ids:
                logger.info(f"Skipping user {user_id} (not in specified list)")
                continue
            
            # Scan images in this user's folder (supports multiple formats)
            image_files = []
            skipped_unsupported = 0
            supported_formats = ['.jpg', '.jpeg', '.png', '.webp']  # Supports JPEG, PNG, WEBP formats
            
            for image_file in item.iterdir():
                if image_file.is_file():
                    file_ext = image_file.suffix.lower()
                    if file_ext in supported_formats:
                        image_files.append(str(image_file))
                    else:
                        # Skip all unsupported formats
                        skipped_unsupported += 1
                        logger.debug(f"Skipping unsupported image format: {image_file.name} (format: {file_ext})")
            
            if skipped_unsupported > 0:
                logger.warning(f"User {user_id}: skipped {skipped_unsupported} unsupported format files")
                total_skipped_unsupported += skipped_unsupported
            
            if image_files:
                user_images[user_id] = sorted(image_files)
                logger.info(f"User {user_id}: found {len(image_files)} images")
            else:
                logger.warning(f"User {user_id}: no image files found")
    
    if not user_images:
        raise ValueError(f"No user images found in {image_folder}")
    
    # Statistics
    total_images = sum(len(images) for images in user_images.values())
    
    logger.info(f"Scan complete: {len(user_images)} users, {total_images} images total")
    if total_skipped_unsupported > 0:
        logger.info(f"Skipped {total_skipped_unsupported} unsupported format files (supports JPG/JPEG/PNG/WEBP)")
    
    return user_images


class ProgressManager:
    """Simplified progress management class that infers progress by reading shard files"""
    
    def __init__(self, user_id: str, output_dir: str):
        self.user_id = user_id
        self.output_dir = output_dir
        self.final_file = os.path.join(output_dir, f"{user_id}_embeddings.npz")
        self.shards_dir = os.path.join(output_dir, "shards")
        # Total number of images
        self.total_images = 0
    
    
    def is_user_completed(self) -> bool:
        """Check if user is completed (merged)"""
        final_npz = os.path.exists(self.final_file)
        final_faiss = os.path.exists(os.path.join(self.output_dir, f"{self.user_id}.faiss"))
        return final_npz and final_faiss
    
    def check_data_completeness(self, all_images: List[str]) -> Tuple[bool, List[str], int, int]:
        """
        Check data completeness, compare with original image corpus
        
        Args:
            all_images: List of original image paths
            
        Returns:
            (is_complete, missing_images_list, processed_count, total_count)
        """
        # Check if final file exists
        if not os.path.exists(self.final_file):
            logger.info(f"User {self.user_id}: Final file does not exist, checking shard files")
            # Check processed images in shard files
            remaining_images, processed_count = self.get_processed_images_from_shards(all_images)
            if processed_count > 0:
                logger.info(f"User {self.user_id}: Found {processed_count} processed images from shards")
                missing_count = len(remaining_images)
                total_count = len(all_images)
                is_complete = missing_count == 0
                return is_complete, remaining_images, processed_count, total_count
            else:
                logger.info(f"User {self.user_id}: No shard files found, need to process all images")
                return False, all_images, 0, len(all_images)
        
        try:
            # Load final file
            data = np.load(self.final_file)
            processed_names = set(data['image_names'])
            processed_count = len(processed_names)
            total_count = len(all_images)
            
            # Get original image file names
            original_names = set(os.path.basename(img) for img in all_images)
            
            # Find missing images
            missing_names = original_names - processed_names
            missing_images = [img for img in all_images if os.path.basename(img) in missing_names]
            
            is_complete = len(missing_names) == 0
            
            if is_complete:
                logger.info(f"User {self.user_id}: Data complete, processed {processed_count}/{total_count} images")
            else:
                logger.warning(f"User {self.user_id}: Data incomplete, missing {len(missing_names)} images")
                logger.info(f"User {self.user_id}: Processed {processed_count}/{total_count} images")
            
            return is_complete, missing_images, processed_count, total_count
            
        except Exception as e:
            logger.error(f"User {self.user_id}: Failed to check data completeness: {e}")
            return False, all_images, 0, len(all_images)
    
    def validate_shards_integrity(self) -> Tuple[bool, List[str]]:
        """Validate shard integrity, detect missing shards"""
        if not os.path.exists(self.shards_dir):
            return True, []
        
        # Get all shard files
        shard_files = sorted(glob.glob(os.path.join(self.shards_dir, "shard_*.npz")))
        if not shard_files:
            return True, []
        
        # Check shard number continuity
        expected_numbers = set()
        actual_numbers = set()
        missing_shards = []
        
        for shard_file in shard_files:
            try:
                # Extract shard number
                basename = os.path.basename(shard_file)
                shard_num = int(basename.split('_')[1].split('.')[0])
                actual_numbers.add(shard_num)
                
                # Validate shard file readability
                data = np.load(shard_file)
                if len(data['embeddings']) == 0:
                    logger.warning(f"Shard file is empty: {shard_file}")
                    missing_shards.append(shard_file)
                    
            except Exception as e:
                logger.warning(f"Shard file corrupted {shard_file}: {e}")
                missing_shards.append(shard_file)
        
        # Check number continuity
        if actual_numbers:
            min_num = min(actual_numbers)
            max_num = max(actual_numbers)
            expected_numbers = set(range(min_num, max_num + 1))
            missing_numbers = expected_numbers - actual_numbers
            
            if missing_numbers:
                logger.warning(f"User {self.user_id}: Found missing shard numbers: {sorted(missing_numbers)}")
                for missing_num in missing_numbers:
                    missing_shards.append(f"shard_{missing_num:06d}.npz")
        
        is_complete = len(missing_shards) == 0
        return is_complete, missing_shards
    
    def get_processed_images_from_shards(self, all_images: List[str]) -> Tuple[List[str], int]:
        """Get list of processed images by reading shard files"""
        if not os.path.exists(self.shards_dir):
            return [], 0
        
        # Validate shard integrity
        is_complete, missing_shards = self.validate_shards_integrity()
        if not is_complete:
            logger.warning(f"User {self.user_id}: Shards incomplete, missing: {missing_shards}")
        
        # Get all shard files
        shard_files = sorted(glob.glob(os.path.join(self.shards_dir, "shard_*.npz")))
        if not shard_files:
            return [], 0
        
        processed_names = set()
        
        for shard_file in shard_files:
            try:
                data = np.load(shard_file)
                processed_names.update(data['image_names'])
            except Exception as e:
                logger.warning(f"Failed to read shard file {shard_file}: {e}")
                continue
        
        # Number of processed images is the size of deduplicated set
        total_processed = len(processed_names)
        
        # Get images to be processed
        remaining_images = [img for img in all_images if os.path.basename(img) not in processed_names]
        
        return remaining_images, total_processed
    
    
    def load_progress(self):
        """Load progress information (empty implementation, as progress is inferred from shard files)"""
        logger.info(f"User {self.user_id}: Loading progress information")
        # No special handling needed here, progress is automatically inferred from shard files
        pass
    
    def set_total_images(self, total_images: int):
        """Set total number of images"""
        self.total_images = total_images
        logger.info(f"User {self.user_id}: Set total number of images to {total_images}")
    
    def get_progress_info(self, total_images: int) -> Dict[str, Any]:
        """Get progress information"""
        remaining_images, processed = self.get_processed_images_from_shards([])
        return {
            "user_id": self.user_id,
            "total_images": total_images,
            "processed_images": processed,
            "progress_percent": (processed / max(total_images, 1) * 100),
            "is_merged": self.is_user_completed()
        }


class UserBuffer:
    """User buffer management class, supports shard saving and automatic triggering"""
    
    def __init__(self, user_id: str, output_dir: str, buffer_size: int = 1000):
        self.user_id = user_id
        self.output_dir = output_dir
        self.buffer_size = buffer_size
        self.buffer = []
        self.shard_counter = 0
        self.shards_dir = os.path.join(output_dir, "shards")
        
        # Normalization statistics
        self.normalization_stats = {
            'total_vectors': 0,
            'already_normalized': 0,
            'normalized_by_us': 0,
            'zero_vectors': 0
        }
        
        # Token statistics
        self.token_stats = {
            'total_tokens': 0,
            'text_tokens': 0,
            'image_tokens': 0,
            'prompt_tokens': 0,
            'completion_tokens': 0,
            'last_tokens': 0
        }
        
        # Create shard directory
        os.makedirs(self.shards_dir, exist_ok=True)
        
        # Get current shard counter (inferred from existing shards)
        existing_shards = glob.glob(os.path.join(self.shards_dir, "shard_*.npz"))
        if existing_shards:
            # Get maximum number from existing shards
            try:
                shard_numbers = []
                for f in existing_shards:
                    basename = os.path.basename(f)
                    shard_num = int(basename.split('_')[1].split('.')[0])
                    shard_numbers.append(shard_num)
                
                if shard_numbers:
                    max_shard = max(shard_numbers)
                    self.shard_counter = max_shard + 1
                    logger.info(f"User {user_id}: Found existing shards, starting from {self.shard_counter}")
                else:
                    self.shard_counter = 0
                    logger.info(f"User {user_id}: No valid shards found, starting from 0")
            except Exception as e:
                logger.warning(f"User {user_id}: Failed to parse existing shard numbers: {e}, starting from 0")
                self.shard_counter = 0
        else:
            self.shard_counter = 0
            logger.info(f"User {user_id}: No existing shards found, starting from 0")
    
    def add(self, embedding: List[float], image_name: str, image_index: int, timestamp: str):
        """Add embedding to buffer"""
        # Update normalization statistics
        self.normalization_stats['total_vectors'] += 1
        
        # Check if vector is already normalized
        if is_vector_normalized(embedding):
            self.normalization_stats['already_normalized'] += 1
        else:
            # Check if it's a zero vector
            if np.linalg.norm(embedding) == 0:
                self.normalization_stats['zero_vectors'] += 1
                logger.warning(f"User {self.user_id}: Detected zero vector {image_name}")
            else:
                self.normalization_stats['normalized_by_us'] += 1
        
        self.buffer.append({
            'embedding': embedding,
            'image_name': image_name,
            'image_index': image_index,
            'timestamp': timestamp
        })
        
        # Check if shard needs to be saved
        if len(self.buffer) >= self.buffer_size:
            self.save_shard()
    
    def save_shard(self):
        """Save current buffer as shard file"""
        if not self.buffer:
            return
        
        shard_path = os.path.join(self.shards_dir, f'shard_{self.shard_counter:06d}.npz')
        
        try:
            # Prepare data
            embeddings = np.array([b['embedding'] for b in self.buffer], dtype=np.float32)
            image_names = np.array([b['image_name'] for b in self.buffer])
            image_indices = np.array([b['image_index'] for b in self.buffer])
            timestamps = np.array([b['timestamp'] for b in self.buffer])
            
            # Save shard
            np.savez_compressed(
                shard_path,
                embeddings=embeddings,
                image_names=image_names,
                image_indices=image_indices,
                timestamps=timestamps
            )
            
            logger.info(f"User {self.user_id}: Saved shard {self.shard_counter:06d}, contains {len(self.buffer)} embeddings")
            
            # Clear buffer and increment counter
            self.buffer.clear()
            self.shard_counter += 1
            
            return f"shard_{self.shard_counter-1:06d}.npz"
            
        except Exception as e:
            logger.error(f"User {self.user_id}: Failed to save shard: {e}")
            raise
    
    def flush(self):
        """Force save remaining buffer"""
        if self.buffer:
            return self.save_shard()
        return None
    
    def get_buffer_size(self) -> int:
        """Get current buffer size"""
        return len(self.buffer)
    
    def get_shard_count(self) -> int:
        """Get number of saved shards"""
        return self.shard_counter
    
    def get_normalization_stats(self) -> Dict[str, Any]:
        """Get normalization statistics"""
        stats = self.normalization_stats.copy()
        if stats['total_vectors'] > 0:
            stats['normalization_rate'] = stats['already_normalized'] / stats['total_vectors']
            stats['our_normalization_rate'] = stats['normalized_by_us'] / stats['total_vectors']
            stats['zero_vector_rate'] = stats['zero_vectors'] / stats['total_vectors']
        else:
            stats['normalization_rate'] = 0.0
            stats['our_normalization_rate'] = 0.0
            stats['zero_vector_rate'] = 0.0
        return stats
    
    def add_token_stats(self, token_info: Dict[str, Any]):
        """Add token statistics"""
        if token_info:
            self.token_stats['total_tokens'] += token_info.get('total_tokens', 0)
            self.token_stats['text_tokens'] += token_info.get('text_tokens', 0)
            self.token_stats['image_tokens'] += token_info.get('image_tokens', 0)
            self.token_stats['prompt_tokens'] += token_info.get('prompt_tokens', 0)
            self.token_stats['completion_tokens'] += token_info.get('completion_tokens', 0)
            self.token_stats['last_tokens'] = token_info.get('total_tokens', 0)
    
    def get_token_stats(self) -> Dict[str, Any]:
        """Get token statistics"""
        return self.token_stats.copy()


def generate_test_embedding(embedding_dim: int = 1024) -> List[float]:
    """Generate normalized random vector (test mode)"""
    vec = np.random.randn(embedding_dim).astype(np.float32)
    vec = vec / np.linalg.norm(vec)  # L2 normalization
    return vec.tolist()


def is_vector_normalized(vector: List[float], tolerance: float = 1e-6) -> bool:
    """Check if vector is normalized"""
    try:
        vec = np.array(vector, dtype=np.float32)
        norm = np.linalg.norm(vec)
        return abs(norm - 1.0) < tolerance
    except Exception:
        return False


async def process_user_images(user_id: str,
                             image_paths: List[str],
                             args: ServerEncodeArguments,
                             progress_manager: ProgressManager,
                             user_buffer: UserBuffer) -> bool:
    """
    Process all images for a single user
    
    Args:
        user_id: User ID
        image_paths: List of image paths
        args: Argument configuration
        progress_manager: Progress manager
        user_buffer: User buffer
        
    Returns:
        Whether successfully completed
    """
    logger.info(f"Starting to process user {user_id}, {len(image_paths)} images total")
    
    # Check data completeness
    is_complete, missing_images, processed_count, total_count = progress_manager.check_data_completeness(image_paths)
    
    if is_complete:
        logger.info(f"User {user_id}: Data complete, skipping processing")
        return True
    
    # If there are missing images, need incremental supplement
    remaining_images = missing_images
    logger.info(f"User {user_id}: Data incomplete, need incremental supplement of {len(remaining_images)} images")
    logger.info(f"User {user_id}: Processed {processed_count}/{total_count} images")
    
    # Create concurrency control
    semaphore = asyncio.Semaphore(args.max_concurrent)
    
    # Create API client (non-test mode)
    api_client = None
    if not args.test_mode:
        config = ApiAuthConfig.from_env(
            api_url=args.api_url,
            model_name=args.model_name,
            api_key=args.api_key,
            andes_ak=args.andes_ak,
            andes_sk=args.andes_sk
        )
        api_client = ExternalApiClient(
            config=config,
            max_pixels=args.max_pixels,
            max_file_size_mb=args.max_file_size_mb
        )
    
    # Create HTTP session
    timeout = aiohttp.ClientTimeout(total=300)  # 5 minute timeout
    async with aiohttp.ClientSession(timeout=timeout) as session:
        
        # Create progress bar
        pbar = tqdm(total=len(remaining_images), 
                   desc=f"User {user_id}", 
                   position=1, 
                   leave=False)
        
        success_count = 0
        failed_count = 0
        
        try:
            # Process images concurrently
            tasks = []
            for i, image_path in enumerate(remaining_images):
                task = asyncio.create_task(
                    process_single_image(
                        session, image_path, i, args, semaphore, 
                        progress_manager, user_buffer, api_client
                    )
                )
                tasks.append(task)
            
            # Wait for all tasks to complete
            for task in asyncio.as_completed(tasks):
                try:
                    success = await task
                    if success:
                        success_count += 1
                    else:
                        failed_count += 1
                    pbar.update(1)
                    
                    # Update progress bar to show token statistics
                    token_stats = user_buffer.get_token_stats()
                    pbar.set_postfix({
                        'last': token_stats['last_tokens'],
                        'total': token_stats['total_tokens'],
                        'text': token_stats['text_tokens'],
                        'img': token_stats['image_tokens']
                    })
                except Exception as e:
                    logger.error(f"Failed to process image task: {e}")
                    failed_count += 1
                    pbar.update(1)
        
        finally:
            pbar.close()
    
    # Save remaining buffer
    final_shard = user_buffer.flush()
    
    # Output normalization statistics
    norm_stats = user_buffer.get_normalization_stats()
    logger.info(f"User {user_id} normalization statistics:")
    logger.info(f"  - Total vectors: {norm_stats['total_vectors']}")
    logger.info(f"  - Already normalized: {norm_stats['already_normalized']} ({norm_stats['normalization_rate']:.1%})")
    logger.info(f"  - Normalized by us: {norm_stats['normalized_by_us']} ({norm_stats['our_normalization_rate']:.1%})")
    logger.info(f"  - Zero vectors: {norm_stats['zero_vectors']} ({norm_stats['zero_vector_rate']:.1%})")
    
    logger.info(f"User {user_id} processing complete: {success_count} succeeded, {failed_count} failed")
    return failed_count == 0


async def process_single_image(session: aiohttp.ClientSession,
                              image_path: str,
                              image_index: int,
                              args: ServerEncodeArguments,
                              semaphore: asyncio.Semaphore,
                              progress_manager: ProgressManager,
                              user_buffer: UserBuffer,
                              api_client: Optional[ExternalApiClient] = None) -> bool:
    """
    Process a single image
    
    Returns:
        Whether successful
    """
    image_name = os.path.basename(image_path)
    
    try:
        async with semaphore:
            if args.test_mode:
                # Test mode: return random vector
                await asyncio.sleep(0.01)
                embedding = generate_test_embedding(args.embedding_dim)
                token_info = {
                    "total_tokens": 0,
                    "text_tokens": 0,
                    "image_tokens": 0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0
                }
            else:
                # Use unified API client
                query_parts = [{"type": "image_path", "content": image_path}]
                embedding, token_info = await api_client.encode(
                    session=session,
                    query_parts=query_parts,
                    max_retries=args.max_retries
                )

        # Add to buffer
        timestamp = datetime.now().isoformat()
        user_buffer.add(embedding, image_name, image_index, timestamp)
        
        # Add token statistics
        user_buffer.add_token_stats(token_info)

        return True

    except Exception as e:
        logger.error(f"Failed to process image {image_path}: {e}")
        logger.error(f"Image info: filename={os.path.basename(image_path)}, size={os.path.getsize(image_path) if os.path.exists(image_path) else 'N/A'} bytes")
        return False


def merge_user_shards(user_id: str, user_output_dir: str, is_incremental: bool = False) -> str:
    """
    Merge all shards for a user into final file, supports incremental update
    
    Args:
        user_id: User ID
        user_output_dir: User output directory
        is_incremental: Whether it's an incremental update
        
    Returns:
        Final file path
    """
    logger.info(f"Starting to merge shards for user {user_id} (incremental mode: {is_incremental})")
    
    shards_dir = os.path.join(user_output_dir, "shards")
    shard_files = sorted(glob.glob(os.path.join(shards_dir, "shard_*.npz")))
    
    if not shard_files:
        raise ValueError(f"User {user_id}: No shard files found")
    
    logger.info(f"User {user_id}: Found {len(shard_files)} shard files")
    
    # Load all shard data
    all_embeddings = []
    all_names = []
    all_indices = []
    all_timestamps = []
    
    for shard_file in shard_files:
        try:
            data = np.load(shard_file)
            all_embeddings.append(data['embeddings'])
            all_names.extend(data['image_names'])
            all_indices.extend(data['image_indices'])
            all_timestamps.extend(data['timestamps'])
            logger.debug(f"Loaded shard {os.path.basename(shard_file)}: {len(data['embeddings'])} embeddings")
        except Exception as e:
            logger.error(f"Failed to load shard {shard_file}: {e}")
            raise
    
    # Merge data
    embeddings = np.concatenate(all_embeddings)
    logger.info(f"User {user_id}: After merging, {len(embeddings)} embeddings total, dimension {embeddings.shape[1]}")
    
    # Sort by index
    sorted_idx = np.argsort(all_indices)
    sorted_embeddings = embeddings[sorted_idx]
    sorted_names = np.array(all_names)[sorted_idx]
    sorted_indices = np.array(all_indices)[sorted_idx]
    sorted_timestamps = np.array(all_timestamps)[sorted_idx]
    
    # Deduplication: deduplicate based on image name, keep last occurrence
    logger.info(f"User {user_id}: Starting deduplication, {len(sorted_names)} records before merging")
    
    # Create deduplication mapping: record last occurrence position for each image name
    name_to_last_index = {}
    for i, name in enumerate(sorted_names):
        name_to_last_index[name] = i
    
    # Get deduplicated indices (keep last occurrence of each image name)
    unique_indices = sorted(name_to_last_index.values())
    
    # Extract deduplicated data
    deduplicated_embeddings = sorted_embeddings[unique_indices]
    deduplicated_names = sorted_names[unique_indices]
    deduplicated_indices = sorted_indices[unique_indices]
    deduplicated_timestamps = sorted_timestamps[unique_indices]
    
    # Reassign consecutive indices
    new_indices = np.arange(len(deduplicated_embeddings))
    
    logger.info(f"User {user_id}: Deduplication complete, reduced from {len(sorted_names)} records to {len(deduplicated_names)} unique images")
    
    # Update variable names
    sorted_embeddings = deduplicated_embeddings
    sorted_names = deduplicated_names
    sorted_indices = new_indices
    sorted_timestamps = deduplicated_timestamps
    
    # Handle incremental update
    final_path = os.path.join(user_output_dir, f'{user_id}_embeddings.npz')
    
    if is_incremental and os.path.exists(final_path):
        # Incremental update: merge existing data and new data
        logger.info(f"User {user_id}: Executing incremental update")
        
        try:
            # Load existing data
            existing_data = np.load(final_path)
            existing_embeddings = existing_data['embeddings']
            existing_names = existing_data['image_names']
            existing_indices = existing_data['image_indices']
            existing_timestamps = existing_data['timestamps']
            
            # Find new images (not in existing data)
            existing_names_set = set(existing_names)
            new_mask = np.array([name not in existing_names_set for name in sorted_names])
            
            if np.any(new_mask):
                new_embeddings = sorted_embeddings[new_mask]
                new_names = sorted_names[new_mask]
                new_indices = sorted_indices[new_mask]
                new_timestamps = sorted_timestamps[new_mask]
                
                # Merge data
                combined_embeddings = np.concatenate([existing_embeddings, new_embeddings])
                combined_names = np.concatenate([existing_names, new_names])
                combined_indices = np.concatenate([existing_indices, new_indices])
                combined_timestamps = np.concatenate([existing_timestamps, new_timestamps])
                
                logger.info(f"User {user_id}: Incremental update, added {len(new_embeddings)} embeddings")
                
                # Deduplicate merged data
                logger.info(f"User {user_id}: Starting incremental update deduplication, {len(combined_names)} records before merging")
                
                # Create deduplication mapping: record last occurrence position for each image name
                name_to_last_index = {}
                for i, name in enumerate(combined_names):
                    name_to_last_index[name] = i
                
                # Get deduplicated indices (keep last occurrence of each image name)
                unique_indices = sorted(name_to_last_index.values())
                
                # Extract deduplicated data
                deduplicated_embeddings = combined_embeddings[unique_indices]
                deduplicated_names = combined_names[unique_indices]
                deduplicated_indices = combined_indices[unique_indices]
                deduplicated_timestamps = combined_timestamps[unique_indices]
                
                # Reassign consecutive indices
                new_indices = np.arange(len(deduplicated_embeddings))
                
                logger.info(f"User {user_id}: Incremental update deduplication complete, reduced from {len(combined_names)} records to {len(deduplicated_names)} unique images")
                
                # Update final data
                final_embeddings = deduplicated_embeddings
                final_names = deduplicated_names
                final_indices = new_indices
                final_timestamps = deduplicated_timestamps
            else:
                logger.info(f"User {user_id}: No new data, keeping existing file")
                final_embeddings = existing_embeddings
                final_names = existing_names
                final_indices = existing_indices
                final_timestamps = existing_timestamps
                
        except Exception as e:
            logger.warning(f"User {user_id}: Incremental update failed, using new data to overwrite: {e}")
            final_embeddings = sorted_embeddings
            final_names = sorted_names
            final_indices = sorted_indices
            final_timestamps = sorted_timestamps
    else:
        # Create new or overwrite
        final_embeddings = sorted_embeddings
        final_names = sorted_names
        final_indices = sorted_indices
        final_timestamps = sorted_timestamps
    
    # Save final file
    np.savez_compressed(
        final_path,
        embeddings=final_embeddings,
        image_names=final_names,
        image_indices=final_indices,
        timestamps=final_timestamps,
        user_id=user_id,
        total_images=len(final_embeddings)
    )
    
    logger.info(f"User {user_id}: Final file saved to {final_path}")
    
    # Delete shard directory
    try:
        shutil.rmtree(shards_dir)
        logger.info(f"User {user_id}: Deleted shard directory {shards_dir}")
    except Exception as e:
        logger.warning(f"User {user_id}: Failed to delete shard directory: {e}")
    
    return final_path


def build_faiss_index_for_user(user_id: str, user_output_dir: str, index_type: str = "flat") -> str:
    """
    Build FAISS index for a user
    
    Args:
        user_id: User ID
        user_output_dir: User output directory
        index_type: Index type ("flat", "ivf", "hnsw")
        
    Returns:
        FAISS index file path
    """
    logger.info(f"Building FAISS index for user {user_id}")
    
    # Load user embedding data
    final_file = os.path.join(user_output_dir, f"{user_id}_embeddings.npz")
    if not os.path.exists(final_file):
        raise ValueError(f"User {user_id}: Final file not found {final_file}")
    
    try:
        data = np.load(final_file)
        embeddings = data['embeddings']
        
        logger.info(f"User {user_id}: Loaded {len(embeddings)} embeddings, dimension {embeddings.shape[1]}")
        
        # Create FAISS index - only use FlatIP format
        dimension = embeddings.shape[1]
        index = faiss.IndexFlatIP(dimension)  # Inner product similarity
        
        # Add vectors to index
        index.add(embeddings.astype(np.float32))
        logger.info(f"User {user_id}: FAISS index build complete, contains {index.ntotal} vectors")
        
        # Save index as .faiss file
        index_path = os.path.join(user_output_dir, f"{user_id}.faiss")
        faiss.write_index(index, index_path)
        
        logger.info(f"User {user_id}: FAISS index saved to {index_path}")
        
        return index_path
        
    except Exception as e:
        logger.error(f"User {user_id}: Failed to build FAISS index: {e}")
        raise


async def process_all_users(user_images: Dict[str, List[str]], args: ServerEncodeArguments):
    """
    Process images for all users
    
    Args:
        user_images: User images dictionary
        args: Argument configuration
    """
    logger.info(f"Starting to process {len(user_images)} users")
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # User-level progress bar
    user_pbar = tqdm(total=len(user_images), desc="User progress", position=0)
    
    completed_users = 0
    failed_users = 0
    
    try:
        for user_id, image_paths in user_images.items():
            user_pbar.set_description(f"Processing user {user_id}")
            
            # Create user output directory
            user_output_dir = os.path.join(args.output_dir, user_id)
            os.makedirs(user_output_dir, exist_ok=True)
            
            # Create progress manager and buffer
            progress_manager = ProgressManager(user_id, user_output_dir)
            user_buffer = UserBuffer(user_id, user_output_dir, args.buffer_size)
            
            # Load progress
            progress_manager.load_progress()
            
            # Check if user is completed
            if progress_manager.is_user_completed():
                logger.info(f"User {user_id}: Already completed, skipping")
                user_pbar.update(1)
                completed_users += 1
                continue
            
            # Set total number of images
            progress_manager.set_total_images(len(image_paths))
            
            try:
                # Process user images
                success = await process_user_images(
                    user_id, image_paths, args, progress_manager, user_buffer
                )
                
                if success:
                    # Check if it's an incremental update (by checking if final file exists)
                    is_incremental = os.path.exists(os.path.join(user_output_dir, f"{user_id}_embeddings.npz"))
                    
                    # Merge shards
                    final_path = merge_user_shards(user_id, user_output_dir, is_incremental)
                    
                    # Build FAISS index
                    if args.build_faiss_index:
                        try:
                            faiss_index_path = build_faiss_index_for_user(user_id, user_output_dir, args.faiss_index_type)
                            logger.info(f"User {user_id}: FAISS index build complete: {faiss_index_path}")
                        except Exception as e:
                            logger.warning(f"User {user_id}: FAISS index build failed: {e}")
                    else:
                        logger.info(f"User {user_id}: Skipping FAISS index build")
                    
                    logger.info(f"User {user_id}: Processing complete, final file: {final_path}")
                    completed_users += 1
                else:
                    logger.warning(f"User {user_id}: Processing had failures")
                    failed_users += 1
                    
            except Exception as e:
                logger.error(f"User {user_id}: Processing failed: {e}")
                failed_users += 1
            
            user_pbar.update(1)
    
    finally:
        user_pbar.close()
    
    # Output summary
    logger.info(f"All users processing complete: {completed_users} succeeded, {failed_users} failed")
    return completed_users, failed_users


def main():
    """Main function"""
    setup_logging()
    
    try:
        # Parse arguments
        args = parse_arguments()
        logger.info(f"Argument parsing complete")
        logger.info(f"Image folder: {args.image_folder}")
        logger.info(f"Output directory: {args.output_dir}")
        logger.info(f"Test mode: {args.test_mode}")
        logger.info(f"Max concurrent: {args.max_concurrent}")
        logger.info(f"Buffer size: {args.buffer_size}")
        
        # Scan user folders
        user_images = scan_user_folders(args.image_folder, args.user_ids)
        
        # Process all users
        completed, failed = asyncio.run(process_all_users(user_images, args))
        
        logger.info(f"Program execution complete: {completed} users processed successfully, {failed} users failed")
        
    except Exception as e:
        logger.error(f"Program execution failed: {e}")
        raise


if __name__ == "__main__":
    main()
