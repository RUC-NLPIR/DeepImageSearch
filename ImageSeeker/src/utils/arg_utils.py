"""
Shared argument parsing utilities for DeepImageAgent scripts.
"""
import argparse


def add_shared_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """
    Add shared arguments common across demo.py, run.py, and run_scaling.py.
    
    Args:
        parser: ArgumentParser instance to add arguments to
        
    Returns:
        The same parser with shared arguments added
    """
    parser.add_argument(
        "--dataset-path",
        type=str,
        default="dataset/DeepImageSearch",
        help="Path to the dataset"
    )
    
    parser.add_argument(
        "--agent",
        type=str,
        default="openai/gpt-4o",
        help='Main agent model'
    )
    
    parser.add_argument(
        "--memorymanager",
        type=str,
        default="openai/gpt-4o-mini",
        help='Memory manager model'
    )

    parser.add_argument(
        "--retriever",
        type=str,
        required=True,
        choices=["Qwen/Qwen3-VL-Embedding-2B", "Qwen/Qwen3-VL-Embedding-8B", "ByteDance/Seed-1.6-Embedding"],
        help='Retriever model to use. If specified, will read SEARCH_API_URL_MAP from .env and set SEARCH_API_URL accordingly.'
    )
    
    parser.add_argument(
        "--without",
        nargs="*",
        choices=["image_search", "filter_metadata", "get_metadata", "view_photos", "web_search", "compress_memory", "explicit_memory"],
        default=[],
        help='Tools to exclude from the tool set for ablation study. Can specify multiple tools.'
    )
    
    parser.add_argument(
        "--max-turns",
        type=int,
        default=30,
        help='Maximum number of agent turns (AIMessages) allowed. If None, no limit is enforced.'
    )
    
    parser.add_argument(
        "--max-context-tokens",
        type=int,
        default=65536,
        help='Maximum token threshold for automatic memory compression.'
    )
    
    return parser
