import json
import sys
import logging
from typing import Dict, Any, List


def setup_logging(log_file: str) -> None:
    """
    Configure root logger with file and console handlers.
    
    Args:
        log_file: Path to the log file
    """
    # Configure root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    root_logger.handlers.clear()
    
    # Create formatter
    formatter = logging.Formatter(
        fmt='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # Add file handler
    file_handler = logging.FileHandler(log_file, mode='a', encoding='utf-8')
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)
    root_logger.addHandler(file_handler)
    
    # Add console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)
    
    # Silence noisy third-party loggers
    logging.getLogger("httpx").setLevel(logging.WARNING)


def load_json(file_path: str) -> Dict[str, Any]:
    """
    Load JSON file from the given path.
    """
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)

def save_json(data: Dict[str, Any], file_path: str) -> None:
    """
    Save dictionary to a JSON file.
    """
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

def load_jsonl(file_path: str) -> List[Dict[str, Any]]:
    """
    Load JSONL file from the given path.
    """
    with open(file_path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]

def save_jsonl(data: List[Dict[str, Any]], file_path: str) -> None:
    """
    Save list of dictionaries to a JSONL file.
    """
    with open(file_path, "w", encoding="utf-8") as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
