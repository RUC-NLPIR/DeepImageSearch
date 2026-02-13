import os
import json
import hashlib
import datetime
from typing import Dict, Any
from .io_utils import load_json, save_json


class RunIDManager:
    """
    read run ids from file: <output_dir>/run_ids.json
    data structure:
        {
            <run_id>: config
        }
    generate a new run id (handle collision) and update it to file.
    """
    def __init__(self, output_dir: str):
        self.output_dir = output_dir
        self.run_ids_file = os.path.join(output_dir, "run_ids.json")
        # Ensure output directory exists
        os.makedirs(output_dir, exist_ok=True)

    def load_run_ids(self) -> Dict[str, Any]:
        """
        Load existing run IDs from file.
        
        Returns:
            Dictionary mapping run_id to config
        """
        if not os.path.exists(self.run_ids_file):
            return {}
        
        return load_json(self.run_ids_file)

    def generate_run_id(self, config: Dict[str, Any]) -> str:
        """
        Generate a run ID based on the configuration.
        Uses hash of config to create a deterministic ID, with collision handling.
        
        Args:
            config: Configuration dictionary
            
        Returns:
            Unique run ID string
        """
        # Create a deterministic hash from config
        config_str = json.dumps(config, sort_keys=True, ensure_ascii=False)
        base_run_id = hashlib.md5(config_str.encode("utf-8")).hexdigest()[:8]
        
        # Handle collisions
        existing_run_ids = self.load_run_ids()
        run_id = base_run_id
        counter = 0
        while run_id in existing_run_ids:
            # Check if this is a rerun (same config) or a collision (different config)
            existing_config = existing_run_ids[run_id]
            existing_config_str = json.dumps(existing_config, sort_keys=True, ensure_ascii=False)
            if existing_config_str == config_str:
                # Same config - this is a rerun, reuse the existing run_id
                return run_id
            # Different config - this is a collision, try next run_id
            counter += 1
            run_id = f"{base_run_id}_{counter}"
        
        # Save run ID and config to file
        self.save_run_id(run_id, config)
        return run_id

    def save_run_id(self, run_id: str, config: Dict[str, Any]) -> None:
        """
        Save run ID and config to run_ids.json file.
        Updates the existing file with the new run_id entry.
        
        Args:
            run_id: The run ID to save
            config: Configuration dictionary to associate with the run ID
        """
        # Load existing run IDs
        run_ids = self.load_run_ids()
        
        # Add or update the run ID
        run_ids[run_id] = config
        
        # Save back to file
        save_json(run_ids, self.run_ids_file)
    