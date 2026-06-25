import json
import logging
from pathlib import Path
from typing import Any, Dict

from app.config import RAW_DATA_DIR, SUPPORTED_EXTENSIONS
from app.schemas import LoaderError

logger = logging.getLogger("parasharai.loader")

class JSONLoader:
    """Handles scanning raw directories and loading JSON files securely."""

    def __init__(self, raw_dir: Path = RAW_DATA_DIR) -> None:
        self.raw_dir = raw_dir

    def scan_and_load(self) -> Dict[str, Any]:
        """Scans the raw directory and loads all supported, non-hidden JSON files.
        
        Returns:
            Dict[str, Any]: A dictionary mapping the source filename (e.g. 'courses.json')
                            to its parsed JSON content.
                            
        Raises:
            LoaderError: If the directory does not exist, cannot be read,
                        or any JSON file contains invalid syntax.
        """
        if not self.raw_dir.exists():
            raise LoaderError(f"Raw data directory does not exist: {self.raw_dir}")
        if not self.raw_dir.is_dir():
            raise LoaderError(f"Raw data path is not a directory: {self.raw_dir}")

        loaded_data: Dict[str, Any] = {}
        
        try:
            # Iterate through all items in the raw directory
            for path in self.raw_dir.iterdir():
                # Ignore hidden files (starting with '.')
                if path.name.startswith("."):
                    logger.debug(f"Ignoring hidden file: {path.name}")
                    continue

                # Ignore directories
                if not path.is_file():
                    logger.debug(f"Ignoring non-file directory item: {path.name}")
                    continue

                # Ignore unsupported extensions
                if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                    logger.warning(f"Ignoring unsupported file type: {path.name}")
                    continue

                logger.info(f"Loading raw file: {path.name}")
                try:
                    with open(path, "r", encoding="utf-8") as f:
                        content = json.load(f)
                    loaded_data[path.name] = content
                except json.JSONDecodeError as decode_err:
                    msg = f"Invalid JSON syntax in file '{path.name}': {decode_err}"
                    logger.error(msg)
                    raise LoaderError(msg) from decode_err
                except OSError as os_err:
                    msg = f"Failed to read file '{path.name}': {os_err}"
                    logger.error(msg)
                    raise LoaderError(msg) from os_err
                    
        except OSError as e:
            raise LoaderError(f"Error scanning raw directory '{self.raw_dir}': {e}") from e

        logger.info(f"Successfully loaded {len(loaded_data)} datasets from '{self.raw_dir}'")
        return loaded_data
